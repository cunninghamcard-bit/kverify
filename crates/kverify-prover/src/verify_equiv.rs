use std::collections::{BTreeMap, BTreeSet};

use crate::verify_num::{
    emit_num_domain_smt2, narrow_float_smt, resolve_scalar_binding, rounding, saturate, unsaturated,
};
use egg::{define_language, rewrite, Id, RecExpr, Rewrite, Runner, Symbol};
use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{ApproxSemantics, FloatValueDomain, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{LifecycleKind, MemKind, SyncKind};
use kverify_ir::expr::{subst_bool, subst_sym, BoolExpr, CmpOp, SymExpr, ValueExpr};
use kverify_middle::model::{AnalyzedKernel, LoweredMemOp};

use crate::smt::{f32_bits_to_smt2, SatOutcome, SmtContext, Z3Process};

define_language! {
    enum ValEquivLang {
        "c_add" = CommAdd([Id; 2]),
        "c_mul" = CommMul([Id; 2]),
        "un" = Unary([Id; 2]),
        "bin" = Binary([Id; 3]),
        "sel" = Select([Id; 3]),
        Atom(Symbol),
    }
}

fn val_equiv_rules() -> Vec<Rewrite<ValEquivLang, ()>> {
    vec![
        rewrite!("comm-add"; "(c_add ?a ?b)" => "(c_add ?b ?a)"),
        rewrite!("comm-mul"; "(c_mul ?a ?b)" => "(c_mul ?b ?a)"),
        rewrite!("sel-same"; "(sel ?p ?a ?a)" => "?a"),
    ]
}

pub(crate) fn parse_const_f32_bits(lit: &str) -> Option<u32> {
    crate::verify_num::parse_const_f32(lit).map(f32::to_bits)
}

pub(crate) fn flatten_vec_pack<'a>(ve: &'a ValueExpr, out: &mut Vec<&'a ValueExpr>) {
    match ve {
        ValueExpr::Binary { op, lhs, rhs, .. } if op == "vec_pack" => {
            flatten_vec_pack(lhs, out);
            flatten_vec_pack(rhs, out);
        }
        other => out.push(other),
    }
}

fn resolve_sram_origin(
    v: &ValueExpr,
    buffer_origin: &BTreeMap<String, ValueExpr>,
    depth: usize,
) -> Option<ValueExpr> {
    if depth > 32 {
        return None;
    }
    match v {
        ValueExpr::F32(_) | ValueExpr::Bits { .. } | ValueExpr::Var(_) | ValueExpr::FromInt(..) => {
            Some(v.clone())
        }
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let scoped_key = format!("{}@{:?}", tensor, byte_offset);
            if let Some(orig) = buffer_origin.get(&scoped_key) {
                return resolve_sram_origin(orig, buffer_origin, depth + 1);
            }

            Some(ValueExpr::Input {
                tensor: tensor.clone(),
                byte_offset: byte_offset.clone(),
            })
        }
        ValueExpr::Unary { op, arg } => {
            let inner = resolve_sram_origin(arg, buffer_origin, depth + 1)?;
            if op == "copy" {
                return Some(inner);
            }
            Some(ValueExpr::Unary {
                op: op.clone(),
                arg: Box::new(inner),
            })
        }
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => {
            let l = resolve_sram_origin(lhs, buffer_origin, depth + 1)?;
            let r = resolve_sram_origin(rhs, buffer_origin, depth + 1)?;
            Some(ValueExpr::Binary {
                op: op.clone(),
                lhs: Box::new(l),
                rhs: Box::new(r),
                commutative: *commutative,
            })
        }
        ValueExpr::Select {
            cond,
            cond_bool,
            then_val,
            else_val,
        } => {
            let tv = resolve_sram_origin(then_val, buffer_origin, depth + 1)?;
            let ev = resolve_sram_origin(else_val, buffer_origin, depth + 1)?;
            Some(ValueExpr::Select {
                cond: cond.clone(),
                cond_bool: cond_bool.clone(),
                then_val: Box::new(tv),
                else_val: Box::new(ev),
            })
        }
        ValueExpr::Reduce {
            op,
            elem_count,
            topology,
            arg,
        } => {
            let inner = resolve_sram_origin(arg, buffer_origin, depth + 1)?;
            Some(ValueExpr::Reduce {
                op: op.clone(),
                elem_count: *elem_count,
                topology: *topology,
                arg: Box::new(inner),
            })
        }
    }
}

fn collect_input_leaves(v: &ValueExpr, leaves: &mut Vec<(String, SymExpr)>) {
    match v {
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let item = (tensor.clone(), byte_offset.clone());
            if !leaves.contains(&item) {
                leaves.push(item);
            }
        }
        ValueExpr::Unary { arg, .. } => collect_input_leaves(arg, leaves),
        ValueExpr::Binary { lhs, rhs, .. } => {
            collect_input_leaves(lhs, leaves);
            collect_input_leaves(rhs, leaves);
        }
        ValueExpr::Select {
            then_val, else_val, ..
        } => {
            collect_input_leaves(then_val, leaves);
            collect_input_leaves(else_val, leaves);
        }
        ValueExpr::Reduce { arg, .. } => collect_input_leaves(arg, leaves),
        ValueExpr::F32(_) | ValueExpr::Bits { .. } | ValueExpr::Var(_) | ValueExpr::FromInt(..) => {
        }
    }
}

fn lower_resolved_to_egraph(
    expr: &ValueExpr,
    leaf_classes: &BTreeMap<(String, SymExpr), usize>,
    rec: &mut RecExpr<ValEquivLang>,
    depth: usize,
) -> Option<Id> {
    if depth > 32 {
        return None;
    }
    match expr {
        ValueExpr::F32(lit) => {
            if lit == "finite" {
                return None;
            }
            let atom_str = match parse_const_f32_bits(lit) {
                Some(bits) => format!("F32:{:08x}", bits),
                None if lit.starts_with("fp_param:") => format!("C:{}", lit),
                None => return None,
            };
            Some(rec.add(ValEquivLang::Atom(Symbol::from(atom_str.as_str()))))
        }
        ValueExpr::Bits { ty, width, value } => Some(rec.add(ValEquivLang::Atom(Symbol::from(
            format!("{ty}:{width}:{value:x}").as_str(),
        )))),
        ValueExpr::Var(_) => None,
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let cid = *leaf_classes.get(&(tensor.clone(), byte_offset.clone()))?;
            let sym = Symbol::from(format!("IN:{}#{}", tensor, cid).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::FromInt(se, bits, signed) => {
            let sym = Symbol::from(format!("I2F:{bits}:{signed}:{:?}", se).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Unary { op, arg } => {
            if op.starts_with("modified_read_") || op == "unknown_conversion" {
                return None;
            }
            let inner = lower_resolved_to_egraph(arg, leaf_classes, rec, depth + 1)?;
            if op == "copy" {
                return Some(inner);
            }
            let op_id = rec.add(ValEquivLang::Atom(Symbol::from(op.as_str())));
            Some(rec.add(ValEquivLang::Unary([op_id, inner])))
        }
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => {
            let l_id = lower_resolved_to_egraph(lhs, leaf_classes, rec, depth + 1)?;
            let r_id = lower_resolved_to_egraph(rhs, leaf_classes, rec, depth + 1)?;
            if *commutative {
                let low = op.to_ascii_lowercase();
                if low == "add" || low == "vadd" || low == "fadd" {
                    return Some(rec.add(ValEquivLang::CommAdd([l_id, r_id])));
                }
                if low == "mul" || low == "vmul" || low == "fmul" {
                    return Some(rec.add(ValEquivLang::CommMul([l_id, r_id])));
                }
            }
            let op_id = rec.add(ValEquivLang::Atom(Symbol::from(op.as_str())));
            Some(rec.add(ValEquivLang::Binary([op_id, l_id, r_id])))
        }
        ValueExpr::Select {
            cond_bool: Some(predicate),
            then_val,
            else_val,
            ..
        } => {
            fn closed(p: &BoolExpr) -> bool {
                match p {
                    BoolExpr::Lit(_) | BoolExpr::Cmp { .. } => p.first_unknown().is_none(),
                    BoolExpr::Not(a) => closed(a),
                    BoolExpr::And(a, b) | BoolExpr::Or(a, b) | BoolExpr::Xor(a, b) => {
                        closed(a) && closed(b)
                    }
                    _ => false,
                }
            }
            if !closed(predicate) {
                return None;
            }
            let c_id = rec.add(ValEquivLang::Atom(Symbol::from(
                format!("predicate:{predicate:?}").as_str(),
            )));
            let t_id = lower_resolved_to_egraph(then_val, leaf_classes, rec, depth + 1)?;
            let e_id = lower_resolved_to_egraph(else_val, leaf_classes, rec, depth + 1)?;
            Some(rec.add(ValEquivLang::Select([c_id, t_id, e_id])))
        }
        ValueExpr::Select { .. } => None,
        ValueExpr::Reduce {
            op,
            elem_count,
            topology,
            arg,
        } => {
            if op.starts_with("modified_read_") || op == "unknown_conversion" {
                return None;
            }
            let inner = lower_resolved_to_egraph(arg, leaf_classes, rec, depth + 1)?;
            let tag = format!("red:{}:{}:{:?}", op, elem_count, topology);
            let op_id = rec.add(ValEquivLang::Atom(Symbol::from(tag.as_str())));
            Some(rec.add(ValEquivLang::Unary([op_id, inner])))
        }
    }
}

fn subst_value_sym(ve: &ValueExpr, target: &str, repl: &SymExpr) -> ValueExpr {
    match ve {
        ValueExpr::F32(_) | ValueExpr::Bits { .. } | ValueExpr::Var(_) => ve.clone(),
        ValueExpr::FromInt(se, bits, signed) => {
            ValueExpr::FromInt(subst_sym(se, target, repl), *bits, *signed)
        }
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => ValueExpr::Input {
            tensor: tensor.clone(),
            byte_offset: subst_sym(byte_offset, target, repl),
        },
        ValueExpr::Unary { op, arg } => ValueExpr::Unary {
            op: op.clone(),
            arg: Box::new(subst_value_sym(arg, target, repl)),
        },
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => ValueExpr::Binary {
            op: op.clone(),
            lhs: Box::new(subst_value_sym(lhs, target, repl)),
            rhs: Box::new(subst_value_sym(rhs, target, repl)),
            commutative: *commutative,
        },
        ValueExpr::Select {
            cond,
            cond_bool,
            then_val,
            else_val,
        } => ValueExpr::Select {
            cond: cond.clone(),
            cond_bool: cond_bool
                .as_ref()
                .map(|cb| Box::new(subst_bool(cb, target, repl))),
            then_val: Box::new(subst_value_sym(then_val, target, repl)),
            else_val: Box::new(subst_value_sym(else_val, target, repl)),
        },
        ValueExpr::Reduce {
            op,
            elem_count,
            topology,
            arg,
        } => ValueExpr::Reduce {
            op: op.clone(),
            elem_count: *elem_count,
            topology: *topology,
            arg: Box::new(subst_value_sym(arg, target, repl)),
        },
    }
}

pub(crate) struct QfFpEquivBuilder<'a> {
    contract: &'a KernelContract,
    leaf_classes: &'a BTreeMap<(String, SymExpr), usize>,
    class_reps: &'a [(String, SymExpr)],
    fp_format: &'static str,
    allow_untagged_2byte: bool,
    leaf_indices: BTreeMap<(String, SymExpr), usize>,
    pub(crate) leaves: Vec<(String, SymExpr)>,
    pub(crate) source_formats: BTreeMap<String, String>,
    pub(crate) scalar_params: BTreeSet<String>,
    pub(crate) int_bool_bindings: Vec<(String, BoolExpr)>,
    pub(crate) approx_decls: BTreeSet<String>,
    let_counter: usize,
    pub(crate) defs: String,
}

impl<'a> QfFpEquivBuilder<'a> {
    pub(crate) fn new(
        contract: &'a KernelContract,
        leaf_classes: &'a BTreeMap<(String, SymExpr), usize>,
        class_reps: &'a [(String, SymExpr)],
    ) -> Self {
        Self {
            contract,
            leaf_classes,
            class_reps,
            fp_format: "8 24",
            allow_untagged_2byte: false,
            leaf_indices: BTreeMap::new(),
            leaves: Vec::new(),
            source_formats: BTreeMap::new(),
            scalar_params: BTreeSet::new(),
            int_bool_bindings: Vec::new(),
            approx_decls: BTreeSet::new(),
            let_counter: 0,
            defs: String::new(),
        }
    }

    fn with_native_16bit(
        contract: &'a KernelContract,
        leaf_classes: &'a BTreeMap<(String, SymExpr), usize>,
        class_reps: &'a [(String, SymExpr)],
        fp_format: &'static str,
    ) -> Self {
        let mut s = Self::new(contract, leaf_classes, class_reps);
        s.fp_format = fp_format;
        s.allow_untagged_2byte = true;
        s
    }

    fn bind_let(&mut self, rhs: &str) -> String {
        let idx = self.let_counter;
        self.let_counter += 1;
        let name = format!("__eq_t_{}", idx);
        let fmt = self.fp_format;
        self.defs.push_str(&format!(
            "(define-fun {} () (_ FloatingPoint {fmt}) {})\n",
            name, rhs
        ));
        name
    }

    fn lower_cond_bool(&mut self, bexpr: &BoolExpr, depth: usize) -> Option<String> {
        if depth > 28 {
            return None;
        }
        match bexpr {
            BoolExpr::Lit(true) => Some("true".to_string()),
            BoolExpr::Lit(false) => Some("false".to_string()),
            BoolExpr::Not(inner) => {
                let s = self.lower_cond_bool(inner, depth + 1)?;
                Some(format!("(not {})", s))
            }
            BoolExpr::And(l, r) => {
                let ls = self.lower_cond_bool(l, depth + 1)?;
                let rs = self.lower_cond_bool(r, depth + 1)?;
                Some(format!("(and {} {})", ls, rs))
            }
            BoolExpr::Or(l, r) => {
                let ls = self.lower_cond_bool(l, depth + 1)?;
                let rs = self.lower_cond_bool(r, depth + 1)?;
                Some(format!("(or {} {})", ls, rs))
            }
            BoolExpr::Xor(l, r) => {
                let ls = self.lower_cond_bool(l, depth + 1)?;
                let rs = self.lower_cond_bool(r, depth + 1)?;
                Some(format!("(xor {} {})", ls, rs))
            }
            BoolExpr::FpCmp {
                op,
                unordered_true,
                lhs,
                rhs,
            } => {
                let lf = self.lower_expr(lhs, depth + 1)?;
                let rf = self.lower_expr(rhs, depth + 1)?;
                let ord = match op {
                    CmpOp::Eq => format!("(fp.eq {} {})", lf, rf),
                    CmpOp::Ne => format!("(not (fp.eq {} {}))", lf, rf),
                    CmpOp::Lt => format!("(fp.lt {} {})", lf, rf),
                    CmpOp::Le => format!("(fp.leq {} {})", lf, rf),
                    CmpOp::Gt => format!("(fp.gt {} {})", lf, rf),
                    CmpOp::Ge => format!("(fp.geq {} {})", lf, rf),
                };
                if *unordered_true {
                    Some(format!("(or (fp.isNaN {}) (fp.isNaN {}) {})", lf, rf, ord))
                } else {
                    Some(format!(
                        "(and (not (fp.isNaN {})) (not (fp.isNaN {})) {})",
                        lf, rf, ord
                    ))
                }
            }
            BoolExpr::Cmp { .. } => {
                if bexpr.first_unknown().is_some() {
                    return None;
                }
                let bname = format!("__eq_icb_{}", self.int_bool_bindings.len());
                self.int_bool_bindings.push((bname.clone(), bexpr.clone()));
                Some(bname)
            }
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => None,
        }
    }

    fn flush_subnormal(&mut self, term: &str) -> String {
        let min_norm = f32_bits_to_smt2(0x0080_0000);
        self.bind_let(&format!(
            "(ite (and (not (fp.isZero {x})) (fp.lt (fp.abs {x}) {mn})) (ite (fp.isNegative {x}) (_ -zero 8 24) (_ +zero 8 24)) {x})",
            x = term,
            mn = min_norm
        ))
    }

    pub(crate) fn lower_expr(&mut self, expr: &ValueExpr, depth: usize) -> Option<String> {
        if depth > 32 {
            return None;
        }
        if let Some(inner) = unsaturated(expr) {
            let term = self.lower_expr(&inner, depth + 1)?;
            return Some(self.bind_let(&saturate(&term)));
        }
        match expr {
            ValueExpr::F32(lit) => {
                if self.fp_format != "8 24" {
                    return None;
                }
                if let Some(pk) = lit.trim().strip_prefix("fp_param:") {
                    let binding = resolve_scalar_binding(self.contract, pk)?;
                    if let kverify_core::contract::FloatScalarValue::ConstantBits(bits) =
                        binding.resolve_f32_value(&self.contract.dims, pk).ok()?
                    {
                        return Some(f32_bits_to_smt2(bits));
                    }
                    let clean: String = pk
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .collect();
                    let sym = format!("__eq_param_{}", clean);
                    self.scalar_params.insert(pk.to_string());
                    return Some(sym);
                }
                let bits = parse_const_f32_bits(lit)?;
                Some(f32_bits_to_smt2(bits))
            }
            ValueExpr::Var(_) | ValueExpr::Bits { .. } => None,
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                let tb = self.contract.tensors.get(tensor)?;
                if self.allow_untagged_2byte && tb.elem_bytes != 2 {
                    return None;
                }
                let raw_key = (tensor.clone(), byte_offset.clone());
                let key = match self.leaf_classes.get(&raw_key) {
                    Some(&cid) => self.class_reps[cid].clone(),
                    None => raw_key,
                };
                let idx = match self.leaf_indices.get(&key) {
                    Some(&i) => i,
                    None => {
                        let i = self.leaves.len();
                        self.leaves.push(key.clone());
                        self.leaf_indices.insert(key, i);
                        i
                    }
                };
                Some(format!("__eq_in_{}", idx))
            }
            ValueExpr::FromInt(e, bits, signed) => {
                if self.fp_format != "8 24" {
                    return None;
                }
                crate::verify_num::int_to_fp_smt(e, *bits, *signed)
            }
            ValueExpr::Unary { op, arg } => {
                if self.fp_format != "8 24" && op != "copy" && op != "initial_read" {
                    return None;
                }
                let a = self.lower_expr(arg, depth + 1)?;
                let (op, mode) = rounding(op);
                let rhs = match op {
                    "copy" | "initial_read" => return Some(a),
                    "ext_f16" | "ext_bf16" => {
                        if a.starts_with("__eq_in_")
                            && self
                                .source_formats
                                .insert(a.clone(), op.into())
                                .is_none_or(|old| old == op)
                        {
                            return Some(a);
                        }
                        return None;
                    }
                    "neg" => format!("(fp.neg {})", a),
                    "abs" => format!("(fp.abs {})", a),
                    "sqrt" | "vsqrt" => format!("(fp.sqrt {mode} {})", a),
                    "rcp" => format!(
                        "(fp.div {mode} {} {})",
                        f32_bits_to_smt2(1.0f32.to_bits()),
                        a
                    ),
                    "rsqrt" | "vrsqrt" => format!(
                        "(fp.div {mode} {} (fp.sqrt {mode} {}))",
                        f32_bits_to_smt2(1.0f32.to_bits()),
                        a
                    ),
                    "ex2_approx" | "ex2_approx_ftz" | "lg2_approx" | "lg2_approx_ftz"
                    | "rsqrt_approx" | "rsqrt_approx_ftz"
                        if self.contract.approx_semantics
                            == Some(ApproxSemantics::SharedDeterministic) =>
                    {
                        let fn_name = format!("__det_approx_{}", op);
                        self.approx_decls.insert(format!(
                            "(declare-fun {} ((_ FloatingPoint 8 24)) (_ FloatingPoint 8 24))\n",
                            fn_name
                        ));
                        format!("({} {})", fn_name, a)
                    }

                    "cvt_f16" | "cvt_bf16" => narrow_float_smt(op, &a, mode)?,
                    "ceil" => format!("(fp.roundToIntegral RTP {})", a),
                    "ceil_ftz" => {
                        let fa = self.flush_subnormal(&a);
                        let raw = self.bind_let(&format!("(fp.roundToIntegral RTP {})", fa));
                        return Some(self.flush_subnormal(&raw));
                    }
                    _ => return None,
                };
                Some(self.bind_let(&rhs))
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let (op, mode) = rounding(op);
                if self.fp_format != "8 24"
                    && !matches!(
                        op,
                        "add"
                            | "vadd"
                            | "fadd"
                            | "sub"
                            | "vsub"
                            | "fsub"
                            | "mul"
                            | "vmul"
                            | "fmul"
                            | "div"
                            | "vdiv"
                            | "fdiv"
                            | "max"
                            | "vmax"
                            | "min"
                            | "vmin"
                    )
                {
                    return None;
                }
                if op == "fma" || op == "fma_ftz" {
                    if let ValueExpr::Binary {
                        op: pair_op,
                        lhs: a_e,
                        rhs: b_e,
                        ..
                    } = lhs.as_ref()
                    {
                        if pair_op == "fma_pair" {
                            let mut a = self.lower_expr(a_e, depth + 1)?;
                            let mut b = self.lower_expr(b_e, depth + 1)?;
                            let mut c = self.lower_expr(rhs, depth + 1)?;
                            if op == "fma_ftz" {
                                a = self.flush_subnormal(&a);
                                b = self.flush_subnormal(&b);
                                c = self.flush_subnormal(&c);
                            }
                            let res = self.bind_let(&format!("(fp.fma {mode} {} {} {})", a, b, c));
                            if op == "fma_ftz" {
                                return Some(self.flush_subnormal(&res));
                            }
                            return Some(res);
                        }
                    }
                }
                let mut l = self.lower_expr(lhs, depth + 1)?;
                let mut r = self.lower_expr(rhs, depth + 1)?;
                let low = op.to_ascii_lowercase();
                let is_ftz = low.ends_with("_ftz");
                if is_ftz && !low.contains("approx") {
                    l = self.flush_subnormal(&l);
                    r = self.flush_subnormal(&r);
                }
                let term = match low.as_str() {
                    "add" | "add_ftz" | "vadd" | "fadd" | "atomic_add_f32"
                    | "atomic_add_f32_ftz" => {
                        format!("(fp.add {mode} {} {})", l, r)
                    }
                    "sub" | "sub_ftz" | "vsub" | "fsub" => format!("(fp.sub {mode} {} {})", l, r),
                    "mul" | "mul_ftz" | "vmul" | "fmul" => format!("(fp.mul {mode} {} {})", l, r),
                    "div" | "div_ftz" | "vdiv" | "fdiv" => {
                        format!("(fp.div {mode} {} {})", l, r)
                    }
                    "div_approx" | "div_approx_ftz" | "div_full" | "div_full_ftz"
                        if self.contract.approx_semantics
                            == Some(ApproxSemantics::SharedDeterministic) =>
                    {
                        let fn_name = format!("__det_approx_{}", low);
                        self.approx_decls.insert(format!(
                            "(declare-fun {} ((_ FloatingPoint 8 24) (_ FloatingPoint 8 24)) (_ FloatingPoint 8 24))\n",
                            fn_name
                        ));
                        format!("({} {} {})", fn_name, l, r)
                    }
                    "max" | "max_ftz" | "vmax" => format!("(fp.max {} {})", l, r),
                    "min" | "min_ftz" | "vmin" => format!("(fp.min {} {})", l, r),
                    _ => return None,
                };
                let bound = self.bind_let(&term);
                if is_ftz && !low.contains("approx") {
                    Some(self.flush_subnormal(&bound))
                } else {
                    Some(bound)
                }
            }
            ValueExpr::Select {
                cond_bool: Some(cb),
                then_val,
                else_val,
                ..
            } => {
                let cs = self.lower_cond_bool(cb, depth + 1)?;
                let tv = self.lower_expr(then_val, depth + 1)?;
                let ev = self.lower_expr(else_val, depth + 1)?;
                Some(self.bind_let(&format!("(ite {} {} {})", cs, tv, ev)))
            }
            ValueExpr::Select { .. } | ValueExpr::Reduce { .. } => None,
        }
    }
}

fn extract_gm_writes<'a>(
    kernel: &'a AnalyzedKernel,
) -> (Vec<&'a LoweredMemOp>, BTreeMap<String, ValueExpr>) {
    let mut origin: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut gm_writes = Vec::new();
    for mop in &kernel.mem_ops {
        if mop.kind == MemKind::Write && mop.space != "gm" {
            if let Some(ref ve) = mop.value_expr {
                if !mop.active_loops.is_empty()
                    || mop.logical_lo.first_unknown().is_some()
                    || mop.physical_lo.first_unknown().is_some()
                {
                    continue;
                }
                let mut read = false;
                let valid=kernel.mem_ops.iter().filter(|r|r.space==mop.space && r.op_id!=mop.op_id).all(|r|{
                    if r.kind!=MemKind::Read {
                        return matches!((mop.physical_hi.eval_const_i64(),r.physical_lo.eval_const_i64()),(Some(a),Some(b)) if a<=b)
                            || matches!((r.physical_hi.eval_const_i64(),mop.physical_lo.eval_const_i64()),(Some(a),Some(b)) if a<=b);
                    }
                    if r.buffer!=mop.buffer || r.logical_lo!=mop.logical_lo {return true;}
                    read=true;
                    r.seq_order>mop.seq_order && r.active_loops.is_empty() && r.physical_lo==mop.physical_lo && r.physical_hi==mop.physical_hi && r.logical_hi==mop.logical_hi && (mop.guard==BoolExpr::Lit(true) || mop.guard==r.guard)
                    && (r.unit==mop.unit || kernel.sync_ops.iter().any(|signal| {
                        signal.kind==SyncKind::Signal && signal.seq_order>mop.seq_order
                        && signal.src_unit==mop.unit && signal.dst_unit==r.unit && signal.guard==mop.guard && signal.active_loops.is_empty()
                        && kernel.sync_ops.iter().any(|wait|wait.kind==SyncKind::Wait && wait.channel==signal.channel && wait.flag_id==signal.flag_id && wait.guard==signal.guard && wait.seq_order>signal.seq_order && wait.seq_order<r.seq_order && wait.active_loops.is_empty())
                    }))
                });
                if valid && read {
                    origin.insert(format!("{}@{:?}", mop.buffer, mop.logical_lo), ve.clone());
                }
            }
        } else if (mop.kind == MemKind::Write || mop.kind == MemKind::AtomicRmw)
            && mop.space == "gm"
        {
            gm_writes.push(mop);
        }
    }
    (gm_writes, origin)
}

pub fn verify_schedule_isomorphism(
    base_k: &AnalyzedKernel,
    cand_k: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings = Vec::new();
    let mut unknowns = Vec::new();

    if [base_k, cand_k].iter().any(|k| {
        k.lifecycle_ops
            .iter()
            .any(|e| e.kind == LifecycleKind::TmaTensorWrite)
    }) {
        return (
            findings,
            vec!["Tensor transfer output state is not represented by explicit stores".into()],
        );
    }
    if contract.approx_semantics != Some(ApproxSemantics::SharedDeterministic)
        && (kernel_uses_approx_fp(base_k) || kernel_uses_approx_fp(cand_k))
    {
        let msg = match contract.approx_semantics {
            Some(ApproxSemantics::IndependentErrorBand) => {
                "Observational equivalence under IndependentErrorBand is inconclusive for hardware approximate transcendental/reciprocal instructions"
            }
            Some(ApproxSemantics::SharedDeterministic) => "",
            None => {
                "Observational equivalence without explicit approx_semantics is inconclusive for hardware approximate transcendental/reciprocal instructions"
            }
        };
        unknowns.push(msg.to_string());
        return (findings, unknowns);
    }

    if kernel_has_multiblock_float_atomic_race(base_k, contract, arch, z3)
        || kernel_has_multiblock_float_atomic_race(cand_k, contract, arch, z3)
    {
        unknowns.push("Floating atomic updates lack a unique serialization order".to_string());
        return (findings, unknowns);
    }

    let (base_writes, base_origin) = extract_gm_writes(base_k);
    let (cand_writes, cand_origin) = extract_gm_writes(cand_k);

    if base_writes.len() != cand_writes.len() {
        unknowns.push(format!(
            "Baseline has {} GM writes vs candidate {}; schedule unrolling equivalence inconclusive",
            base_writes.len(),
            cand_writes.len()
        ));
        return (findings, unknowns);
    }
    let total_writes = base_writes.len();

    let rules = val_equiv_rules();
    let max_tid = (contract.threads_per_block - 1).max(0);

    for (idx, (b_op, c_op)) in base_writes.into_iter().zip(cand_writes).enumerate() {
        if b_op.buffer != c_op.buffer || b_op.kind != c_op.kind {
            unknowns.push(format!("Write targets or operation kinds differ at {idx}"));
            continue;
        }

        if b_op.active_loops.len() != c_op.active_loops.len() {
            unknowns.push(format!(
                "Active loop nesting depth differs on write #{} ({} vs {}); schedule equivalence inconclusive",
                idx,
                b_op.active_loops.len(),
                c_op.active_loops.len()
            ));
            continue;
        }
        let mut locals = BTreeSet::new();
        for op in [b_op, c_op] {
            kverify_ir::expr::collect_bool_vars(&op.guard, &mut locals);
            kverify_ir::expr::collect_sym_vars(&op.logical_lo, &mut locals);
            kverify_ir::expr::collect_sym_vars(&op.logical_hi, &mut locals);
        }
        if locals
            .iter()
            .any(|v| v.starts_with('%') || v.starts_with("__f2i_"))
        {
            unknowns.push(format!("Unaligned local symbol on write {idx}"));
            continue;
        }
        let mut aligned_c_guard = c_op.guard.clone();
        let mut aligned_c_lo = c_op.logical_lo.clone();
        let mut aligned_c_hi = c_op.logical_hi.clone();
        let mut aligned_c_ve = c_op.value_expr.clone();
        let mut outer = Vec::new();
        let mut loop_align_failed = false;
        let mut renaming = Vec::new();
        for (&b, &c) in b_op.active_loops.iter().zip(&c_op.active_loops) {
            let original = &cand_k.loops[c].iv_name;
            let target = &base_k.loops[b].iv_name;
            if original != target {
                renaming.push((
                    original.clone(),
                    format!("__kv_aligned_iv_{c}"),
                    target.clone(),
                ));
            }
        }
        let substitutions = renaming
            .iter()
            .map(|(src, tmp, _)| (src, tmp))
            .chain(renaming.iter().map(|(_, tmp, dst)| (tmp, dst)))
            .collect::<Vec<_>>();
        for &(src, dst) in &substitutions {
            let to = SymExpr::Var(dst.clone());
            aligned_c_guard = subst_bool(&aligned_c_guard, src, &to);
            aligned_c_lo = subst_sym(&aligned_c_lo, src, &to);
            aligned_c_hi = subst_sym(&aligned_c_hi, src, &to);
            aligned_c_ve = aligned_c_ve.map(|v| subst_value_sym(&v, src, &to));
        }
        for (&blid, &clid) in b_op.active_loops.iter().zip(c_op.active_loops.iter()) {
            let (Some(blp), Some(clp)) = (base_k.loops.get(blid), cand_k.loops.get(clid)) else {
                loop_align_failed = true;
                break;
            };
            let mut c_tc = clp.trip_count.clone();
            for &(src, dst) in &substitutions {
                c_tc = subst_sym(&c_tc, src, &SymExpr::Var(dst.clone()));
            }
            let check = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, base_k, &outer)?;
                ctx.check_single(
                    z3,
                    &BoolExpr::Lit(true),
                    &BoolExpr::cmp(CmpOp::Ne, blp.trip_count.clone(), c_tc),
                    &[],
                )
            })();
            match check {
                Ok(SatOutcome::Unsat) => outer.push(blid),
                Ok(SatOutcome::Sat(_)) => {
                    unknowns.push(format!(
                        "Loop trip counts differ before binding write {idx}"
                    ));
                    loop_align_failed = true;
                    break;
                }
                Ok(SatOutcome::Unknown(e)) | Err(e) => {
                    unknowns.push(e);
                    loop_align_failed = true;
                    break;
                }
            }
        }
        if loop_align_failed {
            unknowns.push(format!("Missing loop descriptor on write #{}", idx));
            continue;
        }

        z3.record(&format!("address output_{idx}"));
        let mut index_diverged = false;
        let res_iso: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
            ctx.declare_bounded_var("tid", 0, max_tid);
            let guard_mismatch = BoolExpr::Xor(
                Box::new(b_op.guard.clone()),
                Box::new(aligned_c_guard.clone()),
            );
            let addr_mismatch = BoolExpr::and(
                b_op.guard.clone(),
                BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Ne, b_op.logical_lo.clone(), aligned_c_lo.clone()),
                    BoolExpr::cmp(CmpOp::Ne, b_op.logical_hi.clone(), aligned_c_hi.clone()),
                ),
            );
            let diff = BoolExpr::or(guard_mismatch, addr_mismatch);
            match ctx.check_single(
                z3,
                &BoolExpr::Lit(true),
                &diff,
                &["block_idx", "tid", "step"],
            )? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    index_diverged = true;
                    unknowns.push(format!(
                        "Inconclusive index isomorphism check on write #{}: {}",
                        idx, r
                    ));
                }
                SatOutcome::Sat(_) => {
                    index_diverged = true;
                    unknowns.push(format!(
                        "Schedule differs at write {idx}, final state not determined"
                    ));
                }
            }
            Ok(())
        })();
        if let Err(e) = res_iso {
            unknowns.push(e);
            continue;
        }
        if index_diverged {
            continue;
        }

        let (Some(raw_b_ve), Some(raw_c_ve)) = (b_op.value_expr.as_ref(), aligned_c_ve.as_ref())
        else {
            unknowns.push(format!("Missing lifted value DAG on write #{}", idx));
            continue;
        };

        let (Some(res_b_ve), Some(res_c_ve)) = (
            resolve_sram_origin(raw_b_ve, &base_origin, 0),
            resolve_sram_origin(raw_c_ve, &cand_origin, 0),
        ) else {
            unknowns.push(format!(
                "Exceeded recursion depth resolving SRAM origin on write #{}",
                idx
            ));
            continue;
        };

        let mut b_lanes = Vec::new();
        let mut c_lanes = Vec::new();
        flatten_vec_pack(&res_b_ve, &mut b_lanes);
        flatten_vec_pack(&res_c_ve, &mut c_lanes);
        if b_lanes.len() != c_lanes.len() {
            unknowns.push(format!(
                "Vector store lane arity differs on write #{} ({} vs {})",
                idx,
                b_lanes.len(),
                c_lanes.len()
            ));
            continue;
        }

        'lanes: for (lane_idx, (b_lane, c_lane)) in b_lanes.into_iter().zip(c_lanes).enumerate() {
            let mut symbols = BTreeSet::new();
            for lane in [b_lane, c_lane] {
                kverify_ir::expr::collect_val_sym_vars(lane, &mut symbols);
            }
            if symbols
                .iter()
                .any(|v| v.starts_with('%') || v.starts_with("__f2i_"))
            {
                unknowns.push(format!(
                    "Unaligned local symbol on write {idx} lane {lane_idx}"
                ));
                continue;
            }
            let mut leaves: Vec<(String, SymExpr)> = Vec::new();
            collect_input_leaves(b_lane, &mut leaves);
            collect_input_leaves(c_lane, &mut leaves);

            if leaves
                .iter()
                .any(|(name, _)| !contract.tensors.contains_key(name))
            {
                unknowns.push(format!("Unresolved SRAM version on write {idx}"));
                continue;
            }
            let mut leaf_classes: BTreeMap<(String, SymExpr), usize> = BTreeMap::new();
            let mut class_reps: Vec<(String, SymExpr)> = Vec::new();
            let mut offset_partition_failed = false;

            for (t_name, off_e) in &leaves {
                let mut matched_cls = None;
                for (cid, (rep_t, rep_off)) in class_reps.iter().enumerate() {
                    if rep_t != t_name {
                        continue;
                    }
                    if rep_off == off_e {
                        matched_cls = Some(cid);
                        break;
                    }
                    let eq_check: Result<bool, String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
                        ctx.declare_bounded_var("tid", 0, max_tid);
                        let neq = BoolExpr::cmp(CmpOp::Ne, rep_off.clone(), off_e.clone());
                        match z3.probe(|z3| ctx.check_single(z3, &b_op.guard, &neq, &[]))? {
                            SatOutcome::Unsat => Ok(true),
                            SatOutcome::Sat(_) | SatOutcome::Unknown(_) => Ok(false),
                        }
                    })();
                    match eq_check {
                        Ok(true) => {
                            matched_cls = Some(cid);
                            break;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            unknowns.push(e);
                            offset_partition_failed = true;
                            break;
                        }
                    }
                }
                if offset_partition_failed {
                    break;
                }
                let assigned = match matched_cls {
                    Some(c) => c,
                    None => {
                        let nc = class_reps.len();
                        class_reps.push((t_name.clone(), off_e.clone()));
                        nc
                    }
                };
                leaf_classes.insert((t_name.clone(), off_e.clone()), assigned);
            }
            if offset_partition_failed {
                continue;
            }

            let mut b_rec = RecExpr::default();
            let mut c_rec = RecExpr::default();
            let b_root = lower_resolved_to_egraph(b_lane, &leaf_classes, &mut b_rec, 0);
            let c_root = lower_resolved_to_egraph(c_lane, &leaf_classes, &mut c_rec, 0);
            let mut egraph_matched = false;
            if let (Some(br), Some(cr)) = (b_root, c_root) {
                let runner = Runner::default()
                    .with_iter_limit(8)
                    .with_node_limit(2048)
                    .with_expr(&b_rec)
                    .with_expr(&c_rec)
                    .run(&rules);
                if runner.egraph.find(runner.roots[0]) == runner.egraph.find(runner.roots[1]) {
                    let _ = (br, cr);
                    egraph_matched = true;
                    z3.record(&format!(
                        "structural_eq output_{idx}_lane_{lane_idx} egraph left={b_rec:?} right={c_rec:?} inputs={leaf_classes:?}"
                    ));
                }
            }

            if let (
                ValueExpr::Bits {
                    ty,
                    width,
                    value: a,
                },
                ValueExpr::Bits {
                    ty: ty2,
                    width: w,
                    value: b,
                },
            ) = (b_lane, c_lane)
            {
                if width == w
                    && ty == ty2
                    && total_writes == 1
                    && b_op.active_loops.is_empty()
                    && contract.threads_per_block == 1
                    && b_op.kind == MemKind::Write
                {
                    let query = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
                        let script =
                            format!("(assert (distinct (_ bv{a} {width}) (_ bv{b} {width})))");
                        ctx.check_qf_fp_with_offsets(
                            z3,
                            &b_op.guard,
                            &[],
                            &script,
                            &["block_idx", "tid"],
                            2500,
                        )
                    })();
                    match query {
                        Ok(SatOutcome::Unsat) => (),
                        Ok(SatOutcome::Sat(witness)) => {
                            let mut locs = Vec::new();
                            if let Some(sr) = base_k.locations.op_sites.get(&b_op.op_id) {
                                locs.push(sr.into_location("baseline"));
                            }
                            if let Some(sr) = cand_k.locations.op_sites.get(&c_op.op_id) {
                                locs.push(sr.into_location("candidate"));
                            }
                            findings.push(
                                Finding::violation(
                                    "equivalence",
                                    "OBSERVATIONAL_VALUE_DIVERGENCE",
                                    format!(
                                        "{ty} output differs at {} lane {lane_idx} ({a} vs {b})",
                                        b_op.buffer
                                    ),
                                    witness,
                                )
                                .with_locations(locs)
                                .with_contract_fields(vec![format!("tensors.{}", b_op.buffer)]),
                            );
                        }
                        Ok(SatOutcome::Unknown(e)) | Err(e) => unknowns.push(e),
                    }
                    continue;
                }
            }
            if egraph_matched {
                fn lower_pure_copy_sym(
                    ve: &ValueExpr,
                    leaf_classes: &BTreeMap<(String, SymExpr), usize>,
                    class_reps: &[(String, SymExpr)],
                    contract: &KernelContract,
                    depth: usize,
                ) -> Option<SymExpr> {
                    if depth > 28 {
                        return None;
                    }
                    match ve {
                        ValueExpr::Input {
                            tensor,
                            byte_offset,
                        } => {
                            let tb = contract.tensors.get(tensor)?;
                            let bits = u8::try_from(tb.elem_bytes.checked_mul(8)?).ok()?;
                            if !matches!(bits, 8 | 16 | 32 | 64) {
                                return None;
                            }
                            let raw_key = (tensor.clone(), byte_offset.clone());
                            let (rep_t, rep_off) = match leaf_classes.get(&raw_key) {
                                Some(&cid) => class_reps[cid].clone(),
                                None => raw_key,
                            };
                            Some(SymExpr::UninterpretedLoad {
                                tensor: rep_t,
                                index: Box::new(rep_off),
                                bits,
                                signed: false,
                            })
                        }
                        ValueExpr::Unary { op, arg } if op == "copy" || op == "initial_read" => {
                            lower_pure_copy_sym(arg, leaf_classes, class_reps, contract, depth + 1)
                        }
                        ValueExpr::Select {
                            cond_bool: Some(cb),
                            then_val,
                            else_val,
                            ..
                        } if cb.first_unknown().is_none() => {
                            let tv = lower_pure_copy_sym(
                                then_val,
                                leaf_classes,
                                class_reps,
                                contract,
                                depth + 1,
                            )?;
                            let ev = lower_pure_copy_sym(
                                else_val,
                                leaf_classes,
                                class_reps,
                                contract,
                                depth + 1,
                            )?;
                            Some(SymExpr::Ite {
                                cond: cb.clone(),
                                then_val: Box::new(tv),
                                else_val: Box::new(ev),
                            })
                        }
                        _ => None,
                    }
                }
                if let (Some(bs), Some(cs)) = (
                    lower_pure_copy_sym(b_lane, &leaf_classes, &class_reps, contract, 0),
                    lower_pure_copy_sym(c_lane, &leaf_classes, &class_reps, contract, 0),
                ) {
                    let copy_res: Result<bool, String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
                        ctx.declare_bounded_var("tid", 0, max_tid);
                        if !ctx.can_compile_sym(&bs) || !ctx.can_compile_sym(&cs) {
                            return Ok(false);
                        }
                        let neq = BoolExpr::cmp(CmpOp::Ne, bs, cs);
                        Ok(matches!(
                            ctx.check_single(z3, &b_op.guard, &neq, &[])?,
                            SatOutcome::Unsat
                        ))
                    })();
                    if matches!(copy_res, Ok(true)) {
                        continue 'lanes;
                    }
                }

                let mut native16_ok = true;
                for fmt16 in ["5 11", "8 8"] {
                    let mut b16 = QfFpEquivBuilder::with_native_16bit(
                        contract,
                        &leaf_classes,
                        &class_reps,
                        fmt16,
                    );
                    let (Some(bf16), Some(cf16)) =
                        (b16.lower_expr(b_lane, 0), b16.lower_expr(c_lane, 0))
                    else {
                        native16_ok = false;
                        break;
                    };
                    let mut s16 = String::new();
                    let mut tleaves16: Vec<(String, String, Option<SymExpr>)> =
                        Vec::with_capacity(b16.leaves.len());
                    for (li, (t_name, off_e)) in b16.leaves.iter().enumerate() {
                        let fp_sym = format!("__eq_in_{}", li);
                        tleaves16.push((fp_sym.clone(), t_name.clone(), Some(off_e.clone())));
                        s16.push_str(&format!(
                            "(declare-const {fp_sym} (_ FloatingPoint {fmt16}))\n"
                        ));
                        let dom = contract
                            .tensors
                            .get(t_name)
                            .and_then(|tb| tb.value_domain)
                            .map_or(FloatValueDomain::Finite, |vd| vd);
                        match dom {
                            FloatValueDomain::Finite => {
                                s16.push_str(&format!(
                                    "(assert (and (not (fp.isNaN {fp_sym})) (not (fp.isInfinite {fp_sym}))))\n"
                                ));
                            }
                            FloatValueDomain::NonNegativeFinite => {
                                s16.push_str(&format!(
                                    "(assert (and (not (fp.isNaN {fp_sym})) (not (fp.isInfinite {fp_sym})) (fp.geq {fp_sym} (_ +zero {fmt16}))))\n"
                                ));
                            }
                            FloatValueDomain::PositiveFinite => {
                                s16.push_str(&format!(
                                    "(assert (and (not (fp.isNaN {fp_sym})) (not (fp.isInfinite {fp_sym})) (fp.gt {fp_sym} (_ +zero {fmt16}))))\n"
                                ));
                            }
                            FloatValueDomain::LogProb => {
                                s16.push_str(&format!(
                                    "(assert (and (not (fp.isNaN {fp_sym})) (not (and (fp.isInfinite {fp_sym}) (fp.isPositive {fp_sym}))) (fp.leq {fp_sym} (_ +zero {fmt16}))))\n"
                                ));
                            }
                            FloatValueDomain::MaskedLogit => {
                                s16.push_str(&format!(
                                    "(assert (and (not (fp.isNaN {fp_sym})) (not (and (fp.isInfinite {fp_sym}) (fp.isPositive {fp_sym})))))\n"
                                ));
                            }
                        }
                    }
                    s16.push_str(&b16.defs);
                    s16.push_str(&format!("(assert (not (= {bf16} {cf16})))\n"));
                    let r16: Result<bool, String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
                        ctx.declare_bounded_var("tid", 0, max_tid);
                        if !tleaves16
                            .iter()
                            .all(|(_, _, oe)| oe.as_ref().is_some_and(|e| ctx.can_compile_sym(e)))
                        {
                            return Ok(false);
                        }
                        Ok(matches!(
                            ctx.check_combined_int_fp(
                                z3,
                                &b_op.guard,
                                &tleaves16,
                                &b16.int_bool_bindings,
                                &s16,
                                &["block_idx", "tid", "step"],
                                6000,
                            )?,
                            SatOutcome::Unsat
                        ))
                    })();
                    if !matches!(r16, Ok(true)) {
                        native16_ok = false;
                        break;
                    }
                }
                if native16_ok {
                    continue 'lanes;
                }
            }

            let mut fp_builder = QfFpEquivBuilder::new(contract, &leaf_classes, &class_reps);
            let b_fp_opt = fp_builder.lower_expr(b_lane, 0);
            let c_fp_opt = fp_builder.lower_expr(c_lane, 0);
            let (Some(b_fp), Some(c_fp)) = (b_fp_opt, c_fp_opt) else {
                unknowns.push(format!(
                    "Inconclusive non-QF_FP expression equivalence on write #{} lane #{}: {} vs {}",
                    idx, lane_idx, b_rec, c_rec
                ));
                continue;
            };

            let mut script = String::new();
            let mut tensor_leaves: Vec<(String, String, Option<SymExpr>)> =
                Vec::with_capacity(fp_builder.leaves.len());
            for (li, (t_name, off_e)) in fp_builder.leaves.iter().enumerate() {
                let fp_sym = format!("__eq_in_{}", li);
                tensor_leaves.push((fp_sym.clone(), t_name.clone(), Some(off_e.clone())));
                if !contract.tensors.get(t_name).is_some_and(|tb| {
                    crate::verify_num::declare_input(
                        &fp_sym,
                        tb.elem_bytes,
                        fp_builder.source_formats.get(&fp_sym).map(String::as_str),
                        &mut script,
                    )
                    .is_some()
                }) {
                    unknowns.push(format!("Unresolved source precision for {t_name}"));
                    continue 'lanes;
                }
                let (dom, min_bits, max_bits) = match contract.tensors.get(t_name) {
                    Some(tb) => (
                        match tb.value_domain {
                            Some(vd) => vd,
                            None => FloatValueDomain::Finite,
                        },
                        tb.min_abs_f32_bits,
                        tb.max_abs_f32_bits,
                    ),
                    None => (FloatValueDomain::Finite, None, None),
                };
                emit_num_domain_smt2(&fp_sym, dom, min_bits, max_bits, &mut script);
            }
            for pk in &fp_builder.scalar_params {
                let clean: String = pk
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let sym = format!("__eq_param_{}", clean);
                script.push_str(&format!("(declare-const {} (_ FloatingPoint 8 24))\n", sym));
                let Some(sb) = resolve_scalar_binding(contract, pk) else {
                    unknowns.push(format!("Unbound float parameter {pk}"));
                    continue;
                };
                let (dom, min_bits, max_bits) = (
                    sb.value_domain.map_or(FloatValueDomain::Finite, |v| v),
                    sb.min_abs_f32_bits,
                    sb.max_abs_f32_bits,
                );
                emit_num_domain_smt2(&sym, dom, min_bits, max_bits, &mut script);
            }
            for ad in &fp_builder.approx_decls {
                script.push_str(ad);
            }
            script.push_str(&fp_builder.defs);
            let active_tol = contract
                .output_tolerances
                .get(&b_op.buffer)
                .copied()
                .filter(|t| t.is_nonzero());

            let fp_res: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
                ctx.declare_bounded_var("tid", 0, max_tid);
                let exact_offs = tensor_leaves
                    .iter()
                    .all(|(_, _, oe)| oe.as_ref().is_some_and(|e| ctx.can_compile_sym(e)));
                if !exact_offs {
                    unknowns.push(format!(
                        "Inconclusive non-closed address offset in equivalence check on write #{} lane #{}",
                        idx, lane_idx
                    ));
                    return Ok(());
                }
                let outcome = match active_tol {
                    None => {
                        let mut exact_script = script.clone();
                        exact_script.push_str(&format!("(assert (not (= {} {})))\n", b_fp, c_fp));
                        ctx.check_combined_int_fp(
                            z3,
                            &b_op.guard,
                            &tensor_leaves,
                            &fp_builder.int_bool_bindings,
                            &exact_script,
                            &["block_idx", "tid", "step"],
                            6000,
                        )?
                    }
                    Some(tol) => {
                        let upper_32 = build_tolerance_violation_assertion_f32(&b_fp, &c_fp, tol);
                        let mut upper_32_script = script.clone();
                        upper_32_script.push_str(&upper_32);
                        let probe_32 = z3.probe(|pz3| {
                            ctx.check_combined_int_fp(
                                pz3,
                                &b_op.guard,
                                &tensor_leaves,
                                &fp_builder.int_bool_bindings,
                                &upper_32_script,
                                &["block_idx", "tid", "step"],
                                12000,
                            )
                        })?;
                        match probe_32 {
                            SatOutcome::Unsat => SatOutcome::Unsat,
                            SatOutcome::Unknown(r) => SatOutcome::Unknown(r),
                            SatOutcome::Sat(_) => {
                                let lower_64 = build_tolerance_violation_assertion_f64(
                                    &b_fp, &c_fp, tol, false,
                                );
                                let mut lower_64_script = script.clone();
                                lower_64_script.push_str(&lower_64);
                                let res_lo64 = ctx.check_combined_int_fp(
                                    z3,
                                    &b_op.guard,
                                    &tensor_leaves,
                                    &fp_builder.int_bool_bindings,
                                    &lower_64_script,
                                    &["block_idx", "tid", "step"],
                                    16000,
                                )?;
                                match res_lo64 {
                                    SatOutcome::Sat(w) => SatOutcome::Sat(w),
                                    SatOutcome::Unknown(r) => SatOutcome::Unknown(r),
                                    SatOutcome::Unsat => {
                                        let upper_64 = build_tolerance_violation_assertion_f64(
                                            &b_fp, &c_fp, tol, true,
                                        );
                                        let mut upper_64_script = script.clone();
                                        upper_64_script.push_str(&upper_64);
                                        let probe_64 = z3.probe(|pz3| {
                                            ctx.check_combined_int_fp(
                                                pz3,
                                                &b_op.guard,
                                                &tensor_leaves,
                                                &fp_builder.int_bool_bindings,
                                                &upper_64_script,
                                                &["block_idx", "tid", "step"],
                                                16000,
                                            )
                                        })?;
                                        match probe_64 {
                                            SatOutcome::Unsat => SatOutcome::Unsat,
                                            SatOutcome::Unknown(r) => SatOutcome::Unknown(r),
                                            SatOutcome::Sat(_) => SatOutcome::Unknown(
                                                "Tolerance boundary falls within binary64 directed-rounding ulp"
                                                    .to_string(),
                                            ),
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
                match outcome {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive QF_FP equivalence check on write #{} lane #{}: {}",
                            idx, lane_idx, r
                        ));
                    }
                    SatOutcome::Sat(_)
                        if !fp_builder.approx_decls.is_empty()
                            || total_writes != 1
                            || !b_op.active_loops.is_empty()
                            || contract.threads_per_block > 1
                            || b_op.kind != MemKind::Write =>
                    {
                        unknowns.push("A local value difference does not establish distinct final hardware outputs".into());
                    }
                    SatOutcome::Sat(witness) => {
                        let mut locs = Vec::new();
                        if let Some(sr) = base_k.locations.op_sites.get(&b_op.op_id) {
                            locs.push(sr.into_location("baseline"));
                        }
                        if let Some(sr) = cand_k.locations.op_sites.get(&c_op.op_id) {
                            locs.push(sr.into_location("candidate"));
                        }
                        let storage_inputs = crate::verify_num::build_storage_input_witnesses(
                            &tensor_leaves,
                            &fp_builder.source_formats,
                            contract,
                            &witness,
                        );
                        let mut cfields = vec![format!("tensors.{}", b_op.buffer)];
                        if active_tol.is_some() {
                            cfields.push(format!("output_tolerances.{}", b_op.buffer));
                        }
                        let msg = match active_tol {
                            Some(tol) => format!(
                                "Observational IEEE-754 output divergence exceeds tolerance (atol={:e}, rtol={:e}, symmetric={}) on '{}' lane #{}: {} vs {}",
                                tol.atol(),
                                tol.rtol(),
                                tol.symmetric,
                                b_op.buffer,
                                lane_idx,
                                b_rec,
                                c_rec
                            ),
                            None => format!(
                                "Observational IEEE-754 output divergence proved on '{}' lane #{}: {} != {}",
                                b_op.buffer, lane_idx, b_rec, c_rec
                            ),
                        };
                        findings.push(
                            Finding::violation(
                                "equivalence",
                                "OBSERVATIONAL_VALUE_DIVERGENCE",
                                msg,
                                witness,
                            )
                            .with_locations(locs)
                            .with_contract_fields(cfields)
                            .with_storage_inputs(storage_inputs),
                        );
                    }
                }
                Ok(())
            })();
            if let Err(e) = fp_res {
                unknowns.push(e);
            }
        }
    }

    (findings, unknowns)
}

fn value_expr_has_approx(ve: &ValueExpr) -> bool {
    match ve {
        ValueExpr::Unary { op, arg } => op.contains("approx") || value_expr_has_approx(arg),
        ValueExpr::Binary { op, lhs, rhs, .. } => {
            op.contains("approx")
                || op.starts_with("div_full")
                || value_expr_has_approx(lhs)
                || value_expr_has_approx(rhs)
        }
        ValueExpr::Select {
            then_val, else_val, ..
        } => value_expr_has_approx(then_val) || value_expr_has_approx(else_val),
        ValueExpr::Reduce { arg, .. } => value_expr_has_approx(arg),
        ValueExpr::F32(_)
        | ValueExpr::Bits { .. }
        | ValueExpr::Var(_)
        | ValueExpr::FromInt(..)
        | ValueExpr::Input { .. } => false,
    }
}

fn kernel_uses_approx_fp(kernel: &AnalyzedKernel) -> bool {
    kernel
        .val_ops
        .iter()
        .any(|v| value_expr_has_approx(&v.value_expr))
        || kernel
            .mem_ops
            .iter()
            .any(|m| m.value_expr.as_ref().is_some_and(value_expr_has_approx))
}

fn is_fp_atomic_op(op: &str) -> bool {
    let low = op.to_ascii_lowercase();
    low.starts_with("atomic_add_f")
        || low.starts_with("atomic_add_bf")
        || low.starts_with("atomic_cas_f")
        || low.starts_with("atomic_min_f")
        || low.starts_with("atomic_max_f")
}

fn kernel_has_multiblock_float_atomic_race(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> bool {
    let has_nd_grid = contract.has_nd_grid();
    for mop in &kernel.mem_ops {
        if mop.space == "gm" && mop.kind == MemKind::AtomicRmw {
            let is_fp_atomic = mop.value_expr.as_ref().is_some_and(|ve| match ve {
                ValueExpr::Binary { op, .. } | ValueExpr::Unary { op, .. } => is_fp_atomic_op(op),
                _ => false,
            });
            if !is_fp_atomic {
                continue;
            }
            if contract.threads_per_block > 1
                || kernel.mem_ops.iter().any(|other| {
                    other.op_id != mop.op_id
                        && other.buffer == mop.buffer
                        && other.kind == MemKind::AtomicRmw
                })
            {
                return true;
            }
            let overlap = (|| -> Result<bool, String> {
                let mut ctx = SmtContext::new(contract)?;
                if has_nd_grid {
                    let axes = [
                        ("ctaid_x", Some(contract.grid_x_expr())),
                        ("ctaid_y", contract.grid_y_expr()),
                        ("ctaid_z", contract.grid_z_expr()),
                    ];
                    let mut neq_disj = BoolExpr::Lit(false);
                    for (base_var, gopt) in axes {
                        let ge = match gopt {
                            Some(gs) => kverify_ir::expr::parse_contract_expr(gs)?,
                            None => SymExpr::Const(1),
                        };
                        let c1_name = format!("__kv_{}_1", base_var);
                        let c2_name = format!("__kv_{}_2", base_var);
                        ctx.declare_var(&c1_name);
                        ctx.declare_var(&c2_name);
                        if let Some((_, hi)) = ctx.infer_bounds(&ge) {
                            ctx.set_var_bounds_i128(&c1_name, 0, (hi - 1).max(0));
                            ctx.set_var_bounds_i128(&c2_name, 0, (hi - 1).max(0));
                        }
                        ctx.add_constraint(BoolExpr::cmp(CmpOp::Ge, ge.clone(), SymExpr::Const(1)));
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Ge,
                            SymExpr::Var(c1_name.clone()),
                            SymExpr::Const(0),
                        ));
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Lt,
                            SymExpr::Var(c1_name.clone()),
                            ge.clone(),
                        ));
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Ge,
                            SymExpr::Var(c2_name.clone()),
                            SymExpr::Const(0),
                        ));
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Lt,
                            SymExpr::Var(c2_name.clone()),
                            ge,
                        ));
                        neq_disj = BoolExpr::or(
                            neq_disj,
                            BoolExpr::cmp(CmpOp::Ne, SymExpr::Var(c1_name), SymExpr::Var(c2_name)),
                        );
                    }
                    ctx.add_constraint(neq_disj);
                } else {
                    let bdim_e = kverify_ir::expr::parse_contract_expr(&contract.block_dim_expr)?;
                    ctx.declare_var("__kv_b1");
                    ctx.declare_var("__kv_b2");
                    if let Some((_, hi)) = ctx.infer_bounds(&bdim_e) {
                        ctx.set_var_bounds_i128("__kv_b1", 0, (hi - 1).max(0));
                        ctx.set_var_bounds_i128("__kv_b2", 0, (hi - 1).max(0));
                    }
                    ctx.add_constraint(BoolExpr::cmp(CmpOp::Ge, bdim_e.clone(), SymExpr::Const(2)));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var("__kv_b1".to_string()),
                        SymExpr::Const(0),
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Lt,
                        SymExpr::Var("__kv_b1".to_string()),
                        bdim_e.clone(),
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var("__kv_b2".to_string()),
                        SymExpr::Const(0),
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Lt,
                        SymExpr::Var("__kv_b2".to_string()),
                        bdim_e,
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Ne,
                        SymExpr::Var("__kv_b1".to_string()),
                        SymExpr::Var("__kv_b2".to_string()),
                    ));
                }
                let max_sb = (arch.sub_cores_per_core.max(1) - 1).max(0);
                ctx.declare_bounded_var("__kv_sb1", 0, max_sb);
                ctx.declare_bounded_var("__kv_sb2", 0, max_sb);
                let max_tid = (contract.threads_per_block - 1).max(0);
                ctx.declare_bounded_var("__kv_tid1", 0, max_tid);
                ctx.declare_bounded_var("__kv_tid2", 0, max_tid);
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var("__dma_row_1".to_string()),
                    SymExpr::Const(0),
                ));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var("__dma_row_2".to_string()),
                    SymExpr::Const(0),
                ));

                let sub_inst_sym = |e: &SymExpr, inst_idx: usize| -> SymExpr {
                    let mut out = subst_sym(
                        e,
                        "sub_block_idx",
                        &SymExpr::Var(format!("__kv_sb{}", inst_idx)),
                    );
                    out = subst_sym(&out, "tid", &SymExpr::Var(format!("__kv_tid{}", inst_idx)));
                    out = subst_sym(
                        &out,
                        "__dma_row",
                        &SymExpr::Var(format!("__dma_row_{}", inst_idx)),
                    );
                    if has_nd_grid {
                        out = subst_sym(&out, "block_idx", &SymExpr::Const(0));
                        out = subst_sym(
                            &out,
                            "ctaid_x",
                            &SymExpr::Var(format!("__kv_ctaid_x_{}", inst_idx)),
                        );
                        out = subst_sym(
                            &out,
                            "ctaid_y",
                            &SymExpr::Var(format!("__kv_ctaid_y_{}", inst_idx)),
                        );
                        out = subst_sym(
                            &out,
                            "ctaid_z",
                            &SymExpr::Var(format!("__kv_ctaid_z_{}", inst_idx)),
                        );
                    } else {
                        out = subst_sym(
                            &out,
                            "block_idx",
                            &SymExpr::Var(format!("__kv_b{}", inst_idx)),
                        );
                    }
                    for &lid in &mop.active_loops {
                        if let Some(lp) = kernel.loops.get(lid) {
                            out = subst_sym(
                                &out,
                                &lp.iv_name,
                                &SymExpr::Var(format!("__kv_iv{}_{}", inst_idx, lp.iv_name)),
                            );
                        }
                    }
                    out
                };
                let sub_inst_bool = |e: &BoolExpr, inst_idx: usize| -> BoolExpr {
                    let mut out = subst_bool(
                        e,
                        "sub_block_idx",
                        &SymExpr::Var(format!("__kv_sb{}", inst_idx)),
                    );
                    out = subst_bool(&out, "tid", &SymExpr::Var(format!("__kv_tid{}", inst_idx)));
                    out = subst_bool(
                        &out,
                        "__dma_row",
                        &SymExpr::Var(format!("__dma_row_{}", inst_idx)),
                    );
                    if has_nd_grid {
                        out = subst_bool(&out, "block_idx", &SymExpr::Const(0));
                        out = subst_bool(
                            &out,
                            "ctaid_x",
                            &SymExpr::Var(format!("__kv_ctaid_x_{}", inst_idx)),
                        );
                        out = subst_bool(
                            &out,
                            "ctaid_y",
                            &SymExpr::Var(format!("__kv_ctaid_y_{}", inst_idx)),
                        );
                        out = subst_bool(
                            &out,
                            "ctaid_z",
                            &SymExpr::Var(format!("__kv_ctaid_z_{}", inst_idx)),
                        );
                    } else {
                        out = subst_bool(
                            &out,
                            "block_idx",
                            &SymExpr::Var(format!("__kv_b{}", inst_idx)),
                        );
                    }
                    for &lid in &mop.active_loops {
                        if let Some(lp) = kernel.loops.get(lid) {
                            out = subst_bool(
                                &out,
                                &lp.iv_name,
                                &SymExpr::Var(format!("__kv_iv{}_{}", inst_idx, lp.iv_name)),
                            );
                        }
                    }
                    out
                };

                for &lid in &mop.active_loops {
                    if let Some(lp) = kernel.loops.get(lid) {
                        let iv1 = format!("__kv_iv1_{}", lp.iv_name);
                        let iv2 = format!("__kv_iv2_{}", lp.iv_name);
                        ctx.declare_var(&iv1);
                        ctx.declare_var(&iv2);
                        let tc1 = sub_inst_sym(&lp.trip_count, 1);
                        let tc2 = sub_inst_sym(&lp.trip_count, 2);
                        if let Some((_, hi)) = ctx.infer_bounds(&tc1) {
                            ctx.set_var_bounds_i128(&iv1, 0, (hi - 1).max(0));
                        }
                        if let Some((_, hi)) = ctx.infer_bounds(&tc2) {
                            ctx.set_var_bounds_i128(&iv2, 0, (hi - 1).max(0));
                        }
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Ge,
                            SymExpr::Var(iv1.clone()),
                            SymExpr::Const(0),
                        ));
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Ge,
                            SymExpr::Var(iv2.clone()),
                            SymExpr::Const(0),
                        ));
                        ctx.add_constraint(BoolExpr::cmp(CmpOp::Lt, SymExpr::Var(iv1), tc1));
                        ctx.add_constraint(BoolExpr::cmp(CmpOp::Lt, SymExpr::Var(iv2), tc2));
                    }
                }

                let lo1 = sub_inst_sym(&mop.physical_lo, 1);
                let hi1 = sub_inst_sym(&mop.physical_hi, 1);
                let lo2 = sub_inst_sym(&mop.physical_lo, 2);
                let hi2 = sub_inst_sym(&mop.physical_hi, 2);
                let g1 = sub_inst_bool(&mop.guard, 1);
                let g2 = sub_inst_bool(&mop.guard, 2);
                let ov = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lo1, hi2),
                    BoolExpr::cmp(CmpOp::Lt, lo2, hi1),
                );
                let full = BoolExpr::and(BoolExpr::and(g1, g2), ov);
                match ctx.check_single(z3, &full, &BoolExpr::Lit(true), &[])? {
                    SatOutcome::Unsat => Ok(false),
                    SatOutcome::Sat(_) | SatOutcome::Unknown(_) => Ok(true),
                }
            })();
            if overlap.map_or(true, |v| v) {
                return true;
            }
        }
    }
    false
}

fn f64_bits_to_smt2(bits: u64) -> String {
    let sign = (bits >> 63) & 1;
    let exp = (bits >> 52) & 0x7ff;
    let sig = bits & 0x000f_ffff_ffff_ffff;
    format!("(fp #b{} #b{:011b} #b{:052b})", sign, exp, sig)
}

fn nonneg_f64_bits_to_f32_rtn_bits(bits: u64) -> u32 {
    let mag = bits & 0x7fff_ffff_ffff_ffff;
    if mag == 0 {
        return 0;
    }
    let v = f64::from_bits(mag);
    if v > f64::from(f32::MAX) {
        return f32::MAX.to_bits();
    }
    let rne = (v as f32).to_bits();
    if f64::from(f32::from_bits(rne)) > v {
        rne - 1
    } else {
        rne
    }
}

pub(crate) fn build_tolerance_violation_assertion_f32(
    b_fp: &str,
    c_fp: &str,
    tol: kverify_core::contract::OutputToleranceSpec,
) -> String {
    let b_fin = format!("(and (not (fp.isNaN {b_fp})) (not (fp.isInfinite {b_fp})))");
    let c_fin = format!("(and (not (fp.isNaN {c_fp})) (not (fp.isInfinite {c_fp})))");
    let special_mismatch = format!(
        "(or (not (= (fp.isNaN {b_fp}) (fp.isNaN {c_fp}))) (and (or (fp.isInfinite {b_fp}) (fp.isInfinite {c_fp})) (not (= {b_fp} {c_fp}))))"
    );
    let hi32 = format!("(ite (fp.geq {c_fp} {b_fp}) {c_fp} {b_fp})");
    let lo32 = format!("(ite (fp.geq {c_fp} {b_fp}) {b_fp} {c_fp})");
    let diff_hi = format!("(fp.sub RTP {hi32} {lo32})");
    let atol_nz = (tol.atol_bits & 0x7fff_ffff_ffff_ffff) != 0;
    let rtol_nz = (tol.rtol_bits & 0x7fff_ffff_ffff_ffff) != 0;
    let atol_smt = f32_bits_to_smt2(nonneg_f64_bits_to_f32_rtn_bits(tol.atol_bits));
    let rtol_smt = f32_bits_to_smt2(nonneg_f64_bits_to_f32_rtn_bits(tol.rtol_bits));
    let rhs_for = |ref_fp: &str| -> String {
        if !rtol_nz {
            atol_smt.clone()
        } else if !atol_nz {
            format!("(fp.mul RTN {rtol_smt} (fp.abs {ref_fp}))")
        } else {
            format!("(fp.add RTN {atol_smt} (fp.mul RTN {rtol_smt} (fp.abs {ref_fp})))")
        }
    };
    let fwd_exceed = format!("(fp.gt {diff_hi} {})", rhs_for(b_fp));
    let fin_exceed = if tol.symmetric {
        let rev_exceed = format!("(fp.gt {diff_hi} {})", rhs_for(c_fp));
        format!("(or {fwd_exceed} {rev_exceed})")
    } else {
        fwd_exceed
    };
    format!("(assert (or {special_mismatch} (and {b_fin} {c_fin} {fin_exceed})))\n")
}

pub(crate) fn build_tolerance_violation_assertion_f64(
    b_fp: &str,
    c_fp: &str,
    tol: kverify_core::contract::OutputToleranceSpec,
    over_approx_violation: bool,
) -> String {
    let b_fin = format!("(and (not (fp.isNaN {b_fp})) (not (fp.isInfinite {b_fp})))");
    let c_fin = format!("(and (not (fp.isNaN {c_fp})) (not (fp.isInfinite {c_fp})))");
    let special_mismatch = format!(
        "(or (not (= (fp.isNaN {b_fp}) (fp.isNaN {c_fp}))) (and (or (fp.isInfinite {b_fp}) (fp.isInfinite {c_fp})) (not (= {b_fp} {c_fp}))))"
    );
    let b64 = format!("((_ to_fp 11 53) RNE {b_fp})");
    let c64 = format!("((_ to_fp 11 53) RNE {c_fp})");
    let hi64 = format!("(ite (fp.geq {c64} {b64}) {c64} {b64})");
    let lo64 = format!("(ite (fp.geq {c64} {b64}) {b64} {c64})");
    let (lhs_rm, rhs_rm) = if over_approx_violation {
        ("RTP", "RTN")
    } else {
        ("RTN", "RTP")
    };
    let diff64 = format!("(fp.sub {lhs_rm} {hi64} {lo64})");
    let atol_nz = (tol.atol_bits & 0x7fff_ffff_ffff_ffff) != 0;
    let rtol_nz = (tol.rtol_bits & 0x7fff_ffff_ffff_ffff) != 0;
    let atol_smt = f64_bits_to_smt2(tol.atol_bits & 0x7fff_ffff_ffff_ffff);
    let rtol_smt = f64_bits_to_smt2(tol.rtol_bits & 0x7fff_ffff_ffff_ffff);
    let rhs_for = |ref64: &str| -> String {
        if !rtol_nz {
            atol_smt.clone()
        } else if !atol_nz {
            format!("(fp.mul {rhs_rm} {rtol_smt} (fp.abs {ref64}))")
        } else {
            format!("(fp.add {rhs_rm} {atol_smt} (fp.mul {rhs_rm} {rtol_smt} (fp.abs {ref64})))")
        }
    };
    let fwd_exceed = format!("(fp.gt {diff64} {})", rhs_for(&b64));
    let fin_exceed = if tol.symmetric {
        let rev_exceed = format!("(fp.gt {diff64} {})", rhs_for(&c64));
        format!("(or {fwd_exceed} {rev_exceed})")
    } else {
        fwd_exceed
    };
    format!("(assert (or {special_mismatch} (and {b_fin} {c_fin} {fin_exceed})))\n")
}
