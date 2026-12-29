use std::collections::{BTreeMap, BTreeSet};

use egg::{define_language, rewrite, Id, RecExpr, Rewrite, Runner, Symbol};
use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{FloatValueDomain, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::MemKind;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};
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

fn parse_const_f32_bits(lit: &str) -> Option<u32> {
    let t = lit.trim();
    if t.starts_with("fp_param:") {
        return None;
    }
    if let Some(hex) = t.strip_prefix("0f").or_else(|| t.strip_prefix("0F")) {
        return u32::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = t.strip_prefix("0d").or_else(|| t.strip_prefix("0D")) {
        let u = u64::from_str_radix(hex, 16).ok()?;
        return Some((f64::from_bits(u) as f32).to_bits());
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if hex.len() <= 8 {
            return u32::from_str_radix(hex, 16).ok();
        }
        let u = u64::from_str_radix(hex, 16).ok()?;
        return Some((f64::from_bits(u) as f32).to_bits());
    }
    if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        return Some(f32::NEG_INFINITY.to_bits());
    }
    if t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("infinity")
    {
        return Some(f32::INFINITY.to_bits());
    }
    if let Ok(iv) = t.parse::<i64>() {
        return Some((iv as i32) as u32);
    }
    if let Ok(fv) = t.parse::<f64>() {
        return Some((fv as f32).to_bits());
    }
    None
}

fn flatten_vec_pack<'a>(ve: &'a ValueExpr, out: &mut Vec<&'a ValueExpr>) {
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
        ValueExpr::Const(_) | ValueExpr::Var(_) | ValueExpr::FromInt(_) => Some(v.clone()),
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let scoped_key = format!("{}@{:?}", tensor, byte_offset);
            if let Some(orig) = buffer_origin.get(&scoped_key) {
                return resolve_sram_origin(orig, buffer_origin, depth + 1);
            }
            if let Some(orig) = buffer_origin.get(tensor) {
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
            then_val,
            else_val,
        } => {
            let tv = resolve_sram_origin(then_val, buffer_origin, depth + 1)?;
            let ev = resolve_sram_origin(else_val, buffer_origin, depth + 1)?;
            Some(ValueExpr::Select {
                cond: cond.clone(),
                then_val: Box::new(tv),
                else_val: Box::new(ev),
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
        ValueExpr::Const(_) | ValueExpr::Var(_) | ValueExpr::FromInt(_) => {}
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
        ValueExpr::Const(lit) => {
            let atom_str = match parse_const_f32_bits(lit) {
                Some(bits) => format!("F32:{:08x}", bits),
                None => format!("C:{}", lit),
            };
            Some(rec.add(ValEquivLang::Atom(Symbol::from(atom_str.as_str()))))
        }
        ValueExpr::Var(reg) => {
            let sym = Symbol::from(format!("V:{}", reg).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let cid = *leaf_classes.get(&(tensor.clone(), byte_offset.clone()))?;
            let sym = Symbol::from(format!("IN:{}#{}", tensor, cid).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::FromInt(se) => {
            let sym = Symbol::from(format!("I2F:{:?}", se).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Unary { op, arg } => {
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
            cond,
            then_val,
            else_val,
        } => {
            let c_id = rec.add(ValEquivLang::Atom(Symbol::from(cond.as_str())));
            let t_id = lower_resolved_to_egraph(then_val, leaf_classes, rec, depth + 1)?;
            let e_id = lower_resolved_to_egraph(else_val, leaf_classes, rec, depth + 1)?;
            Some(rec.add(ValEquivLang::Select([c_id, t_id, e_id])))
        }
    }
}

fn emit_domain_constraints_smt2(
    sym: &str,
    dom: FloatValueDomain,
    max_abs_bits: Option<u32>,
    out: &mut String,
) {
    match dom {
        FloatValueDomain::Finite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s}))))\n",
                s = sym
            ));
        }
        FloatValueDomain::NonNegativeFinite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s})) (fp.geq {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::PositiveFinite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s})) (fp.gt {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::LogProb => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (and (fp.isInfinite {s}) (fp.isPositive {s}))) (fp.leq {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::MaskedLogit => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (and (fp.isInfinite {s}) (fp.isPositive {s})))))\n",
                s = sym
            ));
        }
    }
    if let Some(mbits) = max_abs_bits {
        let bound_lit = f32_bits_to_smt2(mbits);
        out.push_str(&format!(
            "(assert (or (fp.isInfinite {s}) (fp.leq (fp.abs {s}) {b})))\n",
            s = sym,
            b = bound_lit
        ));
    }
}

struct QfFpEquivBuilder<'a> {
    contract: &'a KernelContract,
    leaf_indices: BTreeMap<(String, SymExpr), usize>,
    leaves: Vec<(String, SymExpr)>,
    scalar_params: BTreeSet<String>,
    free_vars: BTreeSet<String>,
    let_counter: usize,
    defs: String,
}

impl<'a> QfFpEquivBuilder<'a> {
    fn new(contract: &'a KernelContract) -> Self {
        Self {
            contract,
            leaf_indices: BTreeMap::new(),
            leaves: Vec::new(),
            scalar_params: BTreeSet::new(),
            free_vars: BTreeSet::new(),
            let_counter: 0,
            defs: String::new(),
        }
    }

    fn bind_let(&mut self, rhs: &str) -> String {
        let idx = self.let_counter;
        self.let_counter += 1;
        let name = format!("__eq_t_{}", idx);
        self.defs.push_str(&format!(
            "(define-fun {} () (_ FloatingPoint 8 24) {})\n",
            name, rhs
        ));
        name
    }

    fn lower_expr(&mut self, expr: &ValueExpr, depth: usize) -> Option<String> {
        if depth > 32 {
            return None;
        }
        match expr {
            ValueExpr::Const(lit) => {
                if let Some(pk) = lit.trim().strip_prefix("fp_param:") {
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
            ValueExpr::Var(reg) => {
                let clean: String = reg
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let sym = format!("__eq_reg_{}", clean);
                self.free_vars.insert(sym.clone());
                Some(sym)
            }
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                if !self.contract.tensors.contains_key(tensor) {
                    return None;
                }
                let key = (tensor.clone(), byte_offset.clone());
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
            ValueExpr::FromInt(_) => None,
            ValueExpr::Unary { op, arg } => {
                let a = self.lower_expr(arg, depth + 1)?;
                let rhs = match op.as_str() {
                    "copy" => return Some(a),
                    "neg" => format!("(fp.neg {})", a),
                    "abs" => format!("(fp.abs {})", a),
                    "sqrt" | "vsqrt" => format!("(fp.sqrt RNE {})", a),
                    "rcp" => format!("(fp.div RNE {} {})", f32_bits_to_smt2(1.0f32.to_bits()), a),
                    "rsqrt" | "vrsqrt" => format!(
                        "(fp.div RNE {} (fp.sqrt RNE {}))",
                        f32_bits_to_smt2(1.0f32.to_bits()),
                        a
                    ),
                    _ => return None,
                };
                Some(self.bind_let(&rhs))
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let l = self.lower_expr(lhs, depth + 1)?;
                let r = self.lower_expr(rhs, depth + 1)?;
                let low = op.to_ascii_lowercase();
                let term = match low.as_str() {
                    "add" | "vadd" | "fadd" => format!("(fp.add RNE {} {})", l, r),
                    "sub" | "vsub" | "fsub" => format!("(fp.sub RNE {} {})", l, r),
                    "mul" | "vmul" | "fmul" => format!("(fp.mul RNE {} {})", l, r),
                    "div" | "vdiv" | "fdiv" => format!("(fp.div RNE {} {})", l, r),
                    "max" | "vmax" => format!("(fp.max {} {})", l, r),
                    "min" | "vmin" => format!("(fp.min {} {})", l, r),
                    _ => return None,
                };
                Some(self.bind_let(&term))
            }
            ValueExpr::Select { .. } => None,
        }
    }
}

fn extract_gm_writes<'a>(
    kernel: &'a AnalyzedKernel,
) -> (Vec<&'a LoweredMemOp>, BTreeMap<String, ValueExpr>) {
    let mut origin: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut buffer_write_counts: BTreeMap<String, usize> = BTreeMap::new();
    for mop in &kernel.mem_ops {
        if mop.kind == MemKind::Write && mop.space != "gm" && mop.value_expr.is_some() {
            *buffer_write_counts.entry(mop.buffer.clone()).or_insert(0) += 1;
        }
    }
    let mut gm_writes = Vec::new();
    for mop in &kernel.mem_ops {
        if mop.kind == MemKind::Write && mop.space != "gm" {
            if let Some(ref ve) = mop.value_expr {
                let scoped_key = format!("{}@{:?}", mop.buffer, mop.logical_lo);
                origin.insert(scoped_key, ve.clone());
                if !mop.buffer.ends_with("_raw")
                    && buffer_write_counts.get(&mop.buffer).copied() == Some(1)
                {
                    origin.insert(mop.buffer.clone(), ve.clone());
                }
            }
        } else if mop.kind == MemKind::Write && mop.space == "gm" {
            gm_writes.push(mop);
        }
    }
    (gm_writes, origin)
}

fn find_scalar_domain(contract: &KernelContract, pk: &str) -> (FloatValueDomain, Option<u32>) {
    let base_pk = match pk.strip_suffix("+0") {
        Some(stripped) => stripped,
        None => pk,
    };
    for cand in [pk, base_pk] {
        if let Some(sb) = contract.scalar_bindings.get(cand) {
            let dom = match sb.value_domain {
                Some(vd) => vd,
                None => FloatValueDomain::Finite,
            };
            return (dom, sb.max_abs_f32_bits);
        }
        if let Some((_, suffix)) = cand.rsplit_once("_param_") {
            let short_k = format!("param_{}", suffix);
            if let Some(sb) = contract.scalar_bindings.get(&short_k) {
                let dom = match sb.value_domain {
                    Some(vd) => vd,
                    None => FloatValueDomain::Finite,
                };
                return (dom, sb.max_abs_f32_bits);
            }
        }
    }
    (FloatValueDomain::Finite, None)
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

    let rules = val_equiv_rules();
    let max_tid = (contract.threads_per_block - 1).max(0);

    for (idx, (b_op, c_op)) in base_writes.into_iter().zip(cand_writes).enumerate() {
        if b_op.buffer != c_op.buffer {
            findings.push(Finding {
                category: "equivalence".to_string(),
                rule_id: "GM_TARGET_BUFFER_MISMATCH".to_string(),
                message: format!(
                    "Write #{} targets '{}' vs '{}'",
                    idx, b_op.buffer, c_op.buffer
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        let mut index_diverged = false;
        let res_iso: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
            ctx.declare_bounded_var("tid", 0, max_tid);
            let trip_b_e = match base_k.loops.first() {
                Some(lp) => lp.trip_count.clone(),
                None => SymExpr::Const(1),
            };
            let trip_c_e = match cand_k.loops.first() {
                Some(lp) => lp.trip_count.clone(),
                None => SymExpr::Const(1),
            };
            let guard_mismatch =
                BoolExpr::Xor(Box::new(b_op.guard.clone()), Box::new(c_op.guard.clone()));
            let addr_mismatch = BoolExpr::and(
                b_op.guard.clone(),
                BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Ne, b_op.logical_lo.clone(), c_op.logical_lo.clone()),
                    BoolExpr::cmp(CmpOp::Ne, b_op.logical_hi.clone(), c_op.logical_hi.clone()),
                ),
            );
            let diff = BoolExpr::or(
                BoolExpr::cmp(CmpOp::Ne, trip_b_e, trip_c_e),
                BoolExpr::or(guard_mismatch, addr_mismatch),
            );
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
                SatOutcome::Sat(witness) => {
                    index_diverged = true;
                    findings.push(Finding {
                        category: "equivalence".to_string(),
                        rule_id: "LOGICAL_SLICE_INDEX_MISMATCH".to_string(),
                        message: format!(
                            "Baseline and candidate logical output slices or guards diverge on '{}'",
                            b_op.buffer
                        ),
                        witness,
                    });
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

        let (Some(raw_b_ve), Some(raw_c_ve)) = (b_op.value_expr.as_ref(), c_op.value_expr.as_ref())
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

        for (lane_idx, (b_lane, c_lane)) in b_lanes.into_iter().zip(c_lanes).enumerate() {
            let mut leaves: Vec<(String, SymExpr)> = Vec::new();
            collect_input_leaves(b_lane, &mut leaves);
            collect_input_leaves(c_lane, &mut leaves);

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
                        match ctx.check_single(z3, &b_op.guard, &neq, &[])? {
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
            if let (Some(br), Some(cr)) = (b_root, c_root) {
                let runner = Runner::default()
                    .with_iter_limit(8)
                    .with_node_limit(2048)
                    .with_expr(&b_rec)
                    .with_expr(&c_rec)
                    .run(&rules);
                if runner.egraph.find(runner.roots[0]) == runner.egraph.find(runner.roots[1]) {
                    let _ = (br, cr);
                    continue;
                }
            }

            let mut fp_builder = QfFpEquivBuilder::new(contract);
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
                script.push_str(&format!(
                    "(declare-const {} (_ FloatingPoint 8 24))\n",
                    fp_sym
                ));
                let (dom, max_bits) = match contract.tensors.get(t_name) {
                    Some(tb) => (
                        match tb.value_domain {
                            Some(vd) => vd,
                            None => FloatValueDomain::Finite,
                        },
                        tb.max_abs_f32_bits,
                    ),
                    None => (FloatValueDomain::Finite, None),
                };
                emit_domain_constraints_smt2(&fp_sym, dom, max_bits, &mut script);
            }
            for pk in &fp_builder.scalar_params {
                let clean: String = pk
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let sym = format!("__eq_param_{}", clean);
                script.push_str(&format!("(declare-const {} (_ FloatingPoint 8 24))\n", sym));
                let (dom, max_bits) = find_scalar_domain(contract, pk);
                emit_domain_constraints_smt2(&sym, dom, max_bits, &mut script);
            }
            for fv in &fp_builder.free_vars {
                script.push_str(&format!("(declare-const {} (_ FloatingPoint 8 24))\n", fv));
                emit_domain_constraints_smt2(fv, FloatValueDomain::Finite, None, &mut script);
            }
            script.push_str(&fp_builder.defs);
            script.push_str(&format!("(assert (not (= {} {})))\n", b_fp, c_fp));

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
                match ctx.check_qf_fp_with_offsets(
                    z3,
                    &b_op.guard,
                    &tensor_leaves,
                    &script,
                    &["block_idx", "tid", "step"],
                    2500,
                )? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive QF_FP equivalence check on write #{} lane #{}: {}",
                            idx, lane_idx, r
                        ));
                    }
                    SatOutcome::Sat(witness) => {
                        findings.push(Finding {
                            category: "equivalence".to_string(),
                            rule_id: "OBSERVATIONAL_VALUE_DIVERGENCE".to_string(),
                            message: format!(
                                "Observational IEEE-754 output divergence proved on '{}' lane #{}: {} != {}",
                                b_op.buffer, lane_idx, b_rec, c_rec
                            ),
                            witness,
                        });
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
