use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{
    ApproxSemantics, FloatScalarValue, FloatValueDomain, KernelContract, OutputToleranceSpec,
};
use kverify_core::report::Finding;
use kverify_ir::cfg::{
    BlockId, CfgInst, CfgProgram, LifecycleKind, MemKind, PtrInfo, SyncKind, Terminator,
};
use kverify_ir::expr::{
    eval_const_bool, eval_const_sym, parse_contract_expr, subst_sym, BoolExpr, CmpOp, SymExpr,
    ValueExpr,
};
use kverify_middle::model::AnalyzedKernel;
use num_bigint::BigUint;
use num_integer::Integer;

use crate::smt::{verify_raw_smt2_unsat, SatOutcome, SmtContext, Z3Process};
use crate::verify_equiv::{
    build_tolerance_violation_assertion_f32, build_tolerance_violation_assertion_f64,
    flatten_vec_pack, parse_const_f32_bits,
};
use crate::verify_num::{emit_num_domain_smt2, resolve_scalar_binding, rounding};

type DagId = usize;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum DagNode {
    ConstBits {
        width: u32,
        bits: u64,
    },
    ScalarParam(String),
    TensorLoad {
        tensor: String,
        byte_offset: SymExpr,
    },
    FromInt {
        expr: SymExpr,
        bits: u32,
        signed: bool,
    },
    Unary {
        op: String,
        arg: DagId,
    },
    Binary {
        op: String,
        lhs: DagId,
        rhs: DagId,
        commutative: bool,
    },
    Fma {
        a: DagId,
        b: DagId,
        c: DagId,
    },
    Select {
        cond: BoolExpr,
        then_val: DagId,
        else_val: DagId,
    },
}

struct ValDag {
    nodes: Vec<DagNode>,
    node_has_approx: Vec<bool>,
    intern: BTreeMap<DagNode, DagId>,
}

impl ValDag {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            node_has_approx: Vec::new(),
            intern: BTreeMap::new(),
        }
    }

    fn push(&mut self, node: DagNode) -> DagId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let approx = match &node {
            DagNode::Unary { op, arg } => op.contains("approx") || self.node_has_approx[*arg],
            DagNode::Binary { op, lhs, rhs, .. } => {
                op.contains("approx")
                    || op.starts_with("div_full")
                    || self.node_has_approx[*lhs]
                    || self.node_has_approx[*rhs]
            }
            DagNode::Fma { a, b, c } => {
                self.node_has_approx[*a] || self.node_has_approx[*b] || self.node_has_approx[*c]
            }
            DagNode::Select {
                then_val, else_val, ..
            } => self.node_has_approx[*then_val] || self.node_has_approx[*else_val],
            DagNode::ConstBits { .. }
            | DagNode::ScalarParam(_)
            | DagNode::TensorLoad { .. }
            | DagNode::FromInt { .. } => false,
        };
        let id = self.nodes.len();
        self.nodes.push(node.clone());
        self.node_has_approx.push(approx);
        self.intern.insert(node, id);
        id
    }

    fn is_zero_f32(&self, id: DagId) -> bool {
        matches!(self.nodes[id], DagNode::ConstBits { width: 32, bits: 0 })
    }

    fn const_f32(&self, id: DagId) -> Option<f32> {
        match self.nodes[id] {
            DagNode::ConstBits { width: 32, bits } => u32::try_from(bits).ok().map(f32::from_bits),
            _ => None,
        }
    }

    fn has_approx(&self, root: DagId) -> bool {
        self.node_has_approx[root]
    }

    fn to_value_expr(&self, id: DagId, depth_cap: usize) -> Option<ValueExpr> {
        if depth_cap == 0 {
            return None;
        }
        match &self.nodes[id] {
            DagNode::ConstBits { width: 32, bits } => {
                let u = u32::try_from(*bits).ok()?;
                Some(ValueExpr::F32(format!("0f{:08x}", u)))
            }
            DagNode::ConstBits { width, bits } => Some(ValueExpr::Bits {
                ty: format!("B{}", width),
                width: *width,
                value: *bits,
            }),
            DagNode::ScalarParam(pk) => Some(ValueExpr::F32(format!("fp_param:{}", pk))),
            DagNode::TensorLoad {
                tensor,
                byte_offset,
            } => Some(ValueExpr::Input {
                tensor: tensor.clone(),
                byte_offset: byte_offset.clone(),
            }),
            DagNode::FromInt { expr, bits, signed } => {
                Some(ValueExpr::FromInt(expr.clone(), *bits, *signed))
            }
            DagNode::Unary { op, arg } => Some(ValueExpr::Unary {
                op: op.clone(),
                arg: Box::new(self.to_value_expr(*arg, depth_cap - 1)?),
            }),
            DagNode::Binary {
                op,
                lhs,
                rhs,
                commutative,
            } => Some(ValueExpr::Binary {
                op: op.clone(),
                lhs: Box::new(self.to_value_expr(*lhs, depth_cap - 1)?),
                rhs: Box::new(self.to_value_expr(*rhs, depth_cap - 1)?),
                commutative: *commutative,
            }),
            DagNode::Fma { a, b, c } => Some(ValueExpr::Binary {
                op: "fma".to_string(),
                lhs: Box::new(ValueExpr::Binary {
                    op: "fma_pair".to_string(),
                    lhs: Box::new(self.to_value_expr(*a, depth_cap - 1)?),
                    rhs: Box::new(self.to_value_expr(*b, depth_cap - 1)?),
                    commutative: true,
                }),
                rhs: Box::new(self.to_value_expr(*c, depth_cap - 1)?),
                commutative: false,
            }),
            DagNode::Select {
                cond,
                then_val,
                else_val,
            } => Some(ValueExpr::Select {
                cond: format!("{:?}", cond),
                cond_bool: Some(Box::new(cond.clone())),
                then_val: Box::new(self.to_value_expr(*then_val, depth_cap - 1)?),
                else_val: Box::new(self.to_value_expr(*else_val, depth_cap - 1)?),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DyadicRat {
    num: BigUint,
    den: BigUint,
}

impl DyadicRat {
    fn from_u64_ratio(n: u64, d: u64) -> Self {
        Self::new(BigUint::from(n), BigUint::from(d))
    }

    fn new(num: BigUint, den: BigUint) -> Self {
        let g = num.gcd(&den);
        Self {
            num: &num / &g,
            den: &den / &g,
        }
    }

    fn pow2_den(num: u64, shift: u32) -> Self {
        Self::new(BigUint::from(num), BigUint::from(1u32) << shift)
    }

    fn from_nonneg_f64_bits(bits: u64) -> Option<Self> {
        let mag = bits & 0x7fff_ffff_ffff_ffff;
        let exp = ((mag >> 52) & 0x7ff) as i32;
        let sig = mag & ((1u64 << 52) - 1);
        if exp == 0x7ff {
            return None;
        }
        if exp == 0 && sig == 0 {
            return Some(Self::from_u64_ratio(0, 1));
        }
        let (m, e) = if exp == 0 {
            (sig, -1074i32)
        } else {
            ((1u64 << 52) | sig, exp - 1023 - 52)
        };
        if e >= 0 {
            Some(Self::new(
                BigUint::from(m) << (e as u32),
                BigUint::from(1u32),
            ))
        } else {
            Some(Self::new(
                BigUint::from(m),
                BigUint::from(1u32) << ((-e) as u32),
            ))
        }
    }

    fn from_nonneg_f32_bits(bits: u32) -> Option<Self> {
        let f = f32::from_bits(bits & 0x7fff_ffff);
        if !f.is_finite() {
            return None;
        }
        Self::from_nonneg_f64_bits(f64::from(f).to_bits())
    }

    fn to_smt2(&self) -> String {
        if self.den == BigUint::from(1u32) {
            format!("{}", self.num)
        } else {
            format!("(/ {} {})", self.num, self.den)
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self::new(
            &self.num * &other.den + &other.num * &self.den,
            &self.den * &other.den,
        )
    }

    fn sub_checked(&self, other: &Self) -> Option<Self> {
        let lhs = &self.num * &other.den;
        let rhs = &other.num * &self.den;
        if lhs < rhs {
            return None;
        }
        Some(Self::new(lhs - rhs, &self.den * &other.den))
    }

    fn mul(&self, other: &Self) -> Self {
        Self::new(&self.num * &other.num, &self.den * &other.den)
    }

    fn pow(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::from_u64_ratio(1, 1);
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = acc.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }

    fn ge(&self, other: &Self) -> bool {
        &self.num * &other.den >= &other.num * &self.den
    }

    fn lt_one(&self) -> bool {
        self.num < self.den
    }

    fn ceil_scaled_ppb(&self, scale: u64) -> u64 {
        let s = BigUint::from(scale);
        let prod = &self.num * &s;
        let (q, r) = prod.div_rem(&self.den);
        let q_ceil = if r == BigUint::from(0u32) {
            q
        } else {
            q + BigUint::from(1u32)
        };
        u64::try_from(q_ceil).ok().map_or(scale, |v| v)
    }
}

struct DomainOracle<'a> {
    ctx: SmtContext<'a>,
    guard_cache: BTreeMap<BoolExpr, Option<bool>>,
    canon_cache: BTreeMap<SymExpr, SymExpr>,
    pending_eqs: BTreeSet<(SymExpr, SymExpr)>,
    fixed_syms: BTreeMap<String, i64>,
    contract: &'a KernelContract,
}

impl<'a> DomainOracle<'a> {
    fn new(
        contract: &'a KernelContract,
        arch: &HardwareSpec,
        kernel: &AnalyzedKernel,
    ) -> Result<Self, String> {
        let mut ctx = SmtContext::new(contract)?;
        ctx.bind_exec_domain(arch, kernel, &[])?;
        let mut fixed_syms = BTreeMap::new();
        for (dn, spec) in &contract.dims {
            if spec.min_val == spec.max_val {
                fixed_syms.insert(dn.clone(), spec.min_val);
            }
        }
        for (sn, sb) in &contract.scalar_bindings {
            if let Ok(mut pe) = parse_contract_expr(&sb.expr) {
                for (dn, dv) in &fixed_syms {
                    pe = subst_sym(&pe, dn, &SymExpr::Const(*dv));
                }
                if let Some(cv) = eval_const_sym(&pe) {
                    fixed_syms.insert(sn.clone(), cv);
                    if let Some((_, idx_s)) = sn.rsplit_once("_param_") {
                        if !idx_s.is_empty() && idx_s.chars().all(|c| c.is_ascii_digit()) {
                            fixed_syms.entry(format!("param_{}", idx_s)).or_insert(cv);
                        }
                    }
                }
            }
        }
        Ok(Self {
            ctx,
            guard_cache: BTreeMap::new(),
            canon_cache: BTreeMap::new(),
            pending_eqs: BTreeSet::new(),
            fixed_syms,
            contract,
        })
    }

    fn fixed_syms_for_cfg(&self, cfg: &CfgProgram) -> BTreeMap<String, i64> {
        let mut out = self.fixed_syms.clone();
        for ab in &cfg.abi_bindings {
            if ab.binding_kind == "scalar" {
                if let Some(&cv) = self.fixed_syms.get(&ab.contract_target) {
                    out.entry(ab.param_symbol.clone()).or_insert(cv);
                }
            }
        }
        out
    }

    fn eval_bool_decided(&mut self, b: &BoolExpr, z3: &mut Z3Process) -> Result<bool, String> {
        if let Some(v) = eval_const_bool(b) {
            return Ok(v);
        }
        if let Some(cached) = self.guard_cache.get(b) {
            return cached
                .ok_or_else(|| format!("Data- or shape-divergent branch condition '{:?}'", b));
        }
        if !self.ctx.can_compile_bool(b) {
            self.guard_cache.insert(b.clone(), None);
            return Err(format!("Non-closed branch condition '{:?}'", b));
        }
        let not_b = BoolExpr::not(b.clone());
        let always_true = matches!(
            z3.probe(|pz3| self
                .ctx
                .check_single(pz3, &not_b, &BoolExpr::Lit(true), &[]))?,
            SatOutcome::Unsat
        );
        if always_true {
            self.guard_cache.insert(b.clone(), Some(true));
            return Ok(true);
        }
        let always_false = matches!(
            z3.probe(|pz3| self.ctx.check_single(pz3, b, &BoolExpr::Lit(true), &[]))?,
            SatOutcome::Unsat
        );
        if always_false {
            self.guard_cache.insert(b.clone(), Some(false));
            return Ok(false);
        }
        self.guard_cache.insert(b.clone(), None);
        Err(format!("Branch condition '{:?}' varies across domain", b))
    }

    fn unwrap_verified_sym(&mut self, e: &SymExpr) -> SymExpr {
        match e {
            SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_) => e.clone(),
            SymExpr::TruncBits { expr, bits } => {
                let inner = normalize_affine_sym(&self.unwrap_verified_sym(expr));
                if *bits == 64 {
                    if let Some((lo, hi)) = self.ctx.infer_bounds(&inner) {
                        if lo >= -(1i128 << 62) && hi < (1i128 << 62) {
                            return inner;
                        }
                    }
                } else if *bits < 64 {
                    if let Some((lo, hi)) = self.ctx.infer_bounds(&inner) {
                        let half = 1i128 << (*bits - 1);
                        if lo >= -half && hi < half {
                            let wrapped = SymExpr::trunc_bits(inner.clone(), *bits);
                            if wrapped != inner {
                                self.pending_eqs.insert((wrapped, inner.clone()));
                            }
                            return inner;
                        }
                    }
                }
                let wrapped = SymExpr::trunc_bits(inner.clone(), *bits);
                if wrapped != inner {
                    self.pending_eqs.insert((wrapped, inner.clone()));
                }
                inner
            }
            SymExpr::ZeroExt { expr, bits } => {
                let inner = normalize_affine_sym(&self.unwrap_verified_sym(expr));
                if *bits == 64 {
                    if let Some((lo, hi)) = self.ctx.infer_bounds(&inner) {
                        if lo >= 0 && hi < (1i128 << 62) {
                            return inner;
                        }
                    }
                }
                let wrapped = SymExpr::zero_ext(inner.clone(), *bits);
                if wrapped != inner {
                    self.pending_eqs.insert((wrapped, inner.clone()));
                }
                inner
            }
            SymExpr::SignExt { expr, bits } => {
                let inner = normalize_affine_sym(&self.unwrap_verified_sym(expr));
                if *bits == 64 {
                    if let Some((lo, hi)) = self.ctx.infer_bounds(&inner) {
                        if lo >= -(1i128 << 62) && hi < (1i128 << 62) {
                            return inner;
                        }
                    }
                }
                let wrapped = SymExpr::sign_ext(inner.clone(), *bits);
                if wrapped != inner {
                    self.pending_eqs.insert((wrapped, inner.clone()));
                }
                inner
            }
            SymExpr::BitShl(l, r) => {
                let lu = self.unwrap_verified_sym(l);
                let ru = self.unwrap_verified_sym(r);
                if let Some(k) = eval_const_sym(&ru).filter(|k| (0..62).contains(k)) {
                    SymExpr::mul(lu, SymExpr::Const(1i64 << k))
                } else {
                    SymExpr::BitShl(Box::new(lu), Box::new(ru))
                }
            }
            SymExpr::Add(l, r) => {
                SymExpr::add(self.unwrap_verified_sym(l), self.unwrap_verified_sym(r))
            }
            SymExpr::Sub(l, r) => {
                SymExpr::sub(self.unwrap_verified_sym(l), self.unwrap_verified_sym(r))
            }
            SymExpr::Mul(l, r) => {
                SymExpr::mul(self.unwrap_verified_sym(l), self.unwrap_verified_sym(r))
            }
            SymExpr::FloorDiv(n, d) => SymExpr::FloorDiv(Box::new(self.unwrap_verified_sym(n)), *d),
            SymExpr::CeilDiv(n, d) => SymExpr::CeilDiv(Box::new(self.unwrap_verified_sym(n)), *d),
            SymExpr::Mod(n, d) => SymExpr::Mod(Box::new(self.unwrap_verified_sym(n)), *d),
            other => other.clone(),
        }
    }

    fn canonicalize_offset(&mut self, raw: &SymExpr) -> Result<SymExpr, String> {
        if let Some(cached) = self.canon_cache.get(raw) {
            return Ok(cached.clone());
        }
        let stripped = self.unwrap_verified_sym(raw);
        let norm = normalize_affine_sym(&stripped);
        self.canon_cache.insert(raw.clone(), norm.clone());
        Ok(norm)
    }

    fn discharge_pending_eqs(&self, z3: &mut Z3Process) -> Result<(), String> {
        if self.pending_eqs.is_empty() {
            return Ok(());
        }
        let mut disj = BoolExpr::Lit(false);
        for (raw_e, can_e) in &self.pending_eqs {
            if !self.ctx.can_compile_sym(raw_e) || !self.ctx.can_compile_sym(can_e) {
                return Err(format!(
                    "Cannot compile address wrap equivalence obligation {:?} == {:?}",
                    raw_e, can_e
                ));
            }
            disj = BoolExpr::or(disj, BoolExpr::cmp(CmpOp::Ne, raw_e.clone(), can_e.clone()));
        }
        match self
            .ctx
            .check_single(z3, &BoolExpr::Lit(true), &disj, &[])?
        {
            SatOutcome::Unsat => Ok(()),
            SatOutcome::Sat(_) => Err(
                "32-bit/64-bit address wrap changes effective tensor coordinate on contract domain"
                    .to_string(),
            ),
            SatOutcome::Unknown(r) => Err(format!(
                "Inconclusive address wrap equivalence obligation: {}",
                r
            )),
        }
    }
}

fn collect_affine_terms(
    e: &SymExpr,
    scale: i128,
    terms: &mut BTreeMap<String, i128>,
    cst: &mut i128,
) -> bool {
    match e {
        SymExpr::Const(v) => {
            let Some(p) = scale.checked_mul(i128::from(*v)) else {
                return false;
            };
            let Some(nv) = cst.checked_add(p) else {
                return false;
            };
            *cst = nv;
            true
        }
        SymExpr::Var(name) => {
            let cur = terms.get(name).copied().map_or(0i128, |x| x);
            let Some(nv) = cur.checked_add(scale) else {
                return false;
            };
            if nv == 0 {
                terms.remove(name);
            } else {
                terms.insert(name.clone(), nv);
            }
            true
        }
        SymExpr::Add(l, r) => {
            collect_affine_terms(l, scale, terms, cst) && collect_affine_terms(r, scale, terms, cst)
        }
        SymExpr::Sub(l, r) => {
            let Some(neg) = scale.checked_neg() else {
                return false;
            };
            collect_affine_terms(l, scale, terms, cst) && collect_affine_terms(r, neg, terms, cst)
        }
        SymExpr::Mul(l, r) => {
            if let Some(cv) = eval_const_sym(l) {
                let Some(ns) = scale.checked_mul(i128::from(cv)) else {
                    return false;
                };
                collect_affine_terms(r, ns, terms, cst)
            } else if let Some(cv) = eval_const_sym(r) {
                let Some(ns) = scale.checked_mul(i128::from(cv)) else {
                    return false;
                };
                collect_affine_terms(l, ns, terms, cst)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn normalize_affine_sym(e: &SymExpr) -> SymExpr {
    let mut terms = BTreeMap::new();
    let mut cst = 0i128;
    if !collect_affine_terms(e, 1, &mut terms, &mut cst) {
        return e.clone();
    }
    let Ok(cst_i64) = i64::try_from(cst) else {
        return e.clone();
    };
    let mut acc: Option<SymExpr> = None;
    for (var, coeff) in terms {
        let Ok(c64) = i64::try_from(coeff) else {
            return e.clone();
        };
        let term = if c64 == 1 {
            SymExpr::Var(var)
        } else {
            SymExpr::mul(SymExpr::Const(c64), SymExpr::Var(var))
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => SymExpr::add(prev, term),
        });
    }
    match acc {
        None => SymExpr::Const(cst_i64),
        Some(base) if cst_i64 == 0 => base,
        Some(base) => SymExpr::add(base, SymExpr::Const(cst_i64)),
    }
}

#[derive(Debug, Clone)]
enum ThreadStop {
    WarpShuffle {
        bb: BlockId,
        inst: usize,
        mask: usize,
        dst: String,
        src_dag: DagId,
    },
    CtaBarrier {
        op_id: usize,
    },
    Returned,
}

#[derive(Debug, Clone)]
struct RecordedWrite {
    op_id: usize,
    dag_id: DagId,
}

struct ThreadSimState {
    tid: i64,
    pc_bb: BlockId,
    pc_inst: usize,
    prev_bb: Option<BlockId>,
    phis_done: bool,
    steps: usize,
    sym_regs: BTreeMap<String, SymExpr>,
    bool_regs: BTreeMap<String, BoolExpr>,
    ptr_regs: BTreeMap<String, PtrInfo>,
    val_regs: BTreeMap<String, DagId>,
}

impl ThreadSimState {
    fn new(tid: i64, entry: BlockId, fixed_syms: &BTreeMap<String, i64>) -> Self {
        let mut sym_regs = BTreeMap::new();
        sym_regs.insert("tid".to_string(), SymExpr::Const(tid));
        for (k, v) in fixed_syms {
            sym_regs.insert(k.clone(), SymExpr::Const(*v));
        }
        Self {
            tid,
            pc_bb: entry,
            pc_inst: 0,
            prev_bb: None,
            phis_done: false,
            steps: 0,
            sym_regs,
            bool_regs: BTreeMap::new(),
            ptr_regs: BTreeMap::new(),
            val_regs: BTreeMap::new(),
        }
    }

    fn eval_sym(&self, expr: &SymExpr) -> SymExpr {
        match expr {
            SymExpr::Const(v) => SymExpr::Const(*v),
            SymExpr::Var(n) => match self.sym_regs.get(n) {
                Some(v) => v.clone(),
                None => SymExpr::Var(n.clone()),
            },
            SymExpr::Add(l, r) => SymExpr::add(self.eval_sym(l), self.eval_sym(r)),
            SymExpr::Sub(l, r) => SymExpr::sub(self.eval_sym(l), self.eval_sym(r)),
            SymExpr::Mul(l, r) => SymExpr::mul(self.eval_sym(l), self.eval_sym(r)),
            SymExpr::FloorDiv(n, d) => {
                let inner = self.eval_sym(n);
                let e = SymExpr::FloorDiv(Box::new(inner), *d);
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::CeilDiv(n, d) => {
                let inner = self.eval_sym(n);
                let e = SymExpr::CeilDiv(Box::new(inner), *d);
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::Mod(n, d) => {
                let inner = self.eval_sym(n);
                let e = SymExpr::Mod(Box::new(inner), *d);
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::SignedDiv(l, r) | SymExpr::SignedRem(l, r) => SymExpr::trunc_divmod(
                self.eval_sym(l),
                self.eval_sym(r),
                matches!(expr, SymExpr::SignedRem(..)),
            ),
            SymExpr::SymDiv(l, r) => {
                let e = SymExpr::SymDiv(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::SymMod(l, r) => {
                let e = SymExpr::SymMod(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::AlignUp(inner, a) => SymExpr::align_up(self.eval_sym(inner), *a),
            SymExpr::BitAnd(l, r) => {
                let e = SymExpr::BitAnd(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::BitOr(l, r) => {
                let e = SymExpr::BitOr(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::BitXor(l, r) => {
                let e = SymExpr::BitXor(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::BitShl(l, r) => {
                let e = SymExpr::BitShl(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::BitShr(l, r) => {
                let e = SymExpr::BitShr(Box::new(self.eval_sym(l)), Box::new(self.eval_sym(r)));
                eval_const_sym(&e).map_or(e, SymExpr::Const)
            }
            SymExpr::TruncBits { expr: inner, bits } => {
                SymExpr::trunc_bits(self.eval_sym(inner), *bits)
            }
            SymExpr::SignExt { expr: inner, bits } => {
                SymExpr::sign_ext(self.eval_sym(inner), *bits)
            }
            SymExpr::ZeroExt { expr: inner, bits } => {
                SymExpr::zero_ext(self.eval_sym(inner), *bits)
            }
            SymExpr::UninterpretedLoad {
                tensor,
                index,
                bits,
                signed,
            } => SymExpr::UninterpretedLoad {
                tensor: tensor.clone(),
                index: Box::new(self.eval_sym(index)),
                bits: *bits,
                signed: *signed,
            },
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cb = self.eval_bool(cond);
                if let Some(b) = eval_const_bool(&cb) {
                    if b {
                        self.eval_sym(then_val)
                    } else {
                        self.eval_sym(else_val)
                    }
                } else {
                    SymExpr::Ite {
                        cond: Box::new(cb),
                        then_val: Box::new(self.eval_sym(then_val)),
                        else_val: Box::new(self.eval_sym(else_val)),
                    }
                }
            }
            SymExpr::UnknownVal(s) => SymExpr::UnknownVal(s.clone()),
        }
    }

    fn eval_bool(&self, bexpr: &BoolExpr) -> BoolExpr {
        match bexpr {
            BoolExpr::Lit(b) => BoolExpr::Lit(*b),
            BoolExpr::Var(n) => match self.bool_regs.get(n) {
                Some(v) => v.clone(),
                None => BoolExpr::Var(n.clone()),
            },
            BoolExpr::Cmp { op, lhs, rhs } => {
                let e = BoolExpr::cmp(*op, self.eval_sym(lhs), self.eval_sym(rhs));
                eval_const_bool(&e).map_or(e, BoolExpr::Lit)
            }
            BoolExpr::And(l, r) => {
                let e = BoolExpr::and(self.eval_bool(l), self.eval_bool(r));
                eval_const_bool(&e).map_or(e, BoolExpr::Lit)
            }
            BoolExpr::Or(l, r) => {
                let e = BoolExpr::or(self.eval_bool(l), self.eval_bool(r));
                eval_const_bool(&e).map_or(e, BoolExpr::Lit)
            }
            BoolExpr::Not(a) => {
                let e = BoolExpr::not(self.eval_bool(a));
                eval_const_bool(&e).map_or(e, BoolExpr::Lit)
            }
            BoolExpr::Xor(l, r) => {
                let el = self.eval_bool(l);
                let er = self.eval_bool(r);
                let e = BoolExpr::Xor(Box::new(el), Box::new(er));
                eval_const_bool(&e).map_or(e, BoolExpr::Lit)
            }
            BoolExpr::FpCmp { .. } | BoolExpr::UnknownPred(_) => bexpr.clone(),
        }
    }

    fn lower_val(
        &self,
        ve: &ValueExpr,
        dag: &mut ValDag,
        oracle: &mut DomainOracle<'_>,
        smem_state: &BTreeMap<(String, i64), DagId>,
        smem_epoch_history: &mut BTreeMap<(usize, String, i64), Vec<(i64, bool)>>,
        epoch: usize,
        z3: &mut Z3Process,
    ) -> Result<DagId, String> {
        match ve {
            ValueExpr::Var(r) => {
                if let Some(&id) = self.val_regs.get(r) {
                    return Ok(id);
                }
                if let Some(se) = self.sym_regs.get(r) {
                    if let Some(cv) = eval_const_sym(se) {
                        return Ok(dag.push(DagNode::ConstBits {
                            width: 32,
                            bits: (cv as i32 as u32) as u64,
                        }));
                    }
                }
                Err(format!("Unbound value register '{}'", r))
            }
            ValueExpr::Bits { width, value, .. } => Ok(dag.push(DagNode::ConstBits {
                width: *width,
                bits: *value,
            })),
            ValueExpr::F32(lit) => {
                if let Some(pk) = lit.trim().strip_prefix("fp_param:") {
                    let sb = resolve_scalar_binding(oracle.contract, pk)
                        .ok_or_else(|| format!("Unbound float parameter '{}'", pk))?;
                    match sb.resolve_f32_value(&oracle.contract.dims, pk)? {
                        FloatScalarValue::ConstantBits(bits) => Ok(dag.push(DagNode::ConstBits {
                            width: 32,
                            bits: u64::from(bits),
                        })),
                        FloatScalarValue::Symbol(_) => {
                            Ok(dag.push(DagNode::ScalarParam(pk.to_string())))
                        }
                    }
                } else {
                    let bits = parse_const_f32_bits(lit)
                        .ok_or_else(|| format!("Invalid float literal '{}'", lit))?;
                    Ok(dag.push(DagNode::ConstBits {
                        width: 32,
                        bits: u64::from(bits),
                    }))
                }
            }
            ValueExpr::FromInt(se, bits, signed) => {
                let ev = self.eval_sym(se);
                if *bits == 32 {
                    if let Some(cv) = eval_const_sym(&ev) {
                        let f = if *signed {
                            (cv as i32) as f32
                        } else {
                            (cv as u32) as f32
                        };
                        return Ok(dag.push(DagNode::ConstBits {
                            width: 32,
                            bits: u64::from(f.to_bits()),
                        }));
                    }
                }
                let canon = oracle.canonicalize_offset(&ev)?;
                Ok(dag.push(DagNode::FromInt {
                    expr: canon,
                    bits: *bits,
                    signed: *signed,
                }))
            }
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                let ev = self.eval_sym(byte_offset);
                if oracle.contract.tensors.contains_key(tensor) {
                    let canon = oracle.canonicalize_offset(&ev)?;
                    Ok(dag.push(DagNode::TensorLoad {
                        tensor: tensor.clone(),
                        byte_offset: canon,
                    }))
                } else {
                    let off = eval_const_sym(&ev).ok_or_else(|| {
                        format!(
                            "Non-constant shared memory read offset '{:?}' on '{}'",
                            ev, tensor
                        )
                    })?;
                    let hist = smem_epoch_history
                        .entry((epoch, tensor.clone(), off))
                        .or_insert_with(Vec::new);
                    if hist.iter().any(|(who, is_w)| *who != self.tid && *is_w) {
                        return Err(format!(
                            "Unfenced intra-epoch shared memory RAW hazard on '{}'@{}",
                            tensor, off
                        ));
                    }
                    hist.push((self.tid, false));
                    smem_state
                        .get(&(tensor.clone(), off))
                        .copied()
                        .ok_or_else(|| {
                            format!("Read from uninitialized shared memory '{}'@{}", tensor, off)
                        })
                }
            }
            ValueExpr::Unary { op, arg } => {
                let inner =
                    self.lower_val(arg, dag, oracle, smem_state, smem_epoch_history, epoch, z3)?;
                if op == "copy" || op == "initial_read" {
                    return Ok(inner);
                }
                if op.starts_with("shfl_") {
                    return Err(format!("Nested shuffle '{}' unsupported in expression", op));
                }
                Ok(dag.push(DagNode::Unary {
                    op: op.clone(),
                    arg: inner,
                }))
            }
            ValueExpr::Binary {
                op,
                lhs,
                rhs,
                commutative,
            } => {
                if op == "fma" || op == "fma_rn" || op.starts_with("fma_") {
                    if let ValueExpr::Binary {
                        op: pop,
                        lhs: ma,
                        rhs: mb,
                        ..
                    } = lhs.as_ref()
                    {
                        if pop == "fma_pair" {
                            let da = self.lower_val(
                                ma,
                                dag,
                                oracle,
                                smem_state,
                                smem_epoch_history,
                                epoch,
                                z3,
                            )?;
                            let db = self.lower_val(
                                mb,
                                dag,
                                oracle,
                                smem_state,
                                smem_epoch_history,
                                epoch,
                                z3,
                            )?;
                            let dc = self.lower_val(
                                rhs,
                                dag,
                                oracle,
                                smem_state,
                                smem_epoch_history,
                                epoch,
                                z3,
                            )?;
                            if op == "fma" || op == "fma_rn" {
                                return Ok(dag.push(DagNode::Fma {
                                    a: da,
                                    b: db,
                                    c: dc,
                                }));
                            }
                        }
                    }
                }
                let mut dl =
                    self.lower_val(lhs, dag, oracle, smem_state, smem_epoch_history, epoch, z3)?;
                let mut dr =
                    self.lower_val(rhs, dag, oracle, smem_state, smem_epoch_history, epoch, z3)?;
                if *commutative && dl > dr {
                    std::mem::swap(&mut dl, &mut dr);
                }
                Ok(dag.push(DagNode::Binary {
                    op: op.clone(),
                    lhs: dl,
                    rhs: dr,
                    commutative: *commutative,
                }))
            }
            ValueExpr::Select {
                cond_bool,
                then_val,
                else_val,
                ..
            } => {
                let cb_raw = cond_bool
                    .as_ref()
                    .ok_or_else(|| "Select lacks structured BoolExpr condition".to_string())?;
                let cb = self.eval_bool(cb_raw);
                if let Ok(decided) = oracle.eval_bool_decided(&cb, z3) {
                    if decided {
                        self.lower_val(
                            then_val,
                            dag,
                            oracle,
                            smem_state,
                            smem_epoch_history,
                            epoch,
                            z3,
                        )
                    } else {
                        self.lower_val(
                            else_val,
                            dag,
                            oracle,
                            smem_state,
                            smem_epoch_history,
                            epoch,
                            z3,
                        )
                    }
                } else {
                    let dt = self.lower_val(
                        then_val,
                        dag,
                        oracle,
                        smem_state,
                        smem_epoch_history,
                        epoch,
                        z3,
                    )?;
                    let de = self.lower_val(
                        else_val,
                        dag,
                        oracle,
                        smem_state,
                        smem_epoch_history,
                        epoch,
                        z3,
                    )?;
                    if dt == de {
                        Ok(dt)
                    } else {
                        Ok(dag.push(DagNode::Select {
                            cond: cb,
                            then_val: dt,
                            else_val: de,
                        }))
                    }
                }
            }
            ValueExpr::Reduce { .. } => {
                Err("Abstract Reduce node unsupported in coordinate simulation".to_string())
            }
        }
    }

    fn run_until_stop(
        &mut self,
        cfg: &CfgProgram,
        dag: &mut ValDag,
        oracle: &mut DomainOracle<'_>,
        smem_state: &mut BTreeMap<(String, i64), DagId>,
        smem_epoch_history: &mut BTreeMap<(usize, String, i64), Vec<(i64, bool)>>,
        gm_writes: &mut BTreeMap<(String, SymExpr), RecordedWrite>,
        epoch: usize,
        warp_threads: usize,
        z3: &mut Z3Process,
    ) -> Result<ThreadStop, String> {
        let step_cap: usize = 65536;
        loop {
            self.steps += 1;
            if self.steps > step_cap {
                return Err("Coordinate symbolic simulation exceeded step budget".to_string());
            }
            let bb = cfg
                .blocks
                .get(self.pc_bb)
                .ok_or_else(|| format!("Invalid basic block {}", self.pc_bb))?;
            if !self.phis_done {
                let prev = self
                    .prev_bb
                    .ok_or_else(|| {
                        format!("Phi node executed without predecessor at bb {}", self.pc_bb)
                    })
                    .or_else(|e| if bb.phis.is_empty() { Ok(0) } else { Err(e) })?;
                if !bb.phis.is_empty() {
                    let mut next_sym = Vec::new();
                    let mut next_bool = Vec::new();
                    let mut next_ptr = Vec::new();
                    let mut next_val = Vec::new();
                    for phi in &bb.phis {
                        let (_, src) =
                            phi.incoming
                                .iter()
                                .find(|(p, _)| *p == prev)
                                .ok_or_else(|| {
                                    format!(
                                        "Missing phi incoming edge from bb {} for '{}'",
                                        prev, phi.dst
                                    )
                                })?;
                        if let Some(sv) = self.sym_regs.get(src).cloned() {
                            next_sym.push((phi.dst.clone(), sv));
                        } else if let Ok(iv) = src.parse::<i64>() {
                            next_sym.push((phi.dst.clone(), SymExpr::Const(iv)));
                        }
                        if let Some(bv) = self.bool_regs.get(src).cloned() {
                            next_bool.push((phi.dst.clone(), bv));
                        }
                        if let Some(pv) = self.ptr_regs.get(src).cloned() {
                            next_ptr.push((phi.dst.clone(), pv));
                        }
                        if let Some(&vv) = self.val_regs.get(src) {
                            next_val.push((phi.dst.clone(), vv));
                        } else if let Some(bits) = parse_const_f32_bits(src) {
                            let cid = dag.push(DagNode::ConstBits {
                                width: 32,
                                bits: u64::from(bits),
                            });
                            next_val.push((phi.dst.clone(), cid));
                        }
                    }
                    for (d, v) in next_sym {
                        self.sym_regs.insert(d, v);
                    }
                    for (d, v) in next_bool {
                        self.bool_regs.insert(d, v);
                    }
                    for (d, v) in next_ptr {
                        self.ptr_regs.insert(d, v);
                    }
                    for (d, v) in next_val {
                        self.val_regs.insert(d, v);
                    }
                }
                self.phis_done = true;
            }

            if self.pc_inst < bb.insts.len() {
                let inst = &bb.insts[self.pc_inst];
                match inst {
                    CfgInst::AssignSym { dst, expr, .. } => {
                        let ev = self.eval_sym(expr);
                        let propagated_val = match expr {
                            SymExpr::Var(src) => self.val_regs.get(src).copied(),
                            SymExpr::Ite {
                                cond,
                                then_val,
                                else_val,
                            } => {
                                let cb = self.eval_bool(cond);
                                match oracle.eval_bool_decided(&cb, z3) {
                                    Ok(true) => match then_val.as_ref() {
                                        SymExpr::Var(s) => self.val_regs.get(s).copied(),
                                        _ => None,
                                    },
                                    Ok(false) => match else_val.as_ref() {
                                        SymExpr::Var(s) => self.val_regs.get(s).copied(),
                                        _ => None,
                                    },
                                    Err(_) => None,
                                }
                            }
                            _ => None,
                        };
                        if let Some(vid) = propagated_val {
                            self.val_regs.insert(dst.clone(), vid);
                        }
                        self.sym_regs.insert(dst.clone(), ev);
                        self.pc_inst += 1;
                    }
                    CfgInst::AssignBool { dst, expr, .. } => {
                        let bv = self.eval_bool(expr);
                        self.bool_regs.insert(dst.clone(), bv);
                        self.pc_inst += 1;
                    }
                    CfgInst::AssignPtr { dst, ptr, .. } => {
                        let mut np = ptr.clone();
                        np.byte_offset = self.eval_sym(&ptr.byte_offset);
                        self.ptr_regs.insert(dst.clone(), np);
                        self.pc_inst += 1;
                    }
                    CfgInst::AssignVal { dst, val, .. } => {
                        if let ValueExpr::Unary { op, arg } = val {
                            if let Some(m_str) = op.strip_prefix("shfl_bfly:") {
                                let mask = m_str
                                    .parse::<usize>()
                                    .map_err(|_| format!("Invalid shuffle mask '{}'", op))?;
                                if mask >= warp_threads {
                                    return Err(format!(
                                        "Shuffle mask {} exceeds warp width {}",
                                        mask, warp_threads
                                    ));
                                }
                                let src_dag = self.lower_val(
                                    arg,
                                    dag,
                                    oracle,
                                    smem_state,
                                    smem_epoch_history,
                                    epoch,
                                    z3,
                                )?;
                                return Ok(ThreadStop::WarpShuffle {
                                    bb: self.pc_bb,
                                    inst: self.pc_inst,
                                    mask,
                                    dst: dst.clone(),
                                    src_dag,
                                });
                            }
                        }
                        let vid = self.lower_val(
                            val,
                            dag,
                            oracle,
                            smem_state,
                            smem_epoch_history,
                            epoch,
                            z3,
                        )?;
                        self.val_regs.insert(dst.clone(), vid);
                        self.pc_inst += 1;
                    }
                    CfgInst::CastCheck { .. } => {
                        self.pc_inst += 1;
                    }
                    CfgInst::MemAccess {
                        op_id,
                        kind,
                        space,
                        buffer,
                        logical_lo,
                        logical_hi,
                        inst_guard,
                        value_expr,
                        ..
                    } => {
                        let g = self.eval_bool(inst_guard);
                        let active = oracle.eval_bool_decided(&g, z3)?;
                        if active && *kind != MemKind::Read {
                            if *kind != MemKind::Write {
                                return Err(
                                    "Atomic memory write unsupported in coordinate simulation"
                                        .to_string(),
                                );
                            }
                            let ve = value_expr.as_ref().ok_or_else(|| {
                                format!("Missing value expression on store to '{}'", buffer)
                            })?;
                            let mut lanes = Vec::new();
                            flatten_vec_pack(ve, &mut lanes);
                            let lo_ev = self.eval_sym(logical_lo);
                            let hi_ev = self.eval_sym(logical_hi);
                            let diff_ev =
                                kverify_ir::expr::cancel_affine_difference(&hi_ev, &lo_ev);
                            let total_bytes =
                                eval_const_sym(&diff_ev).filter(|&w| w > 0).ok_or_else(|| {
                                    format!("Non-constant store width on '{}'", buffer)
                                })?;
                            let n_lanes =
                                i64::try_from(lanes.len()).map_err(|_| "Invalid lane count")?;
                            if n_lanes <= 0 || total_bytes % n_lanes != 0 {
                                return Err(format!(
                                    "Store width {} incompatible with {} lanes on '{}'",
                                    total_bytes, n_lanes, buffer
                                ));
                            }
                            let lane_bytes = total_bytes / n_lanes;
                            for (li, lane_ve) in lanes.into_iter().enumerate() {
                                let lane_dag = self.lower_val(
                                    lane_ve,
                                    dag,
                                    oracle,
                                    smem_state,
                                    smem_epoch_history,
                                    epoch,
                                    z3,
                                )?;
                                let lane_off = SymExpr::add(
                                    lo_ev.clone(),
                                    SymExpr::Const((li as i64) * lane_bytes),
                                );
                                if space == "smem" {
                                    let off_c = eval_const_sym(&lane_off).ok_or_else(|| {
                                        format!(
                                            "Non-constant shared memory write offset '{:?}' on '{}'",
                                            lane_off, buffer
                                        )
                                    })?;
                                    let hist = smem_epoch_history
                                        .entry((epoch, buffer.clone(), off_c))
                                        .or_insert_with(Vec::new);
                                    if hist.iter().any(|(who, _)| *who != self.tid) {
                                        return Err(format!(
                                            "Unfenced intra-epoch shared memory write race on '{}'@{}",
                                            buffer, off_c
                                        ));
                                    }
                                    hist.push((self.tid, true));
                                    smem_state.insert((buffer.clone(), off_c), lane_dag);
                                } else if space == "gm" {
                                    let tb =
                                        oracle.contract.tensors.get(buffer).ok_or_else(|| {
                                            format!(
                                                "Global write to undeclared buffer '{}'",
                                                buffer
                                            )
                                        })?;
                                    if tb.elem_bytes != lane_bytes {
                                        return Err(format!(
                                            "Store lane width {} mismatches tensor '{}' elem_bytes {}",
                                            lane_bytes, buffer, tb.elem_bytes
                                        ));
                                    }
                                    let canon_off = oracle.canonicalize_offset(&lane_off)?;
                                    gm_writes.insert(
                                        (buffer.clone(), canon_off),
                                        RecordedWrite {
                                            op_id: *op_id,
                                            dag_id: lane_dag,
                                        },
                                    );
                                } else {
                                    return Err(format!(
                                        "Unsupported memory write space '{}' in coordinate simulation",
                                        space
                                    ));
                                }
                            }
                        }
                        self.pc_inst += 1;
                    }
                    CfgInst::SyncEvent {
                        op_id,
                        kind,
                        mode_id,
                        inst_guard,
                        ..
                    } => {
                        let g = self.eval_bool(inst_guard);
                        let active = oracle.eval_bool_decided(&g, z3)?;
                        if active && *kind == SyncKind::Barrier {
                            if *mode_id > 0 && *mode_id != oracle.contract.threads_per_block {
                                return Err(
                                    "Partial-CTA named barrier unsupported in coordinate simulation"
                                        .to_string(),
                                );
                            }
                            let bar_op = *op_id;
                            self.pc_inst += 1;
                            while self.pc_inst < bb.insts.len() {
                                if let CfgInst::SyncEvent {
                                    op_id: next_id,
                                    kind: SyncKind::Barrier,
                                    ..
                                } = &bb.insts[self.pc_inst]
                                {
                                    if *next_id == bar_op {
                                        self.pc_inst += 1;
                                        continue;
                                    }
                                }
                                break;
                            }
                            return Ok(ThreadStop::CtaBarrier { op_id: bar_op });
                        }
                        if active {
                            return Err(format!(
                                "Asynchronous sync event '{}' unsupported in coordinate simulation",
                                kind.as_str()
                            ));
                        }
                        self.pc_inst += 1;
                    }
                    CfgInst::GlobalBarrier => {
                        self.pc_inst += 1;
                        return Ok(ThreadStop::CtaBarrier { op_id: usize::MAX });
                    }
                    CfgInst::LifecycleEvent {
                        kind, inst_guard, ..
                    } => {
                        let g = self.eval_bool(inst_guard);
                        if oracle.eval_bool_decided(&g, z3)? {
                            return Err(format!(
                                "Lifecycle operation '{:?}' unsupported in coordinate simulation",
                                kind
                            ));
                        }
                        self.pc_inst += 1;
                    }
                    CfgInst::OpaqueCompute {
                        dst: None,
                        mnemonic,
                        ..
                    } => {
                        return Err(format!(
                            "Opaque side-effecting instruction '{}' in coordinate simulation",
                            mnemonic
                        ));
                    }
                    CfgInst::OpaqueCompute { dst: Some(_), .. } => {
                        self.pc_inst += 1;
                    }
                    CfgInst::UnsupportedEffect { reason } => {
                        return Err(reason.clone());
                    }
                }
                continue;
            }

            match &bb.term {
                Terminator::Return => return Ok(ThreadStop::Returned),
                Terminator::Jump(target) => {
                    self.prev_bb = Some(self.pc_bb);
                    self.pc_bb = *target;
                    self.pc_inst = 0;
                    self.phis_done = false;
                }
                Terminator::Branch {
                    cond_expr,
                    then_bb,
                    else_bb,
                    ..
                } => {
                    let cb = self.eval_bool(cond_expr);
                    let take_then = oracle.eval_bool_decided(&cb, z3)?;
                    self.prev_bb = Some(self.pc_bb);
                    self.pc_bb = if take_then { *then_bb } else { *else_bb };
                    self.pc_inst = 0;
                    self.phis_done = false;
                }
            }
        }
    }
}

fn simulate_cta_writes(
    cfg: &CfgProgram,
    contract: &KernelContract,
    arch: &HardwareSpec,
    dag: &mut ValDag,
    oracle: &mut DomainOracle<'_>,
    z3: &mut Z3Process,
) -> Result<BTreeMap<(String, SymExpr), RecordedWrite>, String> {
    let tpb = usize::try_from(contract.threads_per_block)
        .ok()
        .filter(|&n| (1..=1024).contains(&n))
        .ok_or_else(|| {
            format!(
                "threads_per_block {} outside coordinate simulation domain [1, 1024]",
                contract.threads_per_block
            )
        })?;
    let warp_threads =
        usize::try_from(arch.warp_threads.max(1)).map_err(|_| "Invalid warp_threads")?;
    let cfg_fixed_syms = oracle.fixed_syms_for_cfg(cfg);
    let mut threads: Vec<ThreadSimState> = (0..tpb)
        .map(|i| ThreadSimState::new(i as i64, cfg.entry, &cfg_fixed_syms))
        .collect();
    let mut smem_state: BTreeMap<(String, i64), DagId> = BTreeMap::new();
    let mut smem_epoch_history: BTreeMap<(usize, String, i64), Vec<(i64, bool)>> = BTreeMap::new();
    let mut gm_writes: BTreeMap<(String, SymExpr), RecordedWrite> = BTreeMap::new();
    let mut epoch: usize = 0;
    let epoch_cap: usize = 256;

    loop {
        if epoch > epoch_cap {
            return Err("CTA barrier epoch count exceeded coordinate simulation cap".to_string());
        }
        let mut epoch_stops: Vec<ThreadStop> = Vec::with_capacity(tpb);
        let mut chunk_start = 0;
        while chunk_start < tpb {
            let chunk_end = (chunk_start + warp_threads).min(tpb);
            let chunk_len = chunk_end - chunk_start;
            loop {
                let mut warp_stops = Vec::with_capacity(chunk_len);
                for th in &mut threads[chunk_start..chunk_end] {
                    let st = th.run_until_stop(
                        cfg,
                        dag,
                        oracle,
                        &mut smem_state,
                        &mut smem_epoch_history,
                        &mut gm_writes,
                        epoch,
                        warp_threads,
                        z3,
                    )?;
                    warp_stops.push(st);
                }
                if matches!(warp_stops.first(), Some(ThreadStop::WarpShuffle { .. })) {
                    if chunk_len != warp_threads {
                        return Err("Partial-warp butterfly shuffle unsupported".to_string());
                    }
                    let Some(ThreadStop::WarpShuffle {
                        bb: ref_bb,
                        inst: ref_inst,
                        mask: ref_mask,
                        ..
                    }) = warp_stops.first().cloned()
                    else {
                        return Err("Internal warp shuffle state mismatch".to_string());
                    };
                    let mut payloads = Vec::with_capacity(chunk_len);
                    let mut dsts = Vec::with_capacity(chunk_len);
                    for st in &warp_stops {
                        match st {
                            ThreadStop::WarpShuffle {
                                bb,
                                inst,
                                mask,
                                dst,
                                src_dag,
                            } if *bb == ref_bb && *inst == ref_inst && *mask == ref_mask => {
                                payloads.push(*src_dag);
                                dsts.push(dst.clone());
                            }
                            _ => {
                                return Err(
                                    "Divergent warp execution at butterfly shuffle".to_string()
                                );
                            }
                        }
                    }
                    for lane in 0..chunk_len {
                        let partner = lane ^ ref_mask;
                        threads[chunk_start + lane]
                            .val_regs
                            .insert(dsts[lane].clone(), payloads[partner]);
                        threads[chunk_start + lane].pc_inst += 1;
                    }
                    continue;
                }
                if warp_stops
                    .iter()
                    .any(|s| matches!(s, ThreadStop::WarpShuffle { .. }))
                {
                    return Err("Divergent warp execution across shuffle boundary".to_string());
                }
                epoch_stops.extend(warp_stops);
                break;
            }
            chunk_start = chunk_end;
        }

        if epoch_stops
            .iter()
            .all(|s| matches!(s, ThreadStop::Returned))
        {
            break;
        }
        let first_bar = match epoch_stops.first() {
            Some(ThreadStop::CtaBarrier { op_id }) => *op_id,
            _ => {
                return Err(
                    "Divergent CTA barrier arrival across threads in coordinate simulation"
                        .to_string(),
                );
            }
        };
        if !epoch_stops
            .iter()
            .all(|s| matches!(s, ThreadStop::CtaBarrier { op_id } if *op_id == first_bar))
        {
            return Err(
                "Threads arrived at distinct CTA barriers in coordinate simulation".to_string(),
            );
        }
        epoch += 1;
    }

    Ok(gm_writes)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RmsScaleDecomp {
    rsqrt_op: String,
    denom_arg: DagId,
    input_leaf: (String, SymExpr),
    weight_leaf: Option<(String, SymExpr)>,
}

fn is_add_f32_op(op: &str) -> bool {
    let (base, mode) = rounding(op);
    matches!(base, "add" | "fadd" | "vadd")
        && mode == "RNE"
        && !op.contains("ftz")
        && !op.contains("sat")
}

fn is_mul_f32_op(op: &str) -> bool {
    let (base, mode) = rounding(op);
    matches!(base, "mul" | "fmul" | "vmul")
        && mode == "RNE"
        && !op.contains("ftz")
        && !op.contains("sat")
}

fn is_div_f32_op(op: &str) -> bool {
    let (base, mode) = rounding(op);
    matches!(base, "div" | "fdiv" | "vdiv")
        && mode == "RNE"
        && !op.contains("ftz")
        && !op.contains("sat")
}

fn extract_weight_plus_zero(dag: &ValDag, id: DagId) -> Option<(String, SymExpr)> {
    match &dag.nodes[id] {
        DagNode::TensorLoad {
            tensor,
            byte_offset,
        } => Some((tensor.clone(), byte_offset.clone())),
        DagNode::Binary { op, lhs, rhs, .. } if is_add_f32_op(op) => {
            if dag.is_zero_f32(*lhs) {
                extract_weight_plus_zero(dag, *rhs)
            } else if dag.is_zero_f32(*rhs) {
                extract_weight_plus_zero(dag, *lhs)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_rsqrt_mul_input(dag: &ValDag, id: DagId) -> Option<(String, DagId, (String, SymExpr))> {
    let DagNode::Binary { op, lhs, rhs, .. } = &dag.nodes[id] else {
        return None;
    };
    if !is_mul_f32_op(op) {
        return None;
    }
    for (cand_r, cand_x) in [(*lhs, *rhs), (*rhs, *lhs)] {
        if let (
            DagNode::Unary { op: uop, arg: q },
            DagNode::TensorLoad {
                tensor,
                byte_offset,
            },
        ) = (&dag.nodes[cand_r], &dag.nodes[cand_x])
        {
            if uop.starts_with("rsqrt_approx") {
                return Some((uop.clone(), *q, (tensor.clone(), byte_offset.clone())));
            }
        }
    }
    None
}

fn match_rms_scale_output(dag: &ValDag, id: DagId) -> Option<RmsScaleDecomp> {
    if let Some((rsqrt_op, denom_arg, input_leaf)) = extract_rsqrt_mul_input(dag, id) {
        return Some(RmsScaleDecomp {
            rsqrt_op,
            denom_arg,
            input_leaf,
            weight_leaf: None,
        });
    }
    let DagNode::Binary { op, lhs, rhs, .. } = &dag.nodes[id] else {
        return None;
    };
    if !is_mul_f32_op(op) {
        return None;
    }
    for (cand_prod, cand_w) in [(*lhs, *rhs), (*rhs, *lhs)] {
        if let (Some((rsqrt_op, denom_arg, input_leaf)), Some(w_leaf)) = (
            extract_rsqrt_mul_input(dag, cand_prod),
            extract_weight_plus_zero(dag, cand_w),
        ) {
            return Some(RmsScaleDecomp {
                rsqrt_op,
                denom_arg,
                input_leaf,
                weight_leaf: Some(w_leaf),
            });
        }
    }
    None
}

#[derive(Debug, Clone)]
struct SquareReductionSummary {
    leaves: Vec<(String, SymExpr)>,
    max_rounding_depth: u32,
    rounded_ops: u64,
    divisor_bits: u32,
    eps_bits: u32,
}

fn max_abs_bound_exp(contract: &KernelContract, tensor: &str) -> Option<(u32, i32)> {
    let tb = contract.tensors.get(tensor)?;
    if tb.elem_bytes != 4 {
        return None;
    }
    let dom = tb.value_domain.map_or(FloatValueDomain::Finite, |v| v);
    if !matches!(
        dom,
        FloatValueDomain::Finite
            | FloatValueDomain::NonNegativeFinite
            | FloatValueDomain::PositiveFinite
    ) {
        return None;
    }
    let mbits = tb.max_abs_f32_bits?;
    let mv = f32::from_bits(mbits & 0x7fff_ffff);
    if !mv.is_finite() || mv <= 0.0 {
        return None;
    }
    let raw_exp = (((mbits >> 23) & 0xff) as i32) - 127;
    let ceil_pow2 = if (mbits & 0x007f_ffff) == 0 {
        raw_exp
    } else {
        raw_exp + 1
    };
    Some((mbits & 0x7fff_ffff, ceil_pow2))
}

fn collect_square_sum_tree(
    dag: &ValDag,
    contract: &KernelContract,
    id: DagId,
    depth: u32,
    leaves: &mut Vec<((String, SymExpr), u32)>,
    rounded_ops: &mut u64,
) -> Option<i32> {
    if depth > 512 {
        return None;
    }
    if dag.is_zero_f32(id) {
        return Some(-126);
    }
    match &dag.nodes[id] {
        DagNode::Binary { op, lhs, rhs, .. } if is_add_f32_op(op) => {
            *rounded_ops += 1;
            let el = collect_square_sum_tree(dag, contract, *lhs, depth + 1, leaves, rounded_ops)?;
            let er = collect_square_sum_tree(dag, contract, *rhs, depth + 1, leaves, rounded_ops)?;
            Some(el.max(er))
        }
        DagNode::Binary { op, lhs, rhs, .. } if is_mul_f32_op(op) && lhs == rhs => {
            let DagNode::TensorLoad {
                tensor,
                byte_offset,
            } = &dag.nodes[*lhs]
            else {
                return None;
            };
            let (_, ceil_exp) = max_abs_bound_exp(contract, tensor)?;
            *rounded_ops += 1;
            leaves.push(((tensor.clone(), byte_offset.clone()), depth + 1));
            Some(2 * ceil_exp)
        }
        DagNode::Fma { a, b, c } if a == b => {
            let DagNode::TensorLoad {
                tensor,
                byte_offset,
            } = &dag.nodes[*a]
            else {
                return None;
            };
            let (_, ceil_exp) = max_abs_bound_exp(contract, tensor)?;
            *rounded_ops += 1;
            let sq_exp = 2 * ceil_exp;
            leaves.push(((tensor.clone(), byte_offset.clone()), depth + 1));
            if dag.is_zero_f32(*c) {
                Some(sq_exp)
            } else {
                let ec =
                    collect_square_sum_tree(dag, contract, *c, depth + 1, leaves, rounded_ops)?;
                Some(sq_exp.max(ec))
            }
        }
        _ => None,
    }
}

fn analyze_rms_denominator(
    dag: &ValDag,
    contract: &KernelContract,
    q_id: DagId,
) -> Option<SquareReductionSummary> {
    let DagNode::Binary { op, lhs, rhs, .. } = &dag.nodes[q_id] else {
        return None;
    };
    if !is_add_f32_op(op) {
        return None;
    }
    let (div_id, eps_id) = match (&dag.nodes[*lhs], &dag.nodes[*rhs]) {
        (DagNode::Binary { op: dop, .. }, _) if is_div_f32_op(dop) => (*lhs, *rhs),
        (_, DagNode::Binary { op: dop, .. }) if is_div_f32_op(dop) => (*rhs, *lhs),
        _ => return None,
    };
    let eps_val = dag.const_f32(eps_id)?;
    if !eps_val.is_finite() || eps_val < 1.0 {
        return None;
    }
    let DagNode::Binary {
        op: dop,
        lhs: sum_id,
        rhs: div_rhs,
        ..
    } = &dag.nodes[div_id]
    else {
        return None;
    };
    if !is_div_f32_op(dop) {
        return None;
    }
    let div_val = dag.const_f32(*div_rhs)?;
    if !div_val.is_finite() || div_val < 1.0 {
        return None;
    }
    let mut leaves_with_depth = Vec::new();
    let mut rounded_ops: u64 = 2;
    let max_leaf_sq_exp = collect_square_sum_tree(
        dag,
        contract,
        *sum_id,
        2,
        &mut leaves_with_depth,
        &mut rounded_ops,
    )?;
    if leaves_with_depth.is_empty() {
        return None;
    }
    let count_bits = (usize::BITS - (leaves_with_depth.len() - 1).leading_zeros()) as i32;
    let sum_upper_exp = max_leaf_sq_exp + count_bits + 1;
    let max_exp_limit: i32 = 127;
    if sum_upper_exp >= max_exp_limit {
        return None;
    }
    let max_rounding_depth = leaves_with_depth
        .iter()
        .map(|(_, d)| *d)
        .max()
        .map_or(2, |m| m);
    let mut leaves: Vec<(String, SymExpr)> =
        leaves_with_depth.into_iter().map(|(l, _)| l).collect();
    leaves.sort();
    Some(SquareReductionSummary {
        leaves,
        max_rounding_depth,
        rounded_ops,
        divisor_bits: div_val.to_bits(),
        eps_bits: eps_val.to_bits(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct RmsProofTemplateKey {
    buffer: String,
    rsqrt_op: String,
    same_denom_dag: bool,
    base_denom: DagId,
    cand_denom: DagId,
    input_max_bits: u32,
    weight_max_bits: Option<u32>,
}

fn discharge_rms_template(
    key: &RmsProofTemplateKey,
    dag: &ValDag,
    contract: &KernelContract,
    arch: &HardwareSpec,
    tol: OutputToleranceSpec,
    z3: &mut Z3Process,
) -> Result<(), String> {
    let ppb = arch
        .approx_f32_rel_ppb
        .as_ref()
        .and_then(|s| s.rel_ppb_for_op(&key.rsqrt_op))
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            format!(
                "Architecture '{}' lacks [approx_f32_rel_ppb] bound for '{}'",
                arch.arch_id, key.rsqrt_op
            )
        })?;
    let rsqrt_err = DyadicRat::from_u64_ratio(ppb, 1_000_000_000);
    let u = DyadicRat::pow2_den(1, 24);
    let eta = DyadicRat::pow2_den(1, 150);

    let base_sum = analyze_rms_denominator(dag, contract, key.base_denom).ok_or_else(|| {
        "Unable to establish positive finite denominator bounds on baseline RMS reduction"
            .to_string()
    })?;
    let cand_sum = analyze_rms_denominator(dag, contract, key.cand_denom).ok_or_else(|| {
        "Unable to establish positive finite denominator bounds on candidate RMS reduction"
            .to_string()
    })?;
    if base_sum.divisor_bits != cand_sum.divisor_bits
        || base_sum.eps_bits != cand_sum.eps_bits
        || base_sum.leaves != cand_sum.leaves
    {
        return Err(
            "Baseline and candidate reduction denominators do not aggregate the same squared leaf set"
                .to_string(),
        );
    }

    let delta = if key.same_denom_dag {
        rsqrt_err
    } else {
        let depth = base_sum.max_rounding_depth.max(cand_sum.max_rounding_depth);
        let ops = base_sum.rounded_ops.max(cand_sum.rounded_ops);
        let one = DyadicRat::from_u64_ratio(1, 1);
        let term_u = one.add(&u).pow(depth);
        let term_eta = one.add(&eta.mul(&DyadicRat::from_u64_ratio(ops, 1)));
        let raw_rho = term_u
            .mul(&term_eta)
            .sub_checked(&one)
            .ok_or_else(|| "Invalid negative reduction error budget".to_string())?;
        let scale: u64 = 1_000_000_000;
        let rho_num = raw_rho.ceil_scaled_ppb(scale);
        let rho = DyadicRat::from_u64_ratio(rho_num, scale);
        if !rho.lt_one() || rho_num == 0 {
            return Err("Reduction tree error budget rho falls outside (0, 1)".to_string());
        }
        let one_minus_rho = one
            .sub_checked(&rho)
            .ok_or_else(|| "1 - rho underflow".to_string())?;
        let one_plus_rho = one.add(&rho);
        let mut lo: u64 = 0;
        let mut hi: u64 = scale;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            let v = DyadicRat::from_u64_ratio(mid, scale);
            let one_plus_v_sq = one.add(&v).pow(2);
            let Some(one_minus_v) = one.sub_checked(&v) else {
                hi = mid;
                continue;
            };
            let one_minus_v_sq = one_minus_v.pow(2);
            if one_plus_v_sq.mul(&one_minus_rho).ge(&one)
                && one.ge(&one_minus_v_sq.mul(&one_plus_rho))
            {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let g = DyadicRat::from_u64_ratio(hi, scale);
        if !g.lt_one() {
            return Err("Inverse-square-root propagation bound g >= 1".to_string());
        }
        let comb = one
            .add(&g)
            .mul(&one.add(&rsqrt_err))
            .sub_checked(&one)
            .ok_or_else(|| "Combined rsqrt error underflow".to_string())?;
        let nra_smt = format!(
            "(set-logic QF_NRA)
             (declare-const z Real)
             (declare-const h Real)
             (declare-const r Real)
             (assert (and (<= {} z) (<= z {})))
             (assert (and (> h 0) (= (* z h h) 1)))
             (assert (and (<= {} r) (<= r {})))
             (assert (or (< (* r h) {}) (> (* r h) {})))
",
            one_minus_rho.to_smt2(),
            one_plus_rho.to_smt2(),
            one.sub_checked(&rsqrt_err)
                .ok_or_else(|| "1 - rsqrt_err underflow".to_string())?
                .to_smt2(),
            one.add(&rsqrt_err).to_smt2(),
            one.sub_checked(&comb)
                .ok_or_else(|| "1 - delta underflow".to_string())?
                .to_smt2(),
            one.add(&comb).to_smt2(),
        );
        if !verify_raw_smt2_unsat(z3, &nra_smt, 12000, false) {
            return Err(
                "Inconclusive QF_NRA inverse-square-root reduction-order error propagation proof"
                    .to_string(),
            );
        }
        comb
    };

    let x_max = DyadicRat::from_nonneg_f32_bits(key.input_max_bits)
        .ok_or_else(|| "Invalid input max_abs_f32_bits".to_string())?;
    let rtol = DyadicRat::from_nonneg_f64_bits(tol.rtol_bits)
        .ok_or_else(|| "Invalid output tolerance rtol".to_string())?;
    let atol = DyadicRat::from_nonneg_f64_bits(tol.atol_bits)
        .ok_or_else(|| "Invalid output tolerance atol".to_string())?;

    let mut lra = String::from(
        "(set-logic QF_LRA)
         (define-fun mag ((x Real)) Real (ite (< x 0) (- x) x))
         (declare-const T Real)
",
    );
    match key.weight_max_bits {
        Some(w_bits) => {
            let w_max = DyadicRat::from_nonneg_f32_bits(w_bits)
                .ok_or_else(|| "Invalid weight max_abs_f32_bits".to_string())?;
            let t_max = x_max.mul(&w_max);
            let eta_w = eta.mul(&w_max);
            lra.push_str(&format!(
                "(assert (<= (mag T) {}))
",
                t_max.to_smt2()
            ));
            for side in ["B", "C"] {
                lra.push_str(&format!(
                    "(declare-const {side}0 Real)
                     (declare-const {side}1 Real)
                     (declare-const {side} Real)
                     (assert (<= (mag (- {side}0 T)) (* {} (mag T))))
                     (assert (<= (mag (- {side}1 {side}0)) (+ (* {} (mag {side}0)) {})))
                     (assert (<= (mag (- {side} {side}1)) (+ (* {} (mag {side}1)) {})))
",
                    delta.to_smt2(),
                    u.to_smt2(),
                    eta_w.to_smt2(),
                    u.to_smt2(),
                    eta.to_smt2(),
                ));
            }
        }
        None => {
            lra.push_str(&format!(
                "(assert (<= (mag T) {}))
",
                x_max.to_smt2()
            ));
            for side in ["B", "C"] {
                lra.push_str(&format!(
                    "(declare-const {side}0 Real)
                     (declare-const {side} Real)
                     (assert (<= (mag (- {side}0 T)) (* {} (mag T))))
                     (assert (<= (mag (- {side} {side}0)) (+ (* {} (mag {side}0)) {})))
",
                    delta.to_smt2(),
                    u.to_smt2(),
                    eta.to_smt2(),
                ));
            }
        }
    }

    let exceed_b = format!(
        "(> (mag (- C B)) (+ {} (* {} (mag B))))",
        atol.to_smt2(),
        rtol.to_smt2()
    );
    if tol.symmetric {
        let exceed_c = format!(
            "(> (mag (- C B)) (+ {} (* {} (mag C))))",
            atol.to_smt2(),
            rtol.to_smt2()
        );
        lra.push_str(&format!(
            "(assert (or {} {}))
",
            exceed_b, exceed_c
        ));
    } else {
        lra.push_str(&format!(
            "(assert {})
",
            exceed_b
        ));
    }

    if !verify_raw_smt2_unsat(z3, &lra, 12000, false) {
        let cause = if key.same_denom_dag {
            format!(
                "Declared output_tolerances.{} (atol={:e}, rtol={:e}) is insufficient to discharge independent hardware approximate instruction '{}' error budget ({} ppb)",
                key.buffer,
                tol.atol(),
                tol.rtol(),
                key.rsqrt_op,
                ppb
            )
        } else {
            format!(
                "Declared output_tolerances.{} (atol={:e}, rtol={:e}) is insufficient to discharge combined reduction-order rounding tree (depth {}, {} ops) and approximate '{}' error budget",
                key.buffer,
                tol.atol(),
                tol.rtol(),
                base_sum.max_rounding_depth.max(cand_sum.max_rounding_depth),
                base_sum.rounded_ops.max(cand_sum.rounded_ops),
                key.rsqrt_op
            )
        };
        return Err(cause);
    }
    Ok(())
}

pub fn verify_coordinate_bounded_equivalence(
    base_cfg: &CfgProgram,
    base_k: &AnalyzedKernel,
    cand_cfg: &CfgProgram,
    cand_k: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let findings = Vec::new();
    let mut unknowns = Vec::new();

    if [base_k, cand_k].iter().any(|k| {
        k.lifecycle_ops
            .iter()
            .any(|e| e.kind == LifecycleKind::TmaTensorWrite)
    }) {
        unknowns.push("Tensor transfer output state is not represented by explicit stores".into());
        return (findings, unknowns);
    }

    let mut oracle = match DomainOracle::new(contract, arch, base_k) {
        Ok(o) => o,
        Err(e) => {
            unknowns.push(e);
            return (findings, unknowns);
        }
    };
    let mut dag = ValDag::new();

    let base_writes = match simulate_cta_writes(base_cfg, contract, arch, &mut dag, &mut oracle, z3)
    {
        Ok(w) => w,
        Err(e) => {
            unknowns.push(format!(
                "Baseline coordinate symbolic evaluation inconclusive: {}",
                e
            ));
            return (findings, unknowns);
        }
    };
    let cand_writes = match simulate_cta_writes(cand_cfg, contract, arch, &mut dag, &mut oracle, z3)
    {
        Ok(w) => w,
        Err(e) => {
            unknowns.push(format!(
                "Candidate coordinate symbolic evaluation inconclusive: {}",
                e
            ));
            return (findings, unknowns);
        }
    };

    if let Err(e) = oracle.discharge_pending_eqs(z3) {
        unknowns.push(e);
        return (findings, unknowns);
    }

    if base_writes.is_empty() && cand_writes.is_empty() {
        return (findings, unknowns);
    }
    if base_writes.keys().ne(cand_writes.keys()) {
        unknowns.push(format!(
            "Final global write coordinate sets differ between baseline ({} coordinates) and candidate ({} coordinates)",
            base_writes.len(),
            cand_writes.len()
        ));
        return (findings, unknowns);
    }

    let shared_det = contract.approx_semantics == Some(ApproxSemantics::SharedDeterministic);
    let mut rms_templates_proved: BTreeSet<RmsProofTemplateKey> = BTreeSet::new();
    let mut exact_identical_recorded = false;

    for ((buf, coord_off), bw) in &base_writes {
        let Some(cw) = cand_writes.get(&(buf.clone(), coord_off.clone())) else {
            unknowns.push(format!(
                "Missing candidate write at '{}'@'{:?}'",
                buf, coord_off
            ));
            return (findings, unknowns);
        };
        let _ = (bw.op_id, cw.op_id);
        let active_tol = contract
            .output_tolerances
            .get(buf)
            .copied()
            .filter(|t| t.is_nonzero());

        let uses_indep_approx =
            !shared_det && (dag.has_approx(bw.dag_id) || dag.has_approx(cw.dag_id));

        if bw.dag_id == cw.dag_id && !uses_indep_approx {
            if !exact_identical_recorded {
                z3.record(&format!("coordinate_structural_eq buffer={}", buf));
                exact_identical_recorded = true;
            }
            continue;
        }

        let Some(tol) = active_tol else {
            unknowns.push(format!(
                "Output buffer '{}' lacks nonzero output_tolerances for non-identical coordinate expression",
                buf
            ));
            return (findings, unknowns);
        };

        if !uses_indep_approx {
            if let (Some(b_ve), Some(c_ve)) = (
                dag.to_value_expr(bw.dag_id, 20),
                dag.to_value_expr(cw.dag_id, 20),
            ) {
                let empty_map = BTreeMap::new();
                let empty_reps = Vec::new();
                let mut fp_builder =
                    crate::verify_equiv::QfFpEquivBuilder::new(contract, &empty_map, &empty_reps);
                if let (Some(b_fp), Some(c_fp)) = (
                    fp_builder.lower_expr(&b_ve, 0),
                    fp_builder.lower_expr(&c_ve, 0),
                ) {
                    let mut script = String::new();
                    let mut leaves_ok = true;
                    let mut tensor_leaves = Vec::with_capacity(fp_builder.leaves.len());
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
                            leaves_ok = false;
                            break;
                        }
                        let (dom, min_b, max_b) = match contract.tensors.get(t_name) {
                            Some(tb) => (
                                tb.value_domain.map_or(FloatValueDomain::Finite, |v| v),
                                tb.min_abs_f32_bits,
                                tb.max_abs_f32_bits,
                            ),
                            None => (FloatValueDomain::Finite, None, None),
                        };
                        emit_num_domain_smt2(&fp_sym, dom, min_b, max_b, &mut script);
                    }
                    if leaves_ok && fp_builder.scalar_params.is_empty() {
                        for ad in &fp_builder.approx_decls {
                            script.push_str(ad);
                        }
                        script.push_str(&fp_builder.defs);
                        let mut s32 = script.clone();
                        s32.push_str(&build_tolerance_violation_assertion_f32(&b_fp, &c_fp, tol));
                        let qf_ok = (|| -> Result<bool, String> {
                            let mut ctx = SmtContext::new(contract)?;
                            ctx.bind_exec_domain(arch, base_k, &[])?;
                            let p32 = z3.probe(|pz3| {
                                ctx.check_combined_int_fp(
                                    pz3,
                                    &BoolExpr::Lit(true),
                                    &tensor_leaves,
                                    &fp_builder.int_bool_bindings,
                                    &s32,
                                    &["block_idx"],
                                    12000,
                                )
                            })?;
                            match p32 {
                                SatOutcome::Unsat => {
                                    let _ = ctx.check_combined_int_fp(
                                        z3,
                                        &BoolExpr::Lit(true),
                                        &tensor_leaves,
                                        &fp_builder.int_bool_bindings,
                                        &s32,
                                        &["block_idx"],
                                        12000,
                                    )?;
                                    Ok(true)
                                }
                                SatOutcome::Sat(_) => {
                                    let mut s64 = script.clone();
                                    s64.push_str(&build_tolerance_violation_assertion_f64(
                                        &b_fp, &c_fp, tol, true,
                                    ));
                                    let p64 = z3.probe(|pz3| {
                                        ctx.check_combined_int_fp(
                                            pz3,
                                            &BoolExpr::Lit(true),
                                            &tensor_leaves,
                                            &fp_builder.int_bool_bindings,
                                            &s64,
                                            &["block_idx"],
                                            16000,
                                        )
                                    })?;
                                    match p64 {
                                        SatOutcome::Unsat => {
                                            let _ = ctx.check_combined_int_fp(
                                                z3,
                                                &BoolExpr::Lit(true),
                                                &tensor_leaves,
                                                &fp_builder.int_bool_bindings,
                                                &s64,
                                                &["block_idx"],
                                                16000,
                                            )?;
                                            Ok(true)
                                        }
                                        SatOutcome::Sat(_) | SatOutcome::Unknown(_) => Ok(false),
                                    }
                                }
                                SatOutcome::Unknown(_) => Ok(false),
                            }
                        })();
                        if matches!(qf_ok, Ok(true)) {
                            continue;
                        }
                    }
                }
            }
        }

        if let (Some(bd), Some(cd)) = (
            match_rms_scale_output(&dag, bw.dag_id),
            match_rms_scale_output(&dag, cw.dag_id),
        ) {
            if bd.rsqrt_op == cd.rsqrt_op
                && bd.input_leaf == cd.input_leaf
                && bd.weight_leaf == cd.weight_leaf
            {
                let Some((in_max_bits, _)) = max_abs_bound_exp(contract, &bd.input_leaf.0) else {
                    unknowns.push(format!(
                        "Input tensor '{}' lacks finite max_abs bound required for tolerance discharge",
                        bd.input_leaf.0
                    ));
                    return (findings, unknowns);
                };
                let w_max_bits = match &bd.weight_leaf {
                    Some((wt, _)) => match max_abs_bound_exp(contract, wt) {
                        Some((wb, _)) => Some(wb),
                        None => {
                            unknowns.push(format!(
                                "Weight tensor '{}' lacks finite max_abs bound required for tolerance discharge",
                                wt
                            ));
                            return (findings, unknowns);
                        }
                    },
                    None => None,
                };
                let tkey = RmsProofTemplateKey {
                    buffer: buf.clone(),
                    rsqrt_op: bd.rsqrt_op,
                    same_denom_dag: bd.denom_arg == cd.denom_arg,
                    base_denom: bd.denom_arg,
                    cand_denom: cd.denom_arg,
                    input_max_bits: in_max_bits,
                    weight_max_bits: w_max_bits,
                };
                if !rms_templates_proved.contains(&tkey) {
                    if let Err(e) = discharge_rms_template(&tkey, &dag, contract, arch, tol, z3) {
                        unknowns.push(e);
                        return (findings, unknowns);
                    }
                    rms_templates_proved.insert(tkey);
                }
                continue;
            }
        }

        unknowns.push(format!(
            "Coordinate expression divergence at '{}'@'{:?}' exceeds supported bounded numerical proof templates",
            buf, coord_off
        ));
        return (findings, unknowns);
    }

    (findings, unknowns)
}
