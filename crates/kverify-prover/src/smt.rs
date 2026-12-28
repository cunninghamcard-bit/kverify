use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::expr::{parse_contract_expr, BoolExpr, CmpOp, SymExpr};
use kverify_middle::model::AnalyzedKernel;
use z3::ast::Int;
use z3::{Config, Context, Optimize, Params, SatResult, Solver};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SatOutcome {
    Unsat,
    Sat(BTreeMap<String, i64>),
    Unknown(String),
}

pub struct Z3Process {
    ctx: Context,
    pub transcript: Vec<String>,
    pub record_transcript: bool,
    pub timeout_strikes: usize,
    pub has_refutation: bool,
}

impl Z3Process {
    pub fn spawn(record_transcript: bool) -> Result<Self, String> {
        let mut cfg = Config::new();
        cfg.set_model_generation(true);
        let ctx = Context::new(&cfg);
        Ok(Self {
            ctx,
            transcript: Vec::new(),
            record_transcript,
            timeout_strikes: 0,
            has_refutation: false,
        })
    }
}

pub fn smt_i128(v: i128) -> String {
    if v < 0 {
        format!("(- {})", -v)
    } else {
        v.to_string()
    }
}

pub fn smt_int(v: i64) -> String {
    smt_i128(v as i128)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitOpKind {
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitwiseObligation {
    pub kind: BitOpKind,
    pub out_var: String,
    pub lhs_var: String,
    pub rhs_var: String,
}

fn eval_exact_bitop(kind: BitOpKind, lhs: i128, rhs: i128) -> Option<i128> {
    match kind {
        BitOpKind::And => Some(lhs & rhs),
        BitOpKind::Or => Some(lhs | rhs),
        BitOpKind::Xor => Some(lhs ^ rhs),
        BitOpKind::Shl => {
            if !(0..=62).contains(&rhs) || lhs < 0 {
                None
            } else {
                lhs.checked_shl(rhs as u32)
            }
        }
        BitOpKind::Shr => {
            if !(0..=62).contains(&rhs) || lhs < 0 {
                None
            } else {
                Some(lhs >> (rhs as u32))
            }
        }
    }
}

fn parse_z3_int_i128(raw: &str) -> Option<i128> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix("(- ").and_then(|s| s.strip_suffix(')')) {
        let mag = inner.trim().parse::<i128>().ok()?;
        return mag.checked_neg();
    }
    t.parse::<i128>().ok()
}

fn eval_model_i128(model: &z3::Model<'_>, ctx: &Context, var_name: &str) -> Option<i128> {
    let ast = Int::new_const(ctx, var_name);
    let val_ast = model.eval(&ast, true)?;
    if let Some(iv) = val_ast.as_i64() {
        return Some(i128::from(iv));
    }
    parse_z3_int_i128(&val_ast.to_string())
}

pub struct SmtContext<'a> {
    pub contract: &'a KernelContract,
    pub declared_vars: BTreeSet<String>,
    pub allowed_symbols: BTreeSet<String>,
    pub var_bounds: BTreeMap<String, (i128, i128)>,
    pub assertions: Vec<String>,
    pub bilinear_obligations: Vec<(String, String, String)>,
    pub xor_obligations: Vec<(String, String, String)>,
    pub bitwise_obligations: Vec<BitwiseObligation>,
    pub unconstrained_load_tensors: Vec<String>,
    euclid_cache: BTreeMap<(String, i64), (String, String)>,
    sym_euclid_cache: BTreeMap<(String, String), (String, String)>,
    bits_cache: BTreeMap<(String, u32, u32), Vec<String>>,
    pub uninterp_cache: BTreeMap<(String, String), String>,
    scalar_exprs: BTreeMap<String, SymExpr>,
    prod_cache: BTreeMap<(String, String), String>,
    term_alias: BTreeMap<String, String>,
    fresh_counter: usize,
}

impl<'a> SmtContext<'a> {
    pub fn new(contract: &'a KernelContract) -> Result<Self, String> {
        let mut ctx = Self {
            contract,
            declared_vars: BTreeSet::new(),
            allowed_symbols: BTreeSet::new(),
            var_bounds: BTreeMap::new(),
            assertions: Vec::new(),
            bilinear_obligations: Vec::new(),
            xor_obligations: Vec::new(),
            bitwise_obligations: Vec::new(),
            unconstrained_load_tensors: Vec::new(),
            euclid_cache: BTreeMap::new(),
            sym_euclid_cache: BTreeMap::new(),
            bits_cache: BTreeMap::new(),
            uninterp_cache: BTreeMap::new(),
            scalar_exprs: BTreeMap::new(),
            prod_cache: BTreeMap::new(),
            term_alias: BTreeMap::new(),
            fresh_counter: 0,
        };
        ctx.set_var_bounds("__dma_row", 0, 4096);
        ctx.set_var_bounds("__dma_row_1", 0, 4096);
        ctx.set_var_bounds("__dma_row_2", 0, 4096);
        for d_name in &contract.dim_order {
            if let Some(d_bound) = contract.dims.get(d_name) {
                let v = ctx.declare_var(d_name);
                ctx.set_var_bounds_i128(
                    d_name,
                    i128::from(d_bound.min_val),
                    i128::from(d_bound.max_val),
                );
                ctx.assertions
                    .push(format!("(>= {} {})", v, smt_int(d_bound.min_val)));
                ctx.assertions
                    .push(format!("(<= {} {})", v, smt_int(d_bound.max_val)));
                if d_bound.divisible_by > 1 {
                    let (_, rem) = ctx.decompose_euclid(&v, &v, d_bound.divisible_by)?;
                    ctx.assertions.push(format!("(= {} 0)", rem));
                }
            }
        }
        for s_name in &contract.scalar_order {
            if let Some(sb) = contract.scalar_bindings.get(s_name) {
                let s_expr = parse_contract_expr(&sb.expr)?;
                let inferred = ctx.infer_bounds(&s_expr);
                let sv = ctx.declare_var(s_name);
                if let Some((slo, shi)) = inferred {
                    ctx.set_var_bounds_i128(s_name, slo, shi);
                }
                let lowered = ctx.lower_sym(&s_expr)?;
                ctx.assertions.push(format!("(= {} {})", sv, lowered));
                if !matches!(&s_expr, SymExpr::Var(vn) if vn == s_name) {
                    ctx.scalar_exprs.insert(s_name.clone(), s_expr);
                }
                if ctx.declared_vars.contains(&lowered) {
                    ctx.term_alias.insert(sv, lowered);
                }
            }
        }
        Ok(ctx)
    }

    pub fn declare_var(&mut self, name: &str) -> String {
        self.allowed_symbols.insert(name.to_string());
        self.declared_vars.insert(name.to_string());
        name.to_string()
    }

    pub fn set_var_bounds_i128(&mut self, name: &str, lo: i128, hi: i128) {
        self.allowed_symbols.insert(name.to_string());
        self.var_bounds.insert(name.to_string(), (lo, hi));
    }

    pub fn set_var_bounds(&mut self, name: &str, lo: i64, hi: i64) {
        self.set_var_bounds_i128(name, i128::from(lo), i128::from(hi));
    }

    pub fn fresh_var(&mut self, prefix: &str) -> String {
        self.fresh_counter += 1;
        let name = format!("__{}_{}", prefix, self.fresh_counter);
        self.allowed_symbols.insert(name.clone());
        self.declared_vars.insert(name.clone());
        name
    }

    pub fn decompose_euclid(
        &mut self,
        smt_term: &str,
        key_repr: &str,
        divisor: i64,
    ) -> Result<(String, String), String> {
        if divisor <= 0 {
            return Err(format!("Non-positive Euclidean divisor {}", divisor));
        }
        let key = (key_repr.to_string(), divisor);
        if let Some(pair) = self.euclid_cache.get(&key) {
            return Ok(pair.clone());
        }
        let q = self.fresh_var(&format!("q_{}", divisor));
        let r = self.fresh_var(&format!("r_{}", divisor));
        self.assertions.push(format!(
            "(= {} (+ (* {} {}) {}))",
            smt_term,
            smt_int(divisor),
            q,
            r
        ));
        self.assertions.push(format!("(>= {} 0)", r));
        self.assertions
            .push(format!("(< {} {})", r, smt_int(divisor)));
        self.euclid_cache.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    pub fn decompose_sym_euclid(
        &mut self,
        num_e: &SymExpr,
        den_e: &SymExpr,
    ) -> Result<(String, String), String> {
        if let SymExpr::Const(d) = den_e {
            let ns = self.lower_sym(num_e)?;
            return self.decompose_euclid(&ns, &format!("{:?}", num_e), *d);
        }
        let key = (format!("{:?}", num_e), format!("{:?}", den_e));
        if let Some(pair) = self.sym_euclid_cache.get(&key) {
            return Ok(pair.clone());
        }
        let num_s = self.lower_sym(num_e)?;
        let den_s = self.lower_sym(den_e)?;
        let (n_lo, n_hi) = self.infer_bounds(num_e).ok_or_else(|| {
            format!("Unbounded numerator in symbolic division: {:?}", num_e)
        })?;
        let q = self.fresh_var("sym_q");
        let r = self.fresh_var("sym_r");
        let q_lo = if n_lo >= 0 { 0 } else { n_lo.min(-n_hi) };
        let q_hi = n_hi.abs().max(n_lo.abs());
        self.set_var_bounds_i128(&q, q_lo, q_hi);
        let q_expr = SymExpr::Var(q.clone());
        let prod_s = self.mccormick_product(&q_expr, den_e, &q, &den_s)?;
        self.assertions.push(format!("(>= {} 1)", den_s));
        self.assertions
            .push(format!("(= {} (+ {} {}))", num_s, prod_s, r));
        self.assertions.push(format!("(>= {} 0)", r));
        self.assertions.push(format!("(< {} {})", r, den_s));
        self.assertions
            .push(format!("(>= {} {})", q, smt_i128(q_lo)));
        self.assertions
            .push(format!("(<= {} {})", q, smt_i128(q_hi)));
        self.sym_euclid_cache.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    pub fn infer_bounds(&self, expr: &SymExpr) -> Option<(i128, i128)> {
        match expr {
            SymExpr::Const(v) => {
                let cv = i128::from(*v);
                Some((cv, cv))
            }
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    return Some((0, i128::from(i32::MAX)));
                }
                if let Some(bv) = self.var_bounds.get(n).copied() {
                    return Some(bv);
                }
                if let Some(se) = self.scalar_exprs.get(n) {
                    return self.infer_bounds(se);
                }
                None
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.infer_bounds(inner),
            SymExpr::Add(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                Some((bl.0.checked_add(br.0)?, bl.1.checked_add(br.1)?))
            }
            SymExpr::Sub(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                Some((bl.0.checked_sub(br.1)?, bl.1.checked_sub(br.0)?))
            }
            SymExpr::Mul(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                let c0 = bl.0.checked_mul(br.0)?;
                let c1 = bl.0.checked_mul(br.1)?;
                let c2 = bl.1.checked_mul(br.0)?;
                let c3 = bl.1.checked_mul(br.1)?;
                let lo = c0.min(c1).min(c2).min(c3);
                let hi = c0.max(c1).max(c2).max(c3);
                Some((lo, hi))
            }
            SymExpr::FloorDiv(n, d) if *d > 0 => {
                let bn = self.infer_bounds(n)?;
                let dv = i128::from(*d);
                Some((bn.0.div_euclid(dv), bn.1.div_euclid(dv)))
            }
            SymExpr::CeilDiv(n, d) if *d > 0 => {
                let bn = self.infer_bounds(n)?;
                let dv = i128::from(*d);
                Some((
                    bn.0.checked_add(dv - 1)?.div_euclid(dv),
                    bn.1.checked_add(dv - 1)?.div_euclid(dv),
                ))
            }
            SymExpr::Mod(_, d) if *d > 0 => Some((0, i128::from(*d) - 1)),
            SymExpr::SymDiv(n, d) => {
                let bn = self.infer_bounds(n)?;
                let bd = self.infer_bounds(d)?;
                if bd.1 <= 0 {
                    return None;
                }
                let d_min = bd.0.max(1);
                let d_max = bd.1.max(1);
                let c0 = bn.0.div_euclid(d_min);
                let c1 = bn.0.div_euclid(d_max);
                let c2 = bn.1.div_euclid(d_min);
                let c3 = bn.1.div_euclid(d_max);
                Some((c0.min(c1).min(c2).min(c3), c0.max(c1).max(c2).max(c3)))
            }
            SymExpr::SymMod(_, d) => {
                let bd = self.infer_bounds(d)?;
                if bd.1 <= 0 {
                    None
                } else {
                    Some((0, (bd.1 - 1).max(0)))
                }
            }
            SymExpr::AlignUp(e, a) if *a > 0 => {
                let bn = self.infer_bounds(e)?;
                let av = i128::from(*a);
                let lo_a = bn.0.checked_add(av - 1)?.div_euclid(av).checked_mul(av)?;
                let hi_a = bn.1.checked_add(av - 1)?.div_euclid(av).checked_mul(av)?;
                Some((lo_a, hi_a))
            }
            SymExpr::Ite {
                then_val, else_val, ..
            } => {
                let bt = self.infer_bounds(then_val)?;
                let be = self.infer_bounds(else_val)?;
                Some((bt.0.min(be.0), bt.1.max(be.1)))
            }
            SymExpr::UninterpretedLoad { tensor, .. } => {
                if let Some(tb) = self.contract.tensors.get(tensor) {
                    if let Some(dom) = tb.index_domain.as_ref() {
                        let min_e = parse_contract_expr(&dom.min_expr).ok()?;
                        let max_e = parse_contract_expr(&dom.max_exclusive_dim).ok()?;
                        let bmin = self.infer_bounds(&min_e)?;
                        let bmax = self.infer_bounds(&max_e)?;
                        return Some((bmin.0, bmax.1.checked_sub(1)?));
                    }
                }
                Some((i128::from(i32::MIN), i128::from(i32::MAX)))
            }
            SymExpr::BitAnd(l, r) => {
                let bl = self.infer_bounds(l);
                let br = self.infer_bounds(r);
                match (bl, br) {
                    (Some((llo, lhi)), Some((rlo, rhi))) if llo >= 0 && rlo >= 0 => {
                        Some((0, lhi.min(rhi)))
                    }
                    (_, Some((rlo, rhi))) if rlo >= 0 => Some((0, rhi)),
                    (Some((llo, lhi)), _) if llo >= 0 => Some((0, lhi)),
                    _ => None,
                }
            }
            SymExpr::BitOr(l, r) => {
                let (llo, lhi) = self.infer_bounds(l)?;
                let (rlo, rhi) = self.infer_bounds(r)?;
                if llo >= 0 && rlo >= 0 {
                    let max_v = lhi.max(rhi) as u128;
                    let p2_cap = if max_v == 0 {
                        0i128
                    } else {
                        let p2 = (max_v + 1).next_power_of_two();
                        if p2 > 0 && p2 <= (i128::MAX as u128) {
                            (p2 - 1) as i128
                        } else {
                            lhi.saturating_add(rhi)
                        }
                    };
                    Some((llo.max(rlo), p2_cap.min(lhi.saturating_add(rhi))))
                } else {
                    None
                }
            }
            SymExpr::BitXor(l, r) => {
                let (llo, lhi) = self.infer_bounds(l)?;
                let (rlo, rhi) = self.infer_bounds(r)?;
                if llo >= 0 && rlo >= 0 {
                    let max_v = lhi.max(rhi) as u128;
                    let p2_cap = if max_v == 0 {
                        0i128
                    } else {
                        let p2 = (max_v + 1).next_power_of_two();
                        if p2 > 0 && p2 <= (i128::MAX as u128) {
                            (p2 - 1) as i128
                        } else {
                            lhi.saturating_add(rhi)
                        }
                    };
                    Some((0, p2_cap.min(lhi.saturating_add(rhi))))
                } else {
                    None
                }
            }
            SymExpr::BitShl(l, r) => {
                let (llo, lhi) = self.infer_bounds(l)?;
                let (rlo, rhi) = self.infer_bounds(r)?;
                if llo >= 0 && (0..=30).contains(&rlo) && (0..=30).contains(&rhi) {
                    Some((llo.checked_shl(rlo as u32)?, lhi.checked_shl(rhi as u32)?))
                } else {
                    None
                }
            }
            SymExpr::BitShr(l, r) => {
                let (llo, lhi) = self.infer_bounds(l)?;
                let (rlo, rhi) = self.infer_bounds(r)?;
                if llo >= 0 && (0..=62).contains(&rlo) && (0..=62).contains(&rhi) {
                    Some((llo >> (rhi as u32), lhi >> (rlo as u32)))
                } else if llo >= 0 && rlo >= 0 {
                    Some((0, lhi))
                } else {
                    None
                }
            }
            SymExpr::UnknownVal(_) => None,
            _ => None,
        }
    }

    pub fn known_pow2_align(&self, expr: &SymExpr) -> i64 {
        const MAX_P2: u32 = 20;
        match expr {
            SymExpr::Const(v) => {
                if *v == 0 {
                    1i64 << MAX_P2
                } else {
                    1i64 << v.unsigned_abs().trailing_zeros().min(MAX_P2)
                }
            }
            SymExpr::Var(n) => {
                if let Some(db) = self.contract.dims.get(n) {
                    if db.divisible_by > 1 {
                        return 1i64 << db.divisible_by.unsigned_abs().trailing_zeros().min(MAX_P2);
                    }
                }
                if let Some(se) = self.scalar_exprs.get(n) {
                    return self.known_pow2_align(se);
                }
                if let Some((lo, hi)) = self.var_bounds.get(n).copied() {
                    if lo == hi {
                        if lo == 0 {
                            return 1i64 << MAX_P2;
                        }
                        return 1i64 << lo.unsigned_abs().trailing_zeros().min(MAX_P2);
                    }
                }
                1
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.known_pow2_align(inner),
            SymExpr::Add(l, r)
            | SymExpr::Sub(l, r)
            | SymExpr::BitOr(l, r)
            | SymExpr::BitXor(l, r) => self.known_pow2_align(l).min(self.known_pow2_align(r)),
            SymExpr::BitAnd(l, r) => self.known_pow2_align(l).max(self.known_pow2_align(r)),
            SymExpr::Mul(l, r) => {
                let al = self.known_pow2_align(l).trailing_zeros();
                let ar = self.known_pow2_align(r).trailing_zeros();
                1i64 << (al + ar).min(MAX_P2)
            }
            SymExpr::BitShl(l, r) => {
                if let Some((rlo, _)) = self.infer_bounds(r) {
                    if rlo >= 0 {
                        let base_tz = self.known_pow2_align(l).trailing_zeros();
                        let sh = (rlo.min(i128::from(MAX_P2))) as u32;
                        return 1i64 << (base_tz + sh).min(MAX_P2);
                    }
                }
                1
            }
            SymExpr::BitShr(l, r) => {
                if let Some((rlo, rhi)) = self.infer_bounds(r) {
                    if rlo >= 0 && rhi <= i128::from(MAX_P2) {
                        let base_tz = self.known_pow2_align(l).trailing_zeros();
                        let sh = rhi as u32;
                        return 1i64 << base_tz.saturating_sub(sh);
                    }
                }
                1
            }
            SymExpr::FloorDiv(n, d) if *d > 0 && (*d as u64).is_power_of_two() => {
                let base_tz = self.known_pow2_align(n).trailing_zeros();
                let d_tz = d.unsigned_abs().trailing_zeros();
                1i64 << base_tz.saturating_sub(d_tz)
            }
            SymExpr::Mod(n, d) if *d > 0 => {
                let base_tz = self.known_pow2_align(n).trailing_zeros();
                let d_tz = d.unsigned_abs().trailing_zeros().min(MAX_P2);
                1i64 << base_tz.min(d_tz)
            }
            SymExpr::AlignUp(_, a) if *a > 0 => {
                1i64 << a.unsigned_abs().trailing_zeros().min(MAX_P2)
            }
            SymExpr::Ite {
                then_val, else_val, ..
            } => self
                .known_pow2_align(then_val)
                .min(self.known_pow2_align(else_val)),
            _ => 1,
        }
    }

    pub fn possible_nonzero_bits(&self, expr: &SymExpr) -> Option<u64> {
        let (lo, hi) = self.infer_bounds(expr)?;
        if lo < 0 {
            return None;
        }
        let range_mask = if hi == 0 {
            0u64
        } else if hi < (1i128 << 62) {
            (((hi as u64) + 1).next_power_of_two()) - 1
        } else {
            !0u64
        };
        let tz = self.known_pow2_align(expr).trailing_zeros().min(63);
        let align_mask = (!0u64).checked_shl(tz).map_or(0, |v| v);
        let base_mask = range_mask & align_mask;
        let structural = match expr.strip_narrow() {
            SymExpr::Const(v) if *v >= 0 => *v as u64,
            SymExpr::Var(n) => {
                if let Some(se) = self.scalar_exprs.get(n) {
                    self.possible_nonzero_bits(se).map_or(base_mask, |m| m)
                } else {
                    base_mask
                }
            }
            SymExpr::Add(a, b) => {
                match (self.possible_nonzero_bits(a), self.possible_nonzero_bits(b)) {
                    (Some(ma), Some(mb)) if (ma & mb) == 0 => ma | mb,
                    _ => base_mask,
                }
            }
            SymExpr::BitAnd(a, b) => {
                match (self.possible_nonzero_bits(a), self.possible_nonzero_bits(b)) {
                    (Some(ma), Some(mb)) => ma & mb,
                    (Some(m), None) | (None, Some(m)) => m & base_mask,
                    (None, None) => base_mask,
                }
            }
            SymExpr::BitOr(a, b) | SymExpr::BitXor(a, b) => {
                match (self.possible_nonzero_bits(a), self.possible_nonzero_bits(b)) {
                    (Some(ma), Some(mb)) => ma | mb,
                    _ => base_mask,
                }
            }
            SymExpr::Mul(a, b) => match (a.strip_narrow(), b.strip_narrow()) {
                (inner, SymExpr::Const(sc)) | (SymExpr::Const(sc), inner)
                    if *sc > 0 && (*sc as u64).is_power_of_two() =>
                {
                    let sh = sc.unsigned_abs().trailing_zeros().min(63);
                    match self.possible_nonzero_bits(inner) {
                        Some(mi) => mi.checked_shl(sh).map_or(0, |v| v),
                        None => base_mask,
                    }
                }
                _ => base_mask,
            },
            SymExpr::FloorDiv(n, d) if *d > 0 && (*d as u64).is_power_of_two() => {
                let sh = d.unsigned_abs().trailing_zeros().min(63);
                match self.possible_nonzero_bits(n) {
                    Some(mn) => mn >> sh,
                    None => base_mask,
                }
            }
            _ => base_mask,
        };
        Some(structural & base_mask)
    }

    fn decompose_bits(&mut self, term: &str, lo_bit: u32, hi_bit: u32) -> Vec<String> {
        let key = (term.to_string(), lo_bit, hi_bit);
        if let Some(existing) = self.bits_cache.get(&key) {
            return existing.clone();
        }
        let mut bits = Vec::with_capacity((hi_bit - lo_bit) as usize);
        let mut sum_terms = Vec::with_capacity((hi_bit - lo_bit) as usize);
        for k in lo_bit..hi_bit {
            let bv = self.fresh_var(&format!("bit_{}", k));
            self.set_var_bounds(&bv, 0, 1);
            self.assertions.push(format!("(>= {} 0)", bv));
            self.assertions.push(format!("(<= {} 1)", bv));
            let weight = 1i64 << k;
            if weight == 1 {
                sum_terms.push(bv.clone());
            } else {
                sum_terms.push(format!("(* {} {})", smt_int(weight), bv));
            }
            bits.push(bv);
        }
        let rhs_sum = if sum_terms.is_empty() {
            "0".to_string()
        } else if sum_terms.len() == 1 {
            sum_terms[0].clone()
        } else {
            format!("(+ {})", sum_terms.join(" "))
        };
        self.assertions.push(format!("(= {} {})", term, rhs_sum));
        self.bits_cache.insert(key, bits.clone());
        bits
    }

    fn try_lower_exact_bitwise(
        &mut self,
        kind: BitOpKind,
        l: &SymExpr,
        r: &SymExpr,
        ls: &str,
        rs: &str,
        cache_key: &str,
    ) -> Result<Option<String>, String> {
        let bl = self.infer_bounds(l);
        let br = self.infer_bounds(r);
        let (llo, lhi, rlo, rhi) = match (bl, br) {
            (Some((a0, a1)), Some((b0, b1))) if a0 >= 0 && b0 >= 0 => (a0, a1, b0, b1),
            _ => return Ok(None),
        };

        if lhi == 0 {
            let res = match kind {
                BitOpKind::And => "0".to_string(),
                BitOpKind::Or | BitOpKind::Xor => rs.to_string(),
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }
        if rhi == 0 {
            let res = match kind {
                BitOpKind::And => "0".to_string(),
                BitOpKind::Or | BitOpKind::Xor => ls.to_string(),
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }

        if let (Some(ml), Some(mr)) = (self.possible_nonzero_bits(l), self.possible_nonzero_bits(r)) {
            if (ml & mr) == 0 {
                let res = match kind {
                    BitOpKind::And => "0".to_string(),
                    BitOpKind::Or | BitOpKind::Xor => format!("(+ {} {})", ls, rs),
                    _ => return Ok(None),
                };
                return Ok(Some(res));
            }
        }

        let align_l = self.known_pow2_align(l);
        let align_r = self.known_pow2_align(r);
        if align_l >= 2 && rhi < i128::from(align_l) {
            let res = match kind {
                BitOpKind::And => "0".to_string(),
                BitOpKind::Or | BitOpKind::Xor => format!("(+ {} {})", ls, rs),
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }
        if align_r >= 2 && lhi < i128::from(align_r) {
            let res = match kind {
                BitOpKind::And => "0".to_string(),
                BitOpKind::Or | BitOpKind::Xor => format!("(+ {} {})", ls, rs),
                _ => return Ok(None),
            };
            return Ok(Some(res));
        }

        let (a_expr, b_expr, a_s, b_s, _alo, ahi, _blo, bhi) = if rhi <= lhi {
            (l, r, ls, rs, llo, lhi, rlo, rhi)
        } else {
            (r, l, rs, ls, rlo, rhi, llo, lhi)
        };

        if bhi >= (1i128 << 16) {
            return Ok(None);
        }
        let common_align = self.known_pow2_align(a_expr).min(self.known_pow2_align(b_expr));
        let lo_bit = common_align.trailing_zeros().min(15);
        let mut hi_bit = lo_bit + 1;
        while hi_bit <= 16 && (1i128 << hi_bit) <= bhi {
            hi_bit += 1;
        }
        if hi_bit > 16 || hi_bit - lo_bit > 12 {
            return Ok(None);
        }

        let tile = 1i64 << hi_bit;
        let c_a = self.canonicalize_factor(a_s);
        let c_b = self.canonicalize_factor(b_s);
        let (q_a, rem_a) = if ahi < i128::from(tile) {
            ("0".to_string(), c_a.clone())
        } else {
            self.decompose_euclid(&c_a, &format!("bw_euclid_{}_{}", hi_bit, c_a), tile)?
        };
        let a_bits = self.decompose_bits(&rem_a, lo_bit, hi_bit);
        let b_bits = self.decompose_bits(&c_b, lo_bit, hi_bit);

        let mut bit_terms = Vec::with_capacity((hi_bit - lo_bit) as usize + 1);
        if matches!(kind, BitOpKind::Or | BitOpKind::Xor) && q_a != "0" {
            bit_terms.push(format!("(* {} {})", smt_int(tile), q_a));
        }
        for idx in 0..a_bits.len() {
            let k = lo_bit + (idx as u32);
            let ab = &a_bits[idx];
            let bb = &b_bits[idx];
            let and_v = self.fresh_var("bw_and");
            self.set_var_bounds(&and_v, 0, 1);
            self.assertions.push(format!("(>= {} 0)", and_v));
            self.assertions.push(format!("(<= {} 1)", and_v));
            self.assertions.push(format!("(<= {} {})", and_v, ab));
            self.assertions.push(format!("(<= {} {})", and_v, bb));
            self.assertions
                .push(format!("(>= {} (- (+ {} {}) 1))", and_v, ab, bb));
            let bit_expr = match kind {
                BitOpKind::And => and_v,
                BitOpKind::Or => format!("(- (+ {} {}) {})", ab, bb, and_v),
                BitOpKind::Xor => format!("(- (+ {} {}) (* 2 {}))", ab, bb, and_v),
                _ => return Ok(None),
            };
            let weight = 1i64 << k;
            if weight == 1 {
                bit_terms.push(bit_expr);
            } else {
                bit_terms.push(format!("(* {} {})", smt_int(weight), bit_expr));
            }
        }
        let sum_s = if bit_terms.is_empty() {
            "0".to_string()
        } else if bit_terms.len() == 1 {
            bit_terms[0].clone()
        } else {
            format!("(+ {})", bit_terms.join(" "))
        };
        let v = self.fresh_var("bw_exact");
        let full_expr = match kind {
            BitOpKind::And => SymExpr::BitAnd(Box::new(l.clone()), Box::new(r.clone())),
            BitOpKind::Or => SymExpr::BitOr(Box::new(l.clone()), Box::new(r.clone())),
            BitOpKind::Xor => SymExpr::BitXor(Box::new(l.clone()), Box::new(r.clone())),
            _ => return Ok(None),
        };
        if let Some((lo, hi)) = self.infer_bounds(&full_expr) {
            self.set_var_bounds_i128(&v, lo, hi);
        }
        self.assertions.push(format!("(= {} {})", v, sum_s));
        self.term_alias.insert(cache_key.to_string(), v.clone());
        Ok(Some(v))
    }

    pub fn bind_exec_domain(
        &mut self,
        arch: &HardwareSpec,
        kernel: &AnalyzedKernel,
        active_loops: &[usize],
    ) -> Result<(), String> {
        let has_nd_grid = self.contract.has_nd_grid();
        let bdim_e = if has_nd_grid {
            SymExpr::Const(1)
        } else {
            parse_contract_expr(&self.contract.block_dim_expr)?
        };
        let bdim_bounds = self.infer_bounds(&bdim_e);
        let bdim_s = self.lower_sym(&bdim_e)?;
        let bid = self.declare_var("block_idx");
        if let Some((_, hi)) = bdim_bounds {
            self.set_var_bounds_i128("block_idx", 0, (hi - 1).max(0));
        }
        let tid = self.declare_var("tid");
        self.set_var_bounds("tid", 0, (self.contract.threads_per_block - 1).max(0));
        let sub_id = self.declare_var("sub_block_idx");
        self.set_var_bounds("sub_block_idx", 0, (arch.sub_cores_per_core - 1).max(0));

        self.assertions.push(format!("(>= {} 1)", bdim_s));
        self.assertions.push(format!("(>= {} 0)", bid));
        self.assertions.push(format!("(< {} {})", bid, bdim_s));
        self.assertions.push(format!("(>= {} 0)", tid));
        self.assertions.push(format!(
            "(< {} {})",
            tid,
            smt_int(self.contract.threads_per_block)
        ));
        self.assertions.push(format!("(>= {} 0)", sub_id));
        self.assertions.push(format!(
            "(< {} {})",
            sub_id,
            smt_int(arch.sub_cores_per_core.max(1))
        ));

        if has_nd_grid {
            let axes = [
                ("ctaid_x", Some(self.contract.grid_x_expr())),
                ("ctaid_y", self.contract.grid_y_expr()),
                ("ctaid_z", self.contract.grid_z_expr()),
            ];
            for (cvar, gopt) in axes {
                let ge = match gopt {
                    Some(gs) => parse_contract_expr(gs)?,
                    None => SymExpr::Const(1),
                };
                let g_bounds = self.infer_bounds(&ge);
                let cv = self.declare_var(cvar);
                if let Some((_, hi)) = g_bounds {
                    self.set_var_bounds_i128(cvar, 0, (hi - 1).max(0));
                }
                let gs = self.lower_sym(&ge)?;
                self.assertions.push(format!("(>= {} 1)", gs));
                self.assertions.push(format!("(>= {} 0)", cv));
                self.assertions.push(format!("(< {} {})", cv, gs));
            }
        }

        for &lp_idx in active_loops {
            if let Some(lp) = kernel.loops.get(lp_idx) {
                let t_bounds = self.infer_bounds(&lp.trip_count);
                let iv = self.declare_var(&lp.iv_name);
                if let Some((_, hi)) = t_bounds {
                    self.set_var_bounds_i128(&lp.iv_name, 0, (hi - 1).max(0));
                }
                let trip_s = self.lower_sym(&lp.trip_count)?;
                self.assertions.push(format!("(>= {} 0)", iv));
                self.assertions.push(format!("(< {} {})", iv, trip_s));
            }
        }
        Ok(())
    }

    fn canonicalize_factor(&mut self, smt_term: &str) -> String {
        let mut cur = smt_term.to_string();
        for _ in 0..4 {
            if let Some(mapped) = self.term_alias.get(&cur) {
                cur = mapped.clone();
            } else {
                break;
            }
        }
        if cur.starts_with('(') {
            let alias = self.fresh_var("lin_fac");
            self.assertions.push(format!("(= {} {})", alias, cur));
            self.term_alias.insert(cur, alias.clone());
            return alias;
        }
        cur
    }

    fn mccormick_product(
        &mut self,
        lhs_e: &SymExpr,
        rhs_e: &SymExpr,
        lhs_s: &str,
        rhs_s: &str,
    ) -> Result<String, String> {
        let c_lhs = self.canonicalize_factor(lhs_s);
        let c_rhs = self.canonicalize_factor(rhs_s);
        let key = (c_lhs.clone(), c_rhs.clone());
        let rev_key = (c_rhs.clone(), c_lhs.clone());
        if let Some(p) = self.prod_cache.get(&key) {
            return Ok(p.clone());
        }
        if let Some(p) = self.prod_cache.get(&rev_key) {
            return Ok(p.clone());
        }
        let (x_lo, x_hi) = self.infer_bounds(lhs_e).ok_or_else(|| {
            format!("Unbounded symbolic product: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let (y_lo, y_hi) = self.infer_bounds(rhs_e).ok_or_else(|| {
            format!("Unbounded symbolic product: {:?} * {:?}", lhs_e, rhs_e)
        })?;

        let p = self.fresh_var("mccormick_prod");
        let p_xlo_ylo = x_lo.checked_mul(y_lo).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xhi_yhi = x_hi.checked_mul(y_hi).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xhi_ylo = x_hi.checked_mul(y_lo).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xlo_yhi = x_lo.checked_mul(y_hi).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;

        let p_lo = p_xlo_ylo
            .min(p_xhi_yhi)
            .min(p_xhi_ylo)
            .min(p_xlo_yhi);
        let p_hi = p_xlo_ylo
            .max(p_xhi_yhi)
            .max(p_xhi_ylo)
            .max(p_xlo_yhi);
        self.set_var_bounds_i128(&p, p_lo, p_hi);
        self.assertions
            .push(format!("(>= {} {})", p, smt_i128(p_lo)));
        self.assertions
            .push(format!("(<= {} {})", p, smt_i128(p_hi)));

        self.assertions.push(format!(
            "(>= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_lo),
            c_rhs,
            smt_i128(y_lo),
            c_lhs,
            smt_i128(p_xlo_ylo)
        ));
        self.assertions.push(format!(
            "(>= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_hi),
            c_rhs,
            smt_i128(y_hi),
            c_lhs,
            smt_i128(p_xhi_yhi)
        ));
        self.assertions.push(format!(
            "(<= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_hi),
            c_rhs,
            smt_i128(y_lo),
            c_lhs,
            smt_i128(p_xhi_ylo)
        ));
        self.assertions.push(format!(
            "(<= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_lo),
            c_rhs,
            smt_i128(y_hi),
            c_lhs,
            smt_i128(p_xlo_yhi)
        ));

        self.bilinear_obligations
            .push((p.clone(), c_lhs, c_rhs));
        self.prod_cache.insert(key, p.clone());
        Ok(p)
    }

    pub fn lower_sym(&mut self, expr: &SymExpr) -> Result<String, String> {
        match expr {
            SymExpr::Const(v) => Ok(smt_int(*v)),
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    let had_bounds = self.var_bounds.contains_key(n);
                    let v = self.declare_var(n);
                    if !had_bounds {
                        let i32_max = i128::from(i32::MAX);
                        self.set_var_bounds_i128(n, 0, i32_max);
                        self.assertions.push(format!("(>= {} 0)", v));
                        self.assertions.push(format!("(<= {} {})", v, smt_i128(i32_max)));
                    }
                    return Ok(v);
                }
                if let Some(se) = self.scalar_exprs.get(n).cloned() {
                    return self.lower_sym(&se);
                }
                if !self.allowed_symbols.contains(n) {
                    return Err(format!(
                        "Unbound symbolic identifier '{}' outside closed contract environment",
                        n
                    ));
                }
                Ok(self.declare_var(n))
            }
            SymExpr::Add(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                Ok(format!("(+ {} {})", ls, rs))
            }
            SymExpr::Sub(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                Ok(format!("(- {} {})", ls, rs))
            }
            SymExpr::Mul(l, r) => {
                let ul = match l.as_ref() {
                    SymExpr::Var(vn) => self.scalar_exprs.get(vn).cloned().map(Box::new),
                    _ => None,
                };
                let ur = match r.as_ref() {
                    SymExpr::Var(vn) => self.scalar_exprs.get(vn).cloned().map(Box::new),
                    _ => None,
                };
                if ul.is_some() || ur.is_some() {
                    let nl = match ul {
                        Some(v) => v,
                        None => l.clone(),
                    };
                    let nr = match ur {
                        Some(v) => v,
                        None => r.clone(),
                    };
                    return self.lower_sym(&SymExpr::Mul(nl, nr));
                }
                if let SymExpr::Const(c) = **l {
                    let rs = self.lower_sym(r)?;
                    return Ok(format!("(* {} {})", smt_int(c), rs));
                }
                if let SymExpr::Const(c) = **r {
                    let ls = self.lower_sym(l)?;
                    return Ok(format!("(* {} {})", smt_int(c), ls));
                }
                if let SymExpr::Mul(ref il, ref ir) = **l {
                    if let SymExpr::Const(c) = **ir {
                        let rest = self.lower_sym(&SymExpr::Mul(il.clone(), r.clone()))?;
                        return Ok(format!("(* {} {})", smt_int(c), rest));
                    }
                    if il != ir && ir == r {
                        return self.lower_sym(&SymExpr::Mul(
                            il.clone(),
                            Box::new(SymExpr::Mul(ir.clone(), r.clone())),
                        ));
                    }
                }
                if let SymExpr::Mul(ref il, ref ir) = **r {
                    if let SymExpr::Const(c) = **ir {
                        let rest = self.lower_sym(&SymExpr::Mul(l.clone(), il.clone()))?;
                        return Ok(format!("(* {} {})", smt_int(c), rest));
                    }
                }
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                self.mccormick_product(l, r, &ls, &rs)
            }
            SymExpr::FloorDiv(n, d) => {
                if *d > 0 {
                    if let Some((lo, hi)) = self.infer_bounds(n) {
                        if lo >= 0 && hi < i128::from(*d) {
                            return Ok("0".to_string());
                        }
                        if lo == hi {
                            return Ok(smt_i128(lo.div_euclid(i128::from(*d))));
                        }
                    }
                }
                let ns = self.lower_sym(n)?;
                let (q, _) = self.decompose_euclid(&ns, &ns, *d)?;
                Ok(q)
            }
            SymExpr::Mod(n, d) => {
                if *d > 0 {
                    if (*d as u64).is_power_of_two() && self.known_pow2_align(n) >= *d {
                        return Ok("0".to_string());
                    }
                    if let SymExpr::Var(vn) = n.strip_narrow() {
                        if self
                            .contract
                            .dims
                            .get(vn)
                            .is_some_and(|db| db.divisible_by > 1 && db.divisible_by % *d == 0)
                        {
                            return Ok("0".to_string());
                        }
                    }
                    if let Some((lo, hi)) = self.infer_bounds(n) {
                        if lo >= 0 && hi < i128::from(*d) {
                            return self.lower_sym(n);
                        }
                        if lo == hi {
                            return Ok(smt_i128(lo.rem_euclid(i128::from(*d))));
                        }
                    }
                }
                let ns = self.lower_sym(n)?;
                let (_, r) = self.decompose_euclid(&ns, &ns, *d)?;
                Ok(r)
            }
            SymExpr::SymDiv(n, d) => {
                let (q, _) = self.decompose_sym_euclid(n, d)?;
                Ok(q)
            }
            SymExpr::SymMod(n, d) => {
                let (_, r) = self.decompose_sym_euclid(n, d)?;
                Ok(r)
            }
            SymExpr::CeilDiv(n, d) => {
                let ns = self.lower_sym(n)?;
                let (q, r) = self.decompose_euclid(&ns, &ns, *d)?;
                Ok(format!("(ite (= {} 0) {} (+ {} 1))", r, q, q))
            }
            SymExpr::AlignUp(e, a) => {
                if *a <= 1 {
                    return self.lower_sym(e);
                }
                let es = self.lower_sym(e)?;
                let (q, r) = self.decompose_euclid(&es, &es, *a)?;
                Ok(format!(
                    "(ite (= {} 0) (* {} {}) (* {} (+ {} 1)))",
                    r,
                    smt_int(*a),
                    q,
                    smt_int(*a),
                    q
                ))
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.lower_sym(inner),
            SymExpr::UninterpretedLoad { tensor, index } => {
                let u_key = (tensor.clone(), format!("{:?}", index));
                if let Some(cached) = self.uninterp_cache.get(&u_key) {
                    return Ok(cached.clone());
                }
                let sym_v = self.fresh_var(&format!("load_{}", tensor));
                if let Some(dom) = self
                    .contract
                    .tensors
                    .get(tensor)
                    .and_then(|tb| tb.index_domain.as_ref())
                {
                    let min_e = parse_contract_expr(&dom.min_expr)?;
                    let max_e = parse_contract_expr(&dom.max_exclusive_dim)?;
                    if let (Some((lo, _)), Some((_, hi))) =
                        (self.infer_bounds(&min_e), self.infer_bounds(&max_e))
                    {
                        self.set_var_bounds_i128(&sym_v, lo, hi.saturating_sub(1));
                    }
                    let min_s = self.lower_sym(&min_e)?;
                    let max_s = self.lower_sym(&max_e)?;
                    self.assertions.push(format!("(>= {} {})", sym_v, min_s));
                    self.assertions.push(format!("(< {} {})", sym_v, max_s));
                } else {
                    let lo = i128::from(i32::MIN);
                    let hi = i128::from(i32::MAX);
                    self.set_var_bounds_i128(&sym_v, lo, hi);
                    self.assertions
                        .push(format!("(>= {} {})", sym_v, smt_i128(lo)));
                    self.assertions
                        .push(format!("(<= {} {})", sym_v, smt_i128(hi)));
                    if !self.unconstrained_load_tensors.contains(tensor) {
                        self.unconstrained_load_tensors.push(tensor.clone());
                    }
                }
                self.uninterp_cache.insert(u_key, sym_v.clone());
                Ok(sym_v)
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cs = self.lower_bool(cond)?;
                let ts = self.lower_sym(then_val)?;
                let es = self.lower_sym(else_val)?;
                let ite_term = format!("(ite {} {} {})", cs, ts, es);
                if let Some(cached_v) = self.term_alias.get(&ite_term) {
                    return Ok(cached_v.clone());
                }
                let v_ite = self.fresh_var("ite");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v_ite, lo, hi);
                }
                self.assertions.push(format!("(= {} {})", v_ite, ite_term));
                self.term_alias.insert(ite_term, v_ite.clone());
                Ok(v_ite)
            }
            SymExpr::BitAnd(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                let key = format!("(bitand {} {})", ls, rs);
                if let Some(cached) = self.term_alias.get(&key) {
                    return Ok(cached.clone());
                }
                if let Some(exact_v) =
                    self.try_lower_exact_bitwise(BitOpKind::And, l, r, &ls, &rs, &key)?
                {
                    return Ok(exact_v);
                }
                let v = self.fresh_var("bit_and");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v, lo, hi);
                    self.assertions.push(format!("(>= {} {})", v, smt_i128(lo)));
                    self.assertions.push(format!("(<= {} {})", v, smt_i128(hi)));
                }
                self.assertions
                    .push(format!("(=> (or (= {} 0) (= {} 0)) (= {} 0))", ls, rs, v));
                self.assertions
                    .push(format!("(=> (= {} {}) (= {} {}))", ls, rs, v, ls));
                self.assertions
                    .push(format!("(=> (>= {} 0) (and (>= {} 0) (<= {} {})))", ls, v, v, ls));
                self.assertions
                    .push(format!("(=> (>= {} 0) (and (>= {} 0) (<= {} {})))", rs, v, v, rs));
                let c_l = self.canonicalize_factor(&ls);
                let c_r = self.canonicalize_factor(&rs);
                self.bitwise_obligations.push(BitwiseObligation {
                    kind: BitOpKind::And,
                    out_var: v.clone(),
                    lhs_var: c_l,
                    rhs_var: c_r,
                });
                self.term_alias.insert(key, v.clone());
                Ok(v)
            }
            SymExpr::BitOr(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                let key = format!("(bitor {} {})", ls, rs);
                if let Some(cached) = self.term_alias.get(&key) {
                    return Ok(cached.clone());
                }
                if let Some(exact_v) =
                    self.try_lower_exact_bitwise(BitOpKind::Or, l, r, &ls, &rs, &key)?
                {
                    return Ok(exact_v);
                }
                let v = self.fresh_var("bit_or");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v, lo, hi);
                    self.assertions.push(format!("(>= {} {})", v, smt_i128(lo)));
                    self.assertions.push(format!("(<= {} {})", v, smt_i128(hi)));
                }
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", rs, v, ls));
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", ls, v, rs));
                self.assertions.push(format!(
                    "(=> (and (>= {} 0) (>= {} 0)) (and (>= {} {}) (>= {} {}) (<= {} (+ {} {}))))",
                    ls, rs, v, ls, v, rs, v, ls, rs
                ));
                let c_l = self.canonicalize_factor(&ls);
                let c_r = self.canonicalize_factor(&rs);
                self.bitwise_obligations.push(BitwiseObligation {
                    kind: BitOpKind::Or,
                    out_var: v.clone(),
                    lhs_var: c_l,
                    rhs_var: c_r,
                });
                self.term_alias.insert(key, v.clone());
                Ok(v)
            }
            SymExpr::BitXor(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                let key = format!("(bitxor {} {})", ls, rs);
                if let Some(cached) = self.term_alias.get(&key) {
                    return Ok(cached.clone());
                }
                if let Some(exact_v) =
                    self.try_lower_exact_bitwise(BitOpKind::Xor, l, r, &ls, &rs, &key)?
                {
                    return Ok(exact_v);
                }
                let v = self.fresh_var("bit_xor");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v, lo, hi);
                    self.assertions.push(format!("(>= {} {})", v, smt_i128(lo)));
                    self.assertions.push(format!("(<= {} {})", v, smt_i128(hi)));
                }
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", rs, v, ls));
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", ls, v, rs));
                self.assertions
                    .push(format!("(=> (= {} {}) (= {} 0))", ls, rs, v));
                self.assertions.push(format!(
                    "(=> (and (>= {} 0) (>= {} 0)) (and (>= {} 0) (<= {} (+ {} {}))))",
                    ls, rs, v, v, ls, rs
                ));
                if let (Some((llo, _)), Some((rlo, rhi))) =
                    (self.infer_bounds(l), self.infer_bounds(r))
                {
                    if llo >= 0 && rlo >= 0 && rhi < 65536 {
                        let tile = ((rhi as u64) + 1).next_power_of_two() as i64;
                        if tile >= 2 {
                            let (ql, _) =
                                self.decompose_euclid(&ls, &format!("xor_l_{}", ls), tile)?;
                            let (qv, _) =
                                self.decompose_euclid(&v, &format!("xor_v_{}", v), tile)?;
                            self.assertions.push(format!("(= {} {})", qv, ql));
                        }
                    }
                }
                let c_l = self.canonicalize_factor(&ls);
                let c_r = self.canonicalize_factor(&rs);
                self.xor_obligations
                    .push((v.clone(), c_l.clone(), c_r.clone()));
                self.bitwise_obligations.push(BitwiseObligation {
                    kind: BitOpKind::Xor,
                    out_var: v.clone(),
                    lhs_var: c_l,
                    rhs_var: c_r,
                });
                self.term_alias.insert(key, v.clone());
                Ok(v)
            }
            SymExpr::BitShl(l, r) => {
                let ls = self.lower_sym(l)?;
                if let SymExpr::Const(sh) = **r {
                    if sh == 0 {
                        return Ok(ls);
                    }
                    if (1..=30).contains(&sh) {
                        return Ok(format!("(* {} {})", smt_int(1i64 << sh), ls));
                    }
                }
                let rs = self.lower_sym(r)?;
                let key = format!("(bitshl {} {})", ls, rs);
                if let Some(cached) = self.term_alias.get(&key) {
                    return Ok(cached.clone());
                }
                let v = self.fresh_var("bit_shl");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v, lo, hi);
                    self.assertions.push(format!("(>= {} {})", v, smt_i128(lo)));
                    self.assertions.push(format!("(<= {} {})", v, smt_i128(hi)));
                }
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", rs, v, ls));
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} 0))", ls, v));
                for sh in 1..=12 {
                    self.assertions.push(format!(
                        "(=> (= {} {}) (= {} (* {} {})))",
                        rs,
                        sh,
                        v,
                        1i64 << sh,
                        ls
                    ));
                }
                self.assertions.push(format!(
                    "(=> (and (>= {} 0) (>= {} 0)) (>= {} {}))",
                    ls, rs, v, ls
                ));
                let exact_covered = self
                    .infer_bounds(r)
                    .is_some_and(|(rlo, rhi)| rlo >= 0 && rhi <= 12);
                if !exact_covered {
                    let c_l = self.canonicalize_factor(&ls);
                    let c_r = self.canonicalize_factor(&rs);
                    self.bitwise_obligations.push(BitwiseObligation {
                        kind: BitOpKind::Shl,
                        out_var: v.clone(),
                        lhs_var: c_l,
                        rhs_var: c_r,
                    });
                }
                self.term_alias.insert(key, v.clone());
                Ok(v)
            }
            SymExpr::BitShr(l, r) => {
                let ls = self.lower_sym(l)?;
                let l_nonneg = self.infer_bounds(l).is_some_and(|(llo, _)| llo >= 0);
                if let SymExpr::Const(sh) = **r {
                    if sh == 0 {
                        return Ok(ls);
                    }
                    if l_nonneg && (1..=30).contains(&sh) {
                        let (q, _) = self.decompose_euclid(&ls, &ls, 1i64 << sh)?;
                        return Ok(q);
                    }
                }
                let rs = self.lower_sym(r)?;
                let key = format!("(bitshr {} {})", ls, rs);
                if let Some(cached) = self.term_alias.get(&key) {
                    return Ok(cached.clone());
                }
                let v = self.fresh_var("bit_shr");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v, lo, hi);
                    self.assertions.push(format!("(>= {} {})", v, smt_i128(lo)));
                    self.assertions.push(format!("(<= {} {})", v, smt_i128(hi)));
                }
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} {}))", rs, v, ls));
                self.assertions
                    .push(format!("(=> (= {} 0) (= {} 0))", ls, v));
                self.assertions.push(format!(
                    "(=> (and (>= {} 0) (>= {} 0)) (and (>= {} 0) (<= {} {})))",
                    ls, rs, v, v, ls
                ));
                let mut exact_covered = false;
                if l_nonneg {
                    if let Some((rlo, rhi)) = self.infer_bounds(r) {
                        if rlo >= 0 && rhi <= 12 {
                            for sh in (rlo.max(1) as u32)..=(rhi as u32) {
                                let (q_sh, _) = self.decompose_euclid(
                                    &ls,
                                    &format!("shr_euclid_{}_{}", sh, ls),
                                    1i64 << sh,
                                )?;
                                self.assertions
                                    .push(format!("(=> (= {} {}) (= {} {}))", rs, sh, v, q_sh));
                            }
                            exact_covered = true;
                        }
                    }
                }
                if !exact_covered {
                    let c_l = self.canonicalize_factor(&ls);
                    let c_r = self.canonicalize_factor(&rs);
                    self.bitwise_obligations.push(BitwiseObligation {
                        kind: BitOpKind::Shr,
                        out_var: v.clone(),
                        lhs_var: c_l,
                        rhs_var: c_r,
                    });
                }
                self.term_alias.insert(key, v.clone());
                Ok(v)
            }
            SymExpr::UnknownVal(_) => {
                Err(format!("Non-lowerable expression in SMT context: {:?}", expr))
            }
        }
    }

    pub fn lower_bool(&mut self, bexpr: &BoolExpr) -> Result<String, String> {
        match bexpr {
            BoolExpr::Lit(true) => Ok("true".to_string()),
            BoolExpr::Lit(false) => Ok("false".to_string()),
            BoolExpr::Not(a) => Ok(format!("(not {})", self.lower_bool(a)?)),
            BoolExpr::And(l, r) => Ok(format!(
                "(and {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Or(l, r) => Ok(format!(
                "(or {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Xor(l, r) => Ok(format!(
                "(xor {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Cmp { op, lhs, rhs } => {
                let ls = self.lower_sym(lhs)?;
                let rs = self.lower_sym(rhs)?;
                if *op == CmpOp::Ne {
                    Ok(format!("(not (= {} {}))", ls, rs))
                } else {
                    Ok(format!("({} {} {})", op.as_smt(), ls, rs))
                }
            }
            BoolExpr::Var(v) | BoolExpr::UnknownPred(v) => {
                Err(format!("Unresolved predicate '{}' in SMT context", v))
            }
        }
    }

    fn build_assertions_smt2(
        &self,
        extra_assertions: &[String],
        include_exact_products: bool,
    ) -> String {
        let mut s = String::new();
        for v in &self.declared_vars {
            s.push_str(&format!("(declare-const {} Int)\n", v));
        }
        for a in &self.assertions {
            s.push_str(&format!("(assert {})\n", a));
        }
        for ea in extra_assertions {
            s.push_str(&format!("(assert {})\n", ea));
        }
        for i in 0..self.xor_obligations.len() {
            for j in (i + 1)..self.xor_obligations.len() {
                let (v1, a1, b1) = &self.xor_obligations[i];
                let (v2, a2, b2) = &self.xor_obligations[j];
                s.push_str(&format!(
                    "(assert (=> (and (= {} {}) (= {} {})) (= {} {})))\n",
                    a1, a2, b1, b2, v1, v2
                ));
                s.push_str(&format!(
                    "(assert (=> (and (= {} {}) (not (= {} {}))) (not (= {} {}))))\n",
                    b1, b2, a1, a2, v1, v2
                ));
                s.push_str(&format!(
                    "(assert (=> (and (= {} {}) (not (= {} {}))) (not (= {} {}))))\n",
                    a1, a2, b1, b2, v1, v2
                ));
            }
        }
        if include_exact_products {
            for (p, x, y) in &self.bilinear_obligations {
                s.push_str(&format!("(assert (= {} (* {} {})))\n", p, x, y));
            }
        } else {
            for (p, x, y) in &self.bilinear_obligations {
                s.push_str(&format!("(assert (=> (= {} 0) (= {} 0)))\n", x, p));
                s.push_str(&format!("(assert (=> (= {} 0) (= {} 0)))\n", y, p));
                s.push_str(&format!("(assert (=> (= {} 1) (= {} {})))\n", x, p, y));
                s.push_str(&format!("(assert (=> (= {} 1) (= {} {})))\n", y, p, x));
                s.push_str(&format!(
                    "(assert (=> (and (>= {} 1) (>= {} 1)) (and (>= {} {}) (>= {} {}))))\n",
                    x, y, p, x, p, y
                ));
            }
            for i in 0..self.bilinear_obligations.len() {
                for j in (i + 1)..self.bilinear_obligations.len() {
                    let (p1, a1, b1) = &self.bilinear_obligations[i];
                    let (p2, a2, b2) = &self.bilinear_obligations[j];
                    let shared = if b1 == b2 {
                        Some((b1.as_str(), a1.as_str(), a2.as_str()))
                    } else if a1 == a2 {
                        Some((a1.as_str(), b1.as_str(), b2.as_str()))
                    } else if a1 == b2 {
                        Some((a1.as_str(), b1.as_str(), a2.as_str()))
                    } else if b1 == a2 {
                        Some((b1.as_str(), a1.as_str(), b2.as_str()))
                    } else {
                        None
                    };
                    if let Some((yf, x1, x2)) = shared {
                        s.push_str(&format!("(assert (=> (= {} {}) (= {} {})))\n", x1, x2, p1, p2));
                        s.push_str(&format!(
                            "(assert (=> (and (>= {} 1) (>= (- {} {}) 1)) (>= (- {} {}) {})))\n",
                            yf, x1, x2, p1, p2, yf
                        ));
                        s.push_str(&format!(
                            "(assert (=> (and (>= {} 1) (>= (- {} {}) 1)) (>= (- {} {}) {})))\n",
                            yf, x2, x1, p2, p1, yf
                        ));
                    }
                }
            }
        }
        s
    }

    fn format_certificate_chunk(logic: Option<&str>, timeout_ms: u32, body: &str) -> String {
        let mut s = String::new();
        s.push_str("(reset)\n");
        s.push_str("(set-option :produce-models true)\n");
        s.push_str(&format!("(set-option :timeout {})\n", timeout_ms));
        if let Some(lg) = logic {
            s.push_str(&format!("(set-logic {})\n", lg));
        }
        s.push_str(body);
        s.push_str("(check-sat)\n");
        s
    }

    pub fn check_sat(
        &self,
        z3: &mut Z3Process,
        extra_assertions: &[String],
        witness_vars: &[&str],
    ) -> Result<SatOutcome, String> {
        let mut query_vars: Vec<String> = self.contract.dim_order.clone();
        for &wv in witness_vars {
            if self.declared_vars.contains(wv) && !query_vars.iter().any(|x| x == wv) {
                query_vars.push(wv.to_string());
            }
        }
        for (_, u_var) in &self.uninterp_cache {
            if !query_vars.contains(u_var) {
                query_vars.push(u_var.clone());
            }
        }
        let mut eval_vars = query_vars.clone();
        for (p, x, y) in &self.bilinear_obligations {
            for term in &[p, x, y] {
                if self.declared_vars.contains(*term) && !eval_vars.contains(*term) {
                    eval_vars.push((*term).clone());
                }
            }
        }

        let (lia_timeout_ms, nia_timeout_ms): (u32, u64) =
            if z3.has_refutation || z3.timeout_strikes >= 2 {
                (150, 80)
            } else if z3.timeout_strikes == 1 {
                (300, 150)
            } else {
                (950, 500)
            };

        let lia_body = self.build_assertions_smt2(extra_assertions, false);
        let saved_transcript_len = z3.transcript.len();
        if z3.record_transcript {
            z3.transcript.push(Self::format_certificate_chunk(
                Some("QF_LIA"),
                lia_timeout_ms,
                &lia_body,
            ));
        }

        let lia_solver = match Solver::new_for_logic(&z3.ctx, "QF_LIA") {
            Some(s) => s,
            None => Solver::new(&z3.ctx),
        };
        let mut lia_params = Params::new(&z3.ctx);
        lia_params.set_u32("timeout", lia_timeout_ms);
        lia_solver.set_params(&lia_params);
        lia_solver.from_string(lia_body);

        let mut lia_model_opt: Option<z3::Model<'_>> = None;
        for _cegar_step in 0..=16 {
            match lia_solver.check() {
                SatResult::Unsat => return Ok(SatOutcome::Unsat),
                SatResult::Unknown => {
                    z3.timeout_strikes += 1;
                    let reason = match lia_solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    return Ok(SatOutcome::Unknown(format!("Z3 returned unknown ({})", reason)));
                }
                SatResult::Sat => {}
            }
            let cand_model = lia_solver
                .get_model()
                .ok_or_else(|| "Missing Z3 model on SAT outcome".to_string())?;
            let mut refinements = Vec::new();
            let mut unevaluatable = false;
            for bo in &self.bitwise_obligations {
                match (
                    eval_model_i128(&cand_model, &z3.ctx, &bo.out_var),
                    eval_model_i128(&cand_model, &z3.ctx, &bo.lhs_var),
                    eval_model_i128(&cand_model, &z3.ctx, &bo.rhs_var),
                ) {
                    (Some(ov), Some(lv), Some(rv)) => match eval_exact_bitop(bo.kind, lv, rv) {
                        Some(exact_v) => {
                            if ov != exact_v {
                                refinements.push(format!(
                                    "(assert (=> (and (= {} {}) (= {} {})) (= {} {})))\n",
                                    bo.lhs_var,
                                    smt_i128(lv),
                                    bo.rhs_var,
                                    smt_i128(rv),
                                    bo.out_var,
                                    smt_i128(exact_v)
                                ));
                            }
                        }
                        None => {
                            unevaluatable = true;
                            break;
                        }
                    },
                    _ => {
                        unevaluatable = true;
                        break;
                    }
                }
            }
            if unevaluatable {
                z3.timeout_strikes += 1;
                return Ok(SatOutcome::Unknown(
                    "Bitwise abstraction model exceeded evaluable integer domain".to_string(),
                ));
            }
            if refinements.is_empty() {
                lia_model_opt = Some(cand_model);
                break;
            }
            for r_smt in &refinements {
                lia_solver.from_string(r_smt.clone());
            }
        }
        let lia_model = match lia_model_opt {
            Some(m) => m,
            None => {
                z3.timeout_strikes += 1;
                return Ok(SatOutcome::Unknown(
                    "Bitwise abstraction inconclusive after CEGAR refinement".to_string(),
                ));
            }
        };

        let extract_vals = |model: &z3::Model<'_>| -> BTreeMap<String, i64> {
            let mut out = BTreeMap::new();
            for v_name in &eval_vars {
                let ast = Int::new_const(&z3.ctx, v_name.as_str());
                if let Some(iv) = model.eval(&ast, true).and_then(|e| e.as_i64()) {
                    out.insert(v_name.clone(), iv);
                }
            }
            out
        };

        let raw_vals = extract_vals(&lia_model);
        let mut bilinear_exact = true;
        for (p, x, y) in &self.bilinear_obligations {
            let pv = eval_model_i128(&lia_model, &z3.ctx, p);
            let xv = eval_model_i128(&lia_model, &z3.ctx, x);
            let yv = eval_model_i128(&lia_model, &z3.ctx, y);
            let xyv = match (xv, yv) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
            if pv.is_none() || pv != xyv {
                bilinear_exact = false;
                break;
            }
        }

        let final_vals = if bilinear_exact {
            raw_vals
        } else {
            z3.transcript.truncate(saved_transcript_len);
            let nia_body = self.build_assertions_smt2(extra_assertions, true);
            if z3.record_transcript {
                z3.transcript.push(Self::format_certificate_chunk(
                    None,
                    nia_timeout_ms as u32,
                    &nia_body,
                ));
            }

            let mut candidate_dim_pins: Vec<Vec<(String, i64)>> = Vec::new();
            if !self.contract.dim_order.is_empty() {
                let mut lia_dim_pin = Vec::new();
                for d in &self.contract.dim_order {
                    if let Some(&dv) = raw_vals.get(d) {
                        lia_dim_pin.push((d.clone(), dv));
                    }
                }
                if lia_dim_pin.len() == self.contract.dim_order.len() {
                    candidate_dim_pins.push(lia_dim_pin);
                }
                let mut max_dim_pin = Vec::new();
                for d in &self.contract.dim_order {
                    if let Some(db) = self.contract.dims.get(d) {
                        let div = db.divisible_by.max(1);
                        let aligned_max = if div <= 1 {
                            db.max_val
                        } else {
                            let q = db.max_val.div_euclid(div);
                            (q * div).max(db.min_val)
                        };
                        if aligned_max >= db.min_val && aligned_max <= db.max_val {
                            max_dim_pin.push((d.clone(), aligned_max));
                        }
                    }
                }
                if max_dim_pin.len() == self.contract.dim_order.len()
                    && !candidate_dim_pins.contains(&max_dim_pin)
                {
                    candidate_dim_pins.push(max_dim_pin);
                }
            }

            let extract_vals_on_ctx = |model: &z3::Model<'_>, c_ctx: &Context| -> BTreeMap<String, i64> {
                let mut out = BTreeMap::new();
                for v_name in &eval_vars {
                    let ast = Int::new_const(c_ctx, v_name.as_str());
                    if let Some(iv) = model.eval(&ast, true).and_then(|e| e.as_i64()) {
                        out.insert(v_name.clone(), iv);
                    }
                }
                out
            };

            let run_bounded_nia = |extra_pins: &[(String, i64)], timeout_ms: u64| -> Result<Option<SatOutcome>, String> {
                let mut nia_cfg = Config::new();
                nia_cfg.set_model_generation(true);
                nia_cfg.set_timeout_msec(timeout_ms);
                let nia_ctx = Context::new(&nia_cfg);
                let nia_solver = Solver::new(&nia_ctx);
                let mut full_smt = nia_body.clone();
                for (dn, dv) in extra_pins {
                    full_smt.push_str(&format!("(assert (= {} {}))\n", dn, smt_int(*dv)));
                }
                nia_solver.from_string(full_smt);
                for _cegar_step in 0..=16 {
                    match nia_solver.check() {
                        SatResult::Unsat => return Ok(Some(SatOutcome::Unsat)),
                        SatResult::Unknown => {
                            let reason = match nia_solver.get_reason_unknown() {
                                Some(r) => r,
                                None => "unknown".to_string(),
                            };
                            return Ok(Some(SatOutcome::Unknown(format!(
                                "Z3 QF_NIA returned unknown ({})",
                                reason
                            ))));
                        }
                        SatResult::Sat => {}
                    }
                    let cand_model = nia_solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 QF_NIA model on SAT outcome".to_string())?;
                    let mut refinements = Vec::new();
                    let mut unevaluatable = false;
                    for bo in &self.bitwise_obligations {
                        match (
                            eval_model_i128(&cand_model, &nia_ctx, &bo.out_var),
                            eval_model_i128(&cand_model, &nia_ctx, &bo.lhs_var),
                            eval_model_i128(&cand_model, &nia_ctx, &bo.rhs_var),
                        ) {
                            (Some(ov), Some(lv), Some(rv)) => {
                                match eval_exact_bitop(bo.kind, lv, rv) {
                                    Some(exact_v) => {
                                        if ov != exact_v {
                                            refinements.push(format!(
                                                "(assert (=> (and (= {} {}) (= {} {})) (= {} {})))\n",
                                                bo.lhs_var,
                                                smt_i128(lv),
                                                bo.rhs_var,
                                                smt_i128(rv),
                                                bo.out_var,
                                                smt_i128(exact_v)
                                            ));
                                        }
                                    }
                                    None => {
                                        unevaluatable = true;
                                        break;
                                    }
                                }
                            }
                            _ => {
                                unevaluatable = true;
                                break;
                            }
                        }
                    }
                    if unevaluatable {
                        return Ok(None);
                    }
                    if refinements.is_empty() {
                        return Ok(Some(SatOutcome::Sat(extract_vals_on_ctx(
                            &cand_model,
                            &nia_ctx,
                        ))));
                    }
                    for r_smt in &refinements {
                        nia_solver.from_string(r_smt.clone());
                    }
                }
                Ok(None)
            };

            let mut pinned_sat: Option<BTreeMap<String, i64>> = None;
            if !z3.has_refutation && z3.timeout_strikes < 2 {
                for pin_set in &candidate_dim_pins {
                    if let Some(SatOutcome::Sat(vals)) = run_bounded_nia(pin_set, 60)? {
                        pinned_sat = Some(vals);
                        break;
                    }
                }
            }
            match pinned_sat {
                Some(vals) => vals,
                None => match run_bounded_nia(&[], nia_timeout_ms)? {
                    Some(SatOutcome::Unsat) => return Ok(SatOutcome::Unsat),
                    Some(SatOutcome::Unknown(msg)) => {
                        z3.timeout_strikes += 1;
                        return Ok(SatOutcome::Unknown(msg));
                    }
                    Some(SatOutcome::Sat(vals)) => vals,
                    None => {
                        z3.timeout_strikes += 1;
                        return Ok(SatOutcome::Unknown(
                            "QF_NIA bitwise abstraction inconclusive after CEGAR refinement"
                                .to_string(),
                        ));
                    }
                },
            }
        };

        if let Some(t_unconstrained) = self.unconstrained_load_tensors.first() {
            return Ok(SatOutcome::Unknown(format!(
                "Missing index_domain contract on indirect tensor '{}'",
                t_unconstrained
            )));
        }

        let mut witness = BTreeMap::new();
        for d in &self.contract.dim_order {
            if let Some(&v) = final_vals.get(d) {
                witness.insert(d.clone(), v);
            }
        }
        for &wv in witness_vars {
            if let Some(&v) = final_vals.get(wv) {
                witness.insert(wv.to_string(), v);
            }
        }
        for ((t_name, _), u_var) in &self.uninterp_cache {
            if let Some(&v) = final_vals.get(u_var) {
                witness.insert(format!("load({})", t_name), v);
            }
        }
        Ok(SatOutcome::Sat(witness))
    }

    pub fn minimize_dims(
        &self,
        _z3: &mut Z3Process,
        extra_assertions: &[String],
    ) -> Result<Option<BTreeMap<String, i64>>, String> {
        if self.contract.dim_order.is_empty() {
            return Ok(None);
        }
        let mut cfg = Config::new();
        cfg.set_model_generation(true);
        cfg.set_timeout_msec(1500);
        let opt_ctx = Context::new(&cfg);
        let opt = Optimize::new(&opt_ctx);
        let body = self.build_assertions_smt2(extra_assertions, true);
        opt.from_string(body);

        let dim_asts: Vec<Int<'_>> = self
            .contract
            .dim_order
            .iter()
            .map(|d| Int::new_const(&opt_ctx, d.as_str()))
            .collect();
        let dim_refs: Vec<&Int<'_>> = dim_asts.iter().collect();
        let sum_ast = Int::add(&opt_ctx, &dim_refs);
        opt.minimize(&sum_ast);

        if opt.check(&[]) != SatResult::Sat {
            return Ok(None);
        }
        let model = match opt.get_model() {
            Some(m) => m,
            None => return Ok(None),
        };
        let mut sol = BTreeMap::new();
        for (d_name, d_ast) in self.contract.dim_order.iter().zip(dim_asts.iter()) {
            match model.eval(d_ast, true).and_then(|e| e.as_i64()) {
                Some(v) => {
                    sol.insert(d_name.clone(), v);
                }
                None => return Ok(None),
            }
        }
        Ok(Some(sol))
    }
}
