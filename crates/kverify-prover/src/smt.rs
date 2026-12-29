use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, collect_sym_vars, parse_contract_expr, BoolExpr,
    CmpOp, SymExpr,
};
use kverify_middle::model::AnalyzedKernel;
use z3::ast::{Ast, Bool, Int, BV};
use z3::{Config, Context, Optimize, Params, SatResult, Solver};

const BV_SAFE_LO: i128 = -(1i128 << 61);
const BV_SAFE_HI: i128 = (1i128 << 61) - 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SatOutcome {
    Unsat,
    Sat(BTreeMap<String, i64>),
    Unknown(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeOutcome {
    Unsat,
    Sat {
        witness: BTreeMap<String, i64>,
        probed: i64,
    },
    Unknown(String),
}

pub struct BatchObligation<M> {
    pub guard: BoolExpr,
    pub violation: BoolExpr,
    pub witness_vars: Vec<String>,
    pub probe_exprs: Vec<(String, SymExpr)>,
    pub meta: M,
}

pub enum BatchOutcome<M> {
    AllUnsat,
    Hit {
        meta: M,
        witness: BTreeMap<String, i64>,
        probes: BTreeMap<String, i64>,
    },
    Unknown(String),
}

pub struct Z3Process {
    pub ctx: Context,
    pub transcript: Vec<String>,
    pub record_transcript: bool,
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
        })
    }
}

pub fn f32_bits_to_smt2(bits: u32) -> String {
    let sign = (bits >> 31) & 1;
    let exp = (bits >> 23) & 0xff;
    let sig = bits & 0x007f_ffff;
    format!("(fp #b{} #x{:02x} #b{:023b})", sign, exp, sig)
}

fn format_solver_certificate(solver: &Solver<'_>) -> String {
    let dumped = solver.to_string();
    let mut block = String::from("(reset)\n");
    block.push_str(&dumped);
    if !block.ends_with('\n') {
        block.push('\n');
    }
    if !dumped.contains("(check-sat)") {
        block.push_str("(check-sat)\n");
    }
    block
}

fn parse_z3_int_i128(raw: &str) -> Option<i128> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix("(- ").and_then(|s| s.strip_suffix(')')) {
        let mag = inner.trim().parse::<i128>().ok()?;
        return mag.checked_neg();
    }
    t.parse::<i128>().ok()
}

fn int_from_i128<'ctx>(ctx: &'ctx Context, val: i128) -> Result<Int<'ctx>, String> {
    if val >= i128::from(i64::MIN) && val <= i128::from(i64::MAX) {
        return Ok(Int::from_i64(ctx, val as i64));
    }
    if val >= 0 && val <= i128::from(u64::MAX) {
        return Ok(Int::from_u64(ctx, val as u64));
    }
    if val < 0 {
        let mag = val
            .checked_neg()
            .ok_or_else(|| "i128 negation overflow in SMT numeral".to_string())?;
        let pos = Int::from_str(ctx, &mag.to_string())
            .ok_or_else(|| format!("Invalid Z3 integer numeral '{}'", mag))?;
        Ok(pos.unary_minus())
    } else {
        Int::from_str(ctx, &val.to_string())
            .ok_or_else(|| format!("Invalid Z3 integer numeral '{}'", val))
    }
}

fn eval_int_ast_i128<'ctx>(model: &z3::Model<'ctx>, ast: &Int<'ctx>) -> Option<i128> {
    let val_ast = model.eval(ast, true)?;
    if let Some(iv) = val_ast.as_i64() {
        return Some(i128::from(iv));
    }
    if let Some(uv) = val_ast.as_u64() {
        return Some(i128::from(uv));
    }
    parse_z3_int_i128(&val_ast.to_string())
}

fn eval_int_ast_i64<'ctx>(model: &z3::Model<'ctx>, ast: &Int<'ctx>) -> Option<i64> {
    let v = eval_int_ast_i128(model, ast)?;
    i64::try_from(v).ok()
}

fn eval_bv_ast_i64<'ctx>(model: &z3::Model<'ctx>, ast: &BV<'ctx>) -> Option<i64> {
    let val_ast = model.eval(ast, true)?;
    if let Some(uv) = val_ast.as_u64() {
        return Some(uv as i64);
    }
    val_ast.as_i64()
}

pub struct SmtContext<'a> {
    pub contract: &'a KernelContract,
    pub allowed_symbols: BTreeSet<String>,
    pub var_bounds: BTreeMap<String, (i128, i128)>,
    scalar_exprs: BTreeMap<String, SymExpr>,
    dim_defaults: BTreeMap<String, i64>,
    dim_constraints: BTreeMap<String, Vec<BoolExpr>>,
    exec_constraints: Vec<BoolExpr>,
    domain_empty: bool,
    fresh_counter: usize,
}

impl<'a> SmtContext<'a> {
    pub fn new(contract: &'a KernelContract) -> Result<Self, String> {
        let mut ctx = Self {
            contract,
            allowed_symbols: BTreeSet::new(),
            var_bounds: BTreeMap::new(),
            scalar_exprs: BTreeMap::new(),
            dim_defaults: BTreeMap::new(),
            dim_constraints: BTreeMap::new(),
            exec_constraints: Vec::new(),
            domain_empty: false,
            fresh_counter: 0,
        };
        ctx.set_var_bounds("__dma_row", 0, 4096);
        ctx.set_var_bounds("__dma_row_1", 0, 4096);
        ctx.set_var_bounds("__dma_row_2", 0, 4096);

        for d_name in &contract.dim_order {
            if let Some(d_bound) = contract.dims.get(d_name) {
                ctx.declare_var(d_name);
                ctx.set_var_bounds_i128(
                    d_name,
                    i128::from(d_bound.min_val),
                    i128::from(d_bound.max_val),
                );
                let div = d_bound.divisible_by.max(1);
                let rem = d_bound.min_val.rem_euclid(div);
                let first_aligned = if rem == 0 {
                    Some(d_bound.min_val)
                } else {
                    d_bound.min_val.checked_add(div - rem)
                };
                match first_aligned {
                    Some(fa) if fa <= d_bound.max_val => {
                        ctx.dim_defaults.insert(d_name.clone(), fa);
                    }
                    _ => {
                        ctx.domain_empty = true;
                    }
                }
                let d_conjs = vec![
                    BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var(d_name.clone()),
                        SymExpr::Const(d_bound.min_val),
                    ),
                    BoolExpr::cmp(
                        CmpOp::Le,
                        SymExpr::Var(d_name.clone()),
                        SymExpr::Const(d_bound.max_val),
                    ),
                ];
                ctx.dim_constraints.insert(d_name.clone(), d_conjs);
            }
        }

        for s_name in &contract.scalar_order {
            if let Some(sb) = contract.scalar_bindings.get(s_name) {
                let s_expr = parse_contract_expr(&sb.expr)?;
                let inferred = ctx.infer_bounds(&s_expr);
                ctx.declare_var(s_name);
                if let Some((slo, shi)) = inferred {
                    ctx.set_var_bounds_i128(s_name, slo, shi);
                }
                if !matches!(&s_expr, SymExpr::Var(vn) if vn == s_name) {
                    ctx.scalar_exprs.insert(s_name.clone(), s_expr);
                }
            }
        }
        Ok(ctx)
    }

    pub fn declare_var(&mut self, name: &str) -> String {
        self.allowed_symbols.insert(name.to_string());
        name.to_string()
    }

    pub fn can_compile_sym(&self, expr: &SymExpr) -> bool {
        if expr.first_unknown().is_some() {
            return false;
        }
        let mut vars = BTreeSet::new();
        collect_sym_vars(expr, &mut vars);
        vars.iter().all(|v| self.allowed_symbols.contains(v))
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
        name
    }

    pub fn fresh_bounded_var(&mut self, prefix: &str, lo: i64, hi: i64) -> String {
        let name = self.fresh_var(prefix);
        self.set_var_bounds(&name, lo, hi);
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Ge,
            SymExpr::Var(name.clone()),
            SymExpr::Const(lo),
        ));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Le,
            SymExpr::Var(name.clone()),
            SymExpr::Const(hi),
        ));
        name
    }

    pub fn declare_bounded_var(&mut self, name: &str, lo: i64, hi: i64) -> String {
        let v = self.declare_var(name);
        self.set_var_bounds(name, lo, hi);
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Ge,
            SymExpr::Var(v.clone()),
            SymExpr::Const(lo),
        ));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Le,
            SymExpr::Var(v.clone()),
            SymExpr::Const(hi),
        ));
        v
    }

    pub fn add_constraint(&mut self, cond: BoolExpr) {
        match cond {
            BoolExpr::Lit(true) => {}
            BoolExpr::Lit(false) => {
                self.domain_empty = true;
                self.exec_constraints.push(BoolExpr::Lit(false));
            }
            other => self.exec_constraints.push(other),
        }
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
        let bid = self.declare_var("block_idx");
        if let Some((_, hi)) = bdim_bounds {
            self.set_var_bounds_i128("block_idx", 0, (hi - 1).max(0));
        }
        let max_tid = (self.contract.threads_per_block - 1).max(0);
        let tid = self.declare_var("tid");
        self.set_var_bounds("tid", 0, max_tid);

        let sub_cap = arch.sub_cores_per_core.max(1);
        let sub_id = self.declare_var("sub_block_idx");
        self.set_var_bounds("sub_block_idx", 0, (sub_cap - 1).max(0));

        self.add_constraint(BoolExpr::cmp(CmpOp::Ge, bdim_e.clone(), SymExpr::Const(1)));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Ge,
            SymExpr::Var(bid.clone()),
            SymExpr::Const(0),
        ));
        self.add_constraint(BoolExpr::cmp(CmpOp::Lt, SymExpr::Var(bid), bdim_e));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Ge,
            SymExpr::Var(tid.clone()),
            SymExpr::Const(0),
        ));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Lt,
            SymExpr::Var(tid),
            SymExpr::Const(self.contract.threads_per_block),
        ));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Ge,
            SymExpr::Var(sub_id.clone()),
            SymExpr::Const(0),
        ));
        self.add_constraint(BoolExpr::cmp(
            CmpOp::Lt,
            SymExpr::Var(sub_id),
            SymExpr::Const(sub_cap),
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
                self.add_constraint(BoolExpr::cmp(CmpOp::Ge, ge.clone(), SymExpr::Const(1)));
                self.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var(cv.clone()),
                    SymExpr::Const(0),
                ));
                self.add_constraint(BoolExpr::cmp(CmpOp::Lt, SymExpr::Var(cv), ge));
            }
        }

        for &lp_idx in active_loops {
            if let Some(lp) = kernel.loops.get(lp_idx) {
                let t_bounds = self.infer_bounds(&lp.trip_count);
                let iv = self.declare_var(&lp.iv_name);
                if let Some((_, hi)) = t_bounds {
                    self.set_var_bounds_i128(&lp.iv_name, 0, (hi - 1).max(0));
                }
                self.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var(iv.clone()),
                    SymExpr::Const(0),
                ));
                self.add_constraint(BoolExpr::cmp(
                    CmpOp::Lt,
                    SymExpr::Var(iv),
                    lp.trip_count.clone(),
                ));
            }
        }
        Ok(())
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
                    (Some((llo, lhi)), Some((rlo, rhi)))
                        if llo >= BV_SAFE_LO
                            && rlo >= BV_SAFE_LO
                            && lhi <= BV_SAFE_HI
                            && rhi <= BV_SAFE_HI =>
                    {
                        Some((BV_SAFE_LO, BV_SAFE_HI))
                    }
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
                } else if llo >= BV_SAFE_LO
                    && rlo >= BV_SAFE_LO
                    && lhi <= BV_SAFE_HI
                    && rhi <= BV_SAFE_HI
                {
                    Some((BV_SAFE_LO, BV_SAFE_HI))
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
                } else if llo >= BV_SAFE_LO
                    && rlo >= BV_SAFE_LO
                    && lhi <= BV_SAFE_HI
                    && rhi <= BV_SAFE_HI
                {
                    Some((BV_SAFE_LO, BV_SAFE_HI))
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

    pub fn eval_static_bool(&self, bexpr: &BoolExpr) -> Option<bool> {
        match bexpr {
            BoolExpr::Lit(v) => Some(*v),
            BoolExpr::Not(a) => self.eval_static_bool(a).map(|v| !v),
            BoolExpr::And(l, r) => {
                let lv = self.eval_static_bool(l);
                let rv = self.eval_static_bool(r);
                if lv == Some(false) || rv == Some(false) {
                    Some(false)
                } else if lv == Some(true) && rv == Some(true) {
                    Some(true)
                } else {
                    None
                }
            }
            BoolExpr::Or(l, r) => {
                let lv = self.eval_static_bool(l);
                let rv = self.eval_static_bool(r);
                if lv == Some(true) || rv == Some(true) {
                    Some(true)
                } else if lv == Some(false) && rv == Some(false) {
                    Some(false)
                } else {
                    None
                }
            }
            BoolExpr::Xor(l, r) => {
                let lv = self.eval_static_bool(l)?;
                let rv = self.eval_static_bool(r)?;
                Some(lv ^ rv)
            }
            BoolExpr::Cmp { op, lhs, rhs } => {
                if let (SymExpr::Mod(inner, d), SymExpr::Const(0))
                | (SymExpr::Const(0), SymExpr::Mod(inner, d)) =
                    (lhs.strip_narrow(), rhs.strip_narrow())
                {
                    if *d > 0 {
                        let divisible_by_dim =
                            match inner.strip_narrow() {
                                SymExpr::Var(vn) => self.contract.dims.get(vn).is_some_and(|db| {
                                    db.divisible_by > 1 && db.divisible_by % *d == 0
                                }),
                                _ => false,
                            };
                        let pow2_aligned =
                            (*d as u64).is_power_of_two() && self.known_pow2_align(inner) >= *d;
                        if divisible_by_dim || pow2_aligned {
                            return match op {
                                CmpOp::Eq | CmpOp::Le | CmpOp::Ge => Some(true),
                                CmpOp::Ne | CmpOp::Lt | CmpOp::Gt => Some(false),
                            };
                        }
                    }
                }
                let diff = cancel_affine_difference(lhs, rhs);
                let (d_lo, d_hi) = self.infer_bounds(&diff)?;
                match op {
                    CmpOp::Eq => {
                        if d_lo == 0 && d_hi == 0 {
                            Some(true)
                        } else if d_hi < 0 || d_lo > 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    CmpOp::Ne => {
                        if d_hi < 0 || d_lo > 0 {
                            Some(true)
                        } else if d_lo == 0 && d_hi == 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    CmpOp::Lt => {
                        if d_hi < 0 {
                            Some(true)
                        } else if d_lo >= 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    CmpOp::Le => {
                        if d_hi <= 0 {
                            Some(true)
                        } else if d_lo > 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    CmpOp::Gt => {
                        if d_lo > 0 {
                            Some(true)
                        } else if d_hi <= 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    CmpOp::Ge => {
                        if d_lo >= 0 {
                            Some(true)
                        } else if d_hi < 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                }
            }
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => None,
        }
    }

    pub fn footprints_provably_disjoint(
        &self,
        lo1: &SymExpr,
        hi1: &SymExpr,
        lo2: &SymExpr,
        hi2: &SymExpr,
    ) -> bool {
        if let (Some((_, max_hi1)), Some((min_lo2, _))) =
            (self.infer_bounds(hi1), self.infer_bounds(lo2))
        {
            if max_hi1 <= min_lo2 {
                return true;
            }
        }
        if let (Some((_, max_hi2)), Some((min_lo1, _))) =
            (self.infer_bounds(hi2), self.infer_bounds(lo1))
        {
            if max_hi2 <= min_lo1 {
                return true;
            }
        }
        if let Some((diff_lo, _)) = self.infer_bounds(&cancel_affine_difference(lo2, hi1)) {
            if diff_lo >= 0 {
                return true;
            }
        }
        if let Some((diff_lo, _)) = self.infer_bounds(&cancel_affine_difference(lo1, hi2)) {
            if diff_lo >= 0 {
                return true;
            }
        }
        false
    }

    fn find_unconstrained_sym(&self, expr: &SymExpr) -> Option<String> {
        match expr {
            SymExpr::Const(_) | SymExpr::UnknownVal(_) => None,
            SymExpr::Var(n) => self
                .scalar_exprs
                .get(n)
                .and_then(|se| self.find_unconstrained_sym(se)),
            SymExpr::NarrowCast { expr: inner, .. } => self.find_unconstrained_sym(inner),
            SymExpr::UninterpretedLoad { tensor, index } => {
                let has_dom = self
                    .contract
                    .tensors
                    .get(tensor)
                    .and_then(|tb| tb.index_domain.as_ref())
                    .is_some();
                if !has_dom {
                    Some(tensor.clone())
                } else {
                    self.find_unconstrained_sym(index)
                }
            }
            SymExpr::Add(l, r)
            | SymExpr::Sub(l, r)
            | SymExpr::Mul(l, r)
            | SymExpr::SymDiv(l, r)
            | SymExpr::SymMod(l, r)
            | SymExpr::BitAnd(l, r)
            | SymExpr::BitOr(l, r)
            | SymExpr::BitXor(l, r)
            | SymExpr::BitShl(l, r)
            | SymExpr::BitShr(l, r) => self
                .find_unconstrained_sym(l)
                .or_else(|| self.find_unconstrained_sym(r)),
            SymExpr::FloorDiv(n, _)
            | SymExpr::CeilDiv(n, _)
            | SymExpr::Mod(n, _)
            | SymExpr::AlignUp(n, _) => self.find_unconstrained_sym(n),
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => self
                .find_unconstrained_bool(cond)
                .or_else(|| self.find_unconstrained_sym(then_val))
                .or_else(|| self.find_unconstrained_sym(else_val)),
        }
    }

    fn find_unconstrained_bool(&self, bexpr: &BoolExpr) -> Option<String> {
        match bexpr {
            BoolExpr::Lit(_) | BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => None,
            BoolExpr::Not(a) => self.find_unconstrained_bool(a),
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => self
                .find_unconstrained_bool(l)
                .or_else(|| self.find_unconstrained_bool(r)),
            BoolExpr::Cmp { lhs, rhs, .. } => self
                .find_unconstrained_sym(lhs)
                .or_else(|| self.find_unconstrained_sym(rhs)),
        }
    }

    fn find_any_unconstrained_in_env(&self) -> Option<String> {
        for c in &self.exec_constraints {
            if let Some(t) = self.find_unconstrained_bool(c) {
                return Some(t);
            }
        }
        None
    }

    fn collect_expanded_sym_vars(&self, expr: &SymExpr, out: &mut BTreeSet<String>) {
        let mut raw = BTreeSet::new();
        collect_sym_vars(expr, &mut raw);
        let mut stack: Vec<String> = raw.into_iter().collect();
        while let Some(v) = stack.pop() {
            if out.insert(v.clone()) {
                if let Some(se) = self.scalar_exprs.get(&v) {
                    let mut sub = BTreeSet::new();
                    collect_sym_vars(se, &mut sub);
                    for sv in sub {
                        if !out.contains(&sv) {
                            stack.push(sv);
                        }
                    }
                }
            }
        }
    }

    fn collect_expanded_bool_vars(&self, bexpr: &BoolExpr, out: &mut BTreeSet<String>) {
        let mut raw = BTreeSet::new();
        collect_bool_vars(bexpr, &mut raw);
        let mut stack: Vec<String> = raw.into_iter().collect();
        while let Some(v) = stack.pop() {
            if out.insert(v.clone()) {
                if let Some(se) = self.scalar_exprs.get(&v) {
                    let mut sub = BTreeSet::new();
                    collect_sym_vars(se, &mut sub);
                    for sv in sub {
                        if !out.contains(&sv) {
                            stack.push(sv);
                        }
                    }
                }
            }
        }
    }

    fn build_active_base_constraints<M>(
        &self,
        chunk: &[&BatchObligation<M>],
        include_all_dims: bool,
    ) -> Vec<BoolExpr> {
        let mut used = BTreeSet::new();
        for ec in &self.exec_constraints {
            self.collect_expanded_bool_vars(ec, &mut used);
        }
        for ob in chunk {
            self.collect_expanded_bool_vars(&ob.guard, &mut used);
            self.collect_expanded_bool_vars(&ob.violation, &mut used);
            for (_, pe) in &ob.probe_exprs {
                self.collect_expanded_sym_vars(pe, &mut used);
            }
        }
        let mut out = Vec::new();
        for d_name in &self.contract.dim_order {
            if include_all_dims || used.contains(d_name) {
                if let Some(dcs) = self.dim_constraints.get(d_name) {
                    out.extend(dcs.iter().cloned());
                }
            }
        }
        out.extend(self.exec_constraints.iter().cloned());
        out
    }

    fn sym_bv64_profile(&self, expr: &SymExpr) -> (bool, bool) {
        let Some((lo, hi)) = self.infer_bounds(expr) else {
            return (false, false);
        };
        if lo < BV_SAFE_LO || hi > BV_SAFE_HI {
            return (false, false);
        }
        match expr {
            SymExpr::Const(_) => (false, true),
            SymExpr::Var(n) => {
                if let Some(se) = self.scalar_exprs.get(n) {
                    self.sym_bv64_profile(se)
                } else {
                    (
                        false,
                        self.allowed_symbols.contains(n) || n.starts_with("__f2i_"),
                    )
                }
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.sym_bv64_profile(inner),
            SymExpr::Add(l, r) | SymExpr::Sub(l, r) => {
                let (hl, okl) = self.sym_bv64_profile(l);
                let (hr, okr) = self.sym_bv64_profile(r);
                (hl || hr, okl && okr)
            }
            SymExpr::Mul(l, r) => {
                let (hl, okl) = self.sym_bv64_profile(l);
                let (hr, okr) = self.sym_bv64_profile(r);
                if !okl || !okr {
                    return (hl || hr, false);
                }
                let bl = self.infer_bounds(l);
                let br = self.infer_bounds(r);
                let small_factors = match (bl, br) {
                    (Some((l0, l1)), Some((r0, r1))) => {
                        l0 == l1
                            || r0 == r1
                            || ((l1 - l0) <= (1i128 << 16) && (r1 - r0) <= (1i128 << 16))
                    }
                    _ => false,
                };
                (hl || hr, small_factors)
            }
            SymExpr::FloorDiv(n, d)
            | SymExpr::CeilDiv(n, d)
            | SymExpr::Mod(n, d)
            | SymExpr::AlignUp(n, d) => {
                if *d <= 0 {
                    return (false, false);
                }
                let (hn, okn) = self.sym_bv64_profile(n);
                if !okn {
                    return (hn, false);
                }
                let ok_div = (*d as u64).is_power_of_two()
                    || self
                        .infer_bounds(n)
                        .is_some_and(|(n0, n1)| (n1 - n0) <= (1i128 << 32));
                (hn, ok_div)
            }
            SymExpr::SymDiv(n, d) | SymExpr::SymMod(n, d) => {
                let (hn, okn) = self.sym_bv64_profile(n);
                let (hd, okd) = self.sym_bv64_profile(d);
                if !okn || !okd {
                    return (hn || hd, false);
                }
                let ok_div = match (self.infer_bounds(n), self.infer_bounds(d)) {
                    (Some((n0, n1)), Some((d0, d1))) if d0 > 0 => {
                        (d0 == d1 && (n1 - n0) <= (1i128 << 32)) || (n1 - n0) <= (1i128 << 16)
                    }
                    _ => false,
                };
                (hn || hd, ok_div)
            }
            SymExpr::BitAnd(l, r)
            | SymExpr::BitOr(l, r)
            | SymExpr::BitXor(l, r)
            | SymExpr::BitShl(l, r)
            | SymExpr::BitShr(l, r) => {
                let (_, okl) = self.sym_bv64_profile(l);
                let (_, okr) = self.sym_bv64_profile(r);
                (true, okl && okr)
            }
            SymExpr::UninterpretedLoad { tensor, index } => {
                let (hi_idx, ok_idx) = self.sym_bv64_profile(index);
                if !ok_idx {
                    return (hi_idx, false);
                }
                if let Some(dom) = self
                    .contract
                    .tensors
                    .get(tensor)
                    .and_then(|tb| tb.index_domain.as_ref())
                {
                    let Ok(min_e) = parse_contract_expr(&dom.min_expr) else {
                        return (hi_idx, false);
                    };
                    let Ok(max_e) = parse_contract_expr(&dom.max_exclusive_dim) else {
                        return (hi_idx, false);
                    };
                    let (h1, o1) = self.sym_bv64_profile(&min_e);
                    let (h2, o2) = self.sym_bv64_profile(&max_e);
                    (hi_idx || h1 || h2, o1 && o2)
                } else {
                    (hi_idx, true)
                }
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let (hc, okc) = self.bool_bv64_profile(cond);
                let (ht, okt) = self.sym_bv64_profile(then_val);
                let (he, oke) = self.sym_bv64_profile(else_val);
                (hc || ht || he, okc && okt && oke)
            }
            SymExpr::UnknownVal(_) => (false, false),
        }
    }

    fn bool_bv64_profile(&self, bexpr: &BoolExpr) -> (bool, bool) {
        match bexpr {
            BoolExpr::Lit(_) => (false, true),
            BoolExpr::Not(a) => self.bool_bv64_profile(a),
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
                let (hl, okl) = self.bool_bv64_profile(l);
                let (hr, okr) = self.bool_bv64_profile(r);
                (hl || hr, okl && okr)
            }
            BoolExpr::Cmp { lhs, rhs, .. } => {
                let (hl, okl) = self.sym_bv64_profile(lhs);
                let (hr, okr) = self.sym_bv64_profile(rhs);
                (hl || hr, okl && okr)
            }
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => (false, false),
        }
    }

    fn obligation_uses_bv64<M>(&self, ob: &BatchObligation<M>) -> bool {
        let mut any_bw = false;
        for ec in &self.exec_constraints {
            let (h, ok) = self.bool_bv64_profile(ec);
            if !ok {
                return false;
            }
            any_bw = any_bw || h;
        }
        let (hg, okg) = self.bool_bv64_profile(&ob.guard);
        let (hv, okv) = self.bool_bv64_profile(&ob.violation);
        if !okg || !okv {
            return false;
        }
        any_bw = any_bw || hg || hv;
        for (_, pe) in &ob.probe_exprs {
            let (hp, okp) = self.sym_bv64_profile(pe);
            if !okp {
                return false;
            }
            any_bw = any_bw || hp;
        }
        if !any_bw {
            return false;
        }
        let mut used = BTreeSet::new();
        for ec in &self.exec_constraints {
            self.collect_expanded_bool_vars(ec, &mut used);
        }
        self.collect_expanded_bool_vars(&ob.guard, &mut used);
        self.collect_expanded_bool_vars(&ob.violation, &mut used);
        for d_name in &self.contract.dim_order {
            if used.contains(d_name) {
                if let Some(dcs) = self.dim_constraints.get(d_name) {
                    for dc in dcs {
                        let (_, okd) = self.bool_bv64_profile(dc);
                        if !okd {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    pub fn check_single(
        &self,
        z3: &mut Z3Process,
        guard: &BoolExpr,
        violation: &BoolExpr,
        witness_vars: &[&str],
    ) -> Result<SatOutcome, String> {
        let ob = BatchObligation {
            guard: guard.clone(),
            violation: violation.clone(),
            witness_vars: witness_vars.iter().map(|s| (*s).to_string()).collect(),
            probe_exprs: Vec::new(),
            meta: (),
        };
        match self.check_batch(z3, vec![ob])? {
            BatchOutcome::AllUnsat => Ok(SatOutcome::Unsat),
            BatchOutcome::Hit { witness, .. } => Ok(SatOutcome::Sat(witness)),
            BatchOutcome::Unknown(msg) => Ok(SatOutcome::Unknown(msg)),
        }
    }

    pub fn check_range_violation(
        &self,
        z3: &mut Z3Process,
        guard: &BoolExpr,
        lo_expr: &SymExpr,
        hi_expr: &SymExpr,
        min_v: i128,
        max_v: i128,
        witness_vars: &[&str],
        probe_expr: Option<&SymExpr>,
    ) -> Result<RangeOutcome, String> {
        if self.domain_empty && !z3.record_transcript {
            return Ok(RangeOutcome::Unsat);
        }
        if !z3.record_transcript {
            if self.eval_static_bool(guard) == Some(false) {
                return Ok(RangeOutcome::Unsat);
            }
            if let (Some((lo_b, _)), Some((_, hi_b))) =
                (self.infer_bounds(lo_expr), self.infer_bounds(hi_expr))
            {
                if lo_b >= min_v && hi_b <= max_v {
                    return Ok(RangeOutcome::Unsat);
                }
            }
        }

        if min_v >= i128::from(i64::MIN) && max_v <= i128::from(i64::MAX) {
            let viol = BoolExpr::or(
                BoolExpr::cmp(CmpOp::Lt, lo_expr.clone(), SymExpr::Const(min_v as i64)),
                BoolExpr::cmp(CmpOp::Gt, hi_expr.clone(), SymExpr::Const(max_v as i64)),
            );
            let mut probes = Vec::new();
            if let Some(pe) = probe_expr {
                probes.push(("__range_probe".to_string(), pe.clone()));
            }
            let ob = BatchObligation {
                guard: guard.clone(),
                violation: viol,
                witness_vars: witness_vars.iter().map(|s| (*s).to_string()).collect(),
                probe_exprs: probes,
                meta: (),
            };
            return match self.check_batch(z3, vec![ob])? {
                BatchOutcome::AllUnsat => Ok(RangeOutcome::Unsat),
                BatchOutcome::Hit {
                    witness, probes, ..
                } => {
                    let pv = probes.get("__range_probe").copied().map_or(0, |v| v);
                    Ok(RangeOutcome::Sat {
                        witness,
                        probed: pv,
                    })
                }
                BatchOutcome::Unknown(msg) => Ok(RangeOutcome::Unknown(msg)),
            };
        }

        let unconstrained = self
            .find_any_unconstrained_in_env()
            .or_else(|| self.find_unconstrained_bool(guard))
            .or_else(|| self.find_unconstrained_sym(lo_expr))
            .or_else(|| self.find_unconstrained_sym(hi_expr));

        let mut used = BTreeSet::new();
        for ec in &self.exec_constraints {
            self.collect_expanded_bool_vars(ec, &mut used);
        }
        self.collect_expanded_bool_vars(guard, &mut used);
        self.collect_expanded_sym_vars(lo_expr, &mut used);
        self.collect_expanded_sym_vars(hi_expr, &mut used);
        let mut base = Vec::new();
        for d_name in &self.contract.dim_order {
            if z3.record_transcript || used.contains(d_name) {
                if let Some(dcs) = self.dim_constraints.get(d_name) {
                    base.extend(dcs.iter().cloned());
                }
            }
        }
        base.extend(self.exec_constraints.iter().cloned());

        let record_tr = z3.record_transcript;
        let z3_ctx = &z3.ctx;
        let run_wide = |exact_products: bool,
                        timeout_ms: u32|
         -> Result<(Solver<'_>, IntCompiler<'_, '_>), String> {
            let mut comp = IntCompiler::new(z3_ctx, self, exact_products);
            for bc in &base {
                let ba = comp.compile_bool(bc)?;
                comp.aux_assertions.push(ba);
            }
            let g_ast = comp.compile_bool(guard)?;
            let lo_ast = comp.compile_sym(lo_expr)?;
            let hi_ast = comp.compile_sym(hi_expr)?;
            let min_ast = int_from_i128(z3_ctx, min_v)?;
            let max_ast = int_from_i128(z3_ctx, max_v)?;
            let viol_ast = Bool::or(z3_ctx, &[&lo_ast.lt(&min_ast), &hi_ast.gt(&max_ast)]);
            comp.aux_assertions.push(g_ast);
            comp.aux_assertions.push(viol_ast);
            comp.emit_shared_factor_axioms();

            let solver = if !exact_products && !comp.used_bv_bridge {
                match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                }
            } else {
                Solver::new(z3_ctx)
            };
            let mut params = Params::new(z3_ctx);
            params.set_u32("timeout", timeout_ms);
            solver.set_params(&params);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }
            Ok((solver, comp))
        };

        let mut cert_opt: Option<String> = None;
        let out = {
            let (lia_solver, mut lia_comp) = run_wide(false, 2500)?;
            match lia_solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some(format_solver_certificate(&lia_solver));
                    }
                    RangeOutcome::Unsat
                }
                SatResult::Unknown => {
                    let reason = match lia_solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    RangeOutcome::Unknown(format!("Z3 returned unknown ({})", reason))
                }
                SatResult::Sat => {
                    let model = lia_solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 model on SAT outcome".to_string())?;
                    if lia_comp.bilinear_is_exact(&model) {
                        if let Some(t_unc) = unconstrained {
                            RangeOutcome::Unknown(format!(
                                "Missing index_domain contract on indirect tensor '{}'",
                                t_unc
                            ))
                        } else {
                            let probed = match probe_expr {
                                Some(pe) => {
                                    let pa = lia_comp.compile_sym(pe)?;
                                    eval_int_ast_i64(&model, &pa).map_or(0, |v| v)
                                }
                                None => 0,
                            };
                            let witness = self.extract_int_witness(&model, &lia_comp, witness_vars);
                            RangeOutcome::Sat { witness, probed }
                        }
                    } else {
                        let (nia_solver, mut nia_comp) = run_wide(true, 600)?;
                        match nia_solver.check() {
                            SatResult::Unsat => {
                                if record_tr {
                                    cert_opt = Some(format_solver_certificate(&nia_solver));
                                }
                                RangeOutcome::Unsat
                            }
                            SatResult::Unknown => {
                                let reason = match nia_solver.get_reason_unknown() {
                                    Some(r) => r,
                                    None => "unknown".to_string(),
                                };
                                RangeOutcome::Unknown(format!(
                                    "Z3 QF_NIA returned unknown ({})",
                                    reason
                                ))
                            }
                            SatResult::Sat => {
                                if let Some(t_unc) = unconstrained {
                                    RangeOutcome::Unknown(format!(
                                        "Missing index_domain contract on indirect tensor '{}'",
                                        t_unc
                                    ))
                                } else {
                                    if record_tr {
                                        cert_opt = Some(format_solver_certificate(&nia_solver));
                                    }
                                    let nia_model = nia_solver.get_model().ok_or_else(|| {
                                        "Missing Z3 QF_NIA model on SAT outcome".to_string()
                                    })?;
                                    if record_tr {
                                        cert_opt = Some(format_solver_certificate(&lia_solver));
                                    }
                                    let probed = match probe_expr {
                                        Some(pe) => {
                                            let pa = nia_comp.compile_sym(pe)?;
                                            eval_int_ast_i64(&nia_model, &pa).map_or(0, |v| v)
                                        }
                                        None => 0,
                                    };
                                    let witness = self.extract_int_witness(
                                        &nia_model,
                                        &nia_comp,
                                        witness_vars,
                                    );
                                    RangeOutcome::Sat { witness, probed }
                                }
                            }
                        }
                    }
                }
            }
        };
        if let Some(c_str) = cert_opt {
            z3.transcript.push(c_str);
        }
        Ok(out)
    }

    pub fn check_batch<M>(
        &self,
        z3: &mut Z3Process,
        obligations: Vec<BatchObligation<M>>,
    ) -> Result<BatchOutcome<M>, String> {
        if obligations.is_empty() {
            return Ok(BatchOutcome::AllUnsat);
        }
        if self.domain_empty && !z3.record_transcript {
            return Ok(BatchOutcome::AllUnsat);
        }

        let env_unconstrained = self.find_any_unconstrained_in_env();
        let mut constrained_bv: Vec<BatchObligation<M>> = Vec::new();
        let mut constrained_int: Vec<BatchObligation<M>> = Vec::new();
        let mut unconstrained_obs: Vec<(String, BatchObligation<M>)> = Vec::new();

        for ob in obligations {
            if !z3.record_transcript {
                if self.eval_static_bool(&ob.guard) == Some(false)
                    || self.eval_static_bool(&ob.violation) == Some(false)
                {
                    continue;
                }
                let joint = BoolExpr::and(ob.guard.clone(), ob.violation.clone());
                if self.eval_static_bool(&joint) == Some(false) {
                    continue;
                }
            }
            let unc = env_unconstrained
                .clone()
                .or_else(|| self.find_unconstrained_bool(&ob.guard))
                .or_else(|| self.find_unconstrained_bool(&ob.violation));
            if let Some(t_name) = unc {
                unconstrained_obs.push((t_name, ob));
            } else if self.obligation_uses_bv64(&ob) {
                constrained_bv.push(ob);
            } else {
                constrained_int.push(ob);
            }
        }

        let mut first_unknown: Option<String> = None;

        let mut bv_drain = constrained_bv.into_iter();
        loop {
            let chunk: Vec<BatchObligation<M>> = bv_drain.by_ref().take(16).collect();
            if chunk.is_empty() {
                break;
            }
            match self.solve_bv64_chunk(z3, chunk, 350)? {
                ChunkResult::Unsat => {}
                ChunkResult::Hit {
                    meta,
                    witness,
                    probes,
                } => {
                    return Ok(BatchOutcome::Hit {
                        meta,
                        witness,
                        probes,
                    });
                }
                ChunkResult::NeedSplit(mut items, reason) => {
                    if items.len() <= 1 {
                        if first_unknown.is_none() {
                            first_unknown = Some(reason);
                        }
                    } else {
                        let mid = items.len() / 2;
                        let right = items.split_off(mid);
                        for sub in [items, right] {
                            match self.solve_bv64_chunk(z3, sub, 120)? {
                                ChunkResult::Unsat => {}
                                ChunkResult::Hit {
                                    meta,
                                    witness,
                                    probes,
                                } => {
                                    return Ok(BatchOutcome::Hit {
                                        meta,
                                        witness,
                                        probes,
                                    });
                                }
                                ChunkResult::NeedSplit(_, r2) => {
                                    if first_unknown.is_none() {
                                        first_unknown = Some(r2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut int_drain = constrained_int.into_iter();
        loop {
            let chunk: Vec<BatchObligation<M>> = int_drain.by_ref().take(24).collect();
            if chunk.is_empty() {
                break;
            }
            match self.solve_int_chunk(z3, chunk, 350, true)? {
                ChunkResult::Unsat => {}
                ChunkResult::Hit {
                    meta,
                    witness,
                    probes,
                } => {
                    return Ok(BatchOutcome::Hit {
                        meta,
                        witness,
                        probes,
                    });
                }
                ChunkResult::NeedSplit(mut items, reason) => {
                    if items.len() <= 1 {
                        if first_unknown.is_none() {
                            first_unknown = Some(reason);
                        }
                    } else {
                        let mid = items.len() / 2;
                        let right = items.split_off(mid);
                        for sub in [items, right] {
                            match self.solve_int_chunk(z3, sub, 120, false)? {
                                ChunkResult::Unsat => {}
                                ChunkResult::Hit {
                                    meta,
                                    witness,
                                    probes,
                                } => {
                                    return Ok(BatchOutcome::Hit {
                                        meta,
                                        witness,
                                        probes,
                                    });
                                }
                                ChunkResult::NeedSplit(_, r2) => {
                                    if first_unknown.is_none() {
                                        first_unknown = Some(r2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(u_msg) = first_unknown {
            return Ok(BatchOutcome::Unknown(u_msg));
        }

        for (t_name, u_ob) in unconstrained_obs {
            let single_res = if self.obligation_uses_bv64(&u_ob) {
                self.solve_bv64_chunk(z3, vec![u_ob], 250)?
            } else {
                self.solve_int_chunk(z3, vec![u_ob], 250, true)?
            };
            match single_res {
                ChunkResult::Unsat => {}
                ChunkResult::Hit { .. } => {
                    return Ok(BatchOutcome::Unknown(format!(
                        "Missing index_domain contract on indirect tensor '{}'",
                        t_name
                    )));
                }
                ChunkResult::NeedSplit(_, r) => {
                    return Ok(BatchOutcome::Unknown(r));
                }
            }
        }

        Ok(BatchOutcome::AllUnsat)
    }

    fn solve_bv64_chunk<M>(
        &self,
        z3: &mut Z3Process,
        mut chunk: Vec<BatchObligation<M>>,
        timeout_ms: u32,
    ) -> Result<ChunkResult<M>, String> {
        let refs: Vec<&BatchObligation<M>> = chunk.iter().collect();
        let base = self.build_active_base_constraints(&refs, z3.record_transcript);
        let record_tr = z3.record_transcript;
        let mut cert_opt: Option<String> = None;
        let res = {
            let z3_ctx = &z3.ctx;
            let mut comp = BvCompiler::new(z3_ctx, self);
            for bc in &base {
                let ba = comp.compile_bool(bc)?;
                comp.aux_assertions.push(ba);
            }

            let mut indicators: Vec<Bool<'_>> = Vec::with_capacity(chunk.len());
            if chunk.len() == 1 {
                let ga = comp.compile_bool(&chunk[0].guard)?;
                let va = comp.compile_bool(&chunk[0].violation)?;
                comp.aux_assertions.push(ga);
                comp.aux_assertions.push(va);
            } else {
                for (idx, ob) in chunk.iter().enumerate() {
                    let ga = comp.compile_bool(&ob.guard)?;
                    let va = comp.compile_bool(&ob.violation)?;
                    let conj = Bool::and(z3_ctx, &[&ga, &va]);
                    let ind = Bool::new_const(z3_ctx, format!("__bv_ind_{}", idx));
                    comp.aux_assertions.push(ind._eq(&conj));
                    indicators.push(ind);
                }
                let ind_refs: Vec<&Bool<'_>> = indicators.iter().collect();
                comp.aux_assertions.push(Bool::or(z3_ctx, &ind_refs));
            }

            let solver = match Solver::new_for_logic(z3_ctx, "QF_BV") {
                Some(s) => s,
                None => Solver::new(z3_ctx),
            };
            let mut params = Params::new(z3_ctx);
            params.set_u32("timeout", timeout_ms);
            solver.set_params(&params);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some(format_solver_certificate(&solver));
                    }
                    ChunkResult::Unsat
                }
                SatResult::Unknown => {
                    let reason = match solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    ChunkResult::NeedSplit(chunk, format!("Z3 QF_BV returned unknown ({})", reason))
                }
                SatResult::Sat => {
                    if record_tr {
                        cert_opt = Some(format_solver_certificate(&solver));
                    }
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 QF_BV model on SAT outcome".to_string())?;
                    let hit_idx = if chunk.len() == 1 {
                        0usize
                    } else {
                        let mut found = 0usize;
                        for (idx, ind) in indicators.iter().enumerate() {
                            if model.eval(ind, true).and_then(|b| b.as_bool()) == Some(true) {
                                found = idx;
                                break;
                            }
                        }
                        found
                    };
                    let hit_ob = chunk.swap_remove(hit_idx);
                    let mut probes = BTreeMap::new();
                    for (pname, pexpr) in &hit_ob.probe_exprs {
                        let past = comp.compile_sym(pexpr)?;
                        if let Some(pv) = eval_bv_ast_i64(&model, &past) {
                            probes.insert(pname.clone(), pv);
                        }
                    }
                    let witness_refs: Vec<&str> =
                        hit_ob.witness_vars.iter().map(|s| s.as_str()).collect();
                    let witness = self.extract_bv_witness(&model, &comp, &witness_refs);
                    ChunkResult::Hit {
                        meta: hit_ob.meta,
                        witness,
                        probes,
                    }
                }
            }
        };
        if let Some(c_str) = cert_opt {
            z3.transcript.push(c_str);
        }
        Ok(res)
    }

    fn build_candidate_dim_pins(&self, lia_dim_pin: &[(String, i64)]) -> Vec<Vec<(String, i64)>> {
        let mut candidate_pins: Vec<Vec<(String, i64)>> = Vec::new();
        if self.contract.dim_order.is_empty() {
            return candidate_pins;
        }
        if lia_dim_pin.len() == self.contract.dim_order.len() {
            candidate_pins.push(lia_dim_pin.to_vec());
        }
        let mut min_pin = Vec::new();
        let mut max_pin = Vec::new();
        for d in &self.contract.dim_order {
            if let Some(&dv) = self.dim_defaults.get(d) {
                min_pin.push((d.clone(), dv));
            }
            if let Some(db) = self.contract.dims.get(d) {
                let div = db.divisible_by.max(1);
                let aligned_max = if div <= 1 {
                    db.max_val
                } else {
                    (db.max_val.div_euclid(div) * div).max(db.min_val)
                };
                if aligned_max >= db.min_val && aligned_max <= db.max_val {
                    max_pin.push((d.clone(), aligned_max));
                }
            }
        }
        if max_pin.len() == self.contract.dim_order.len() && !candidate_pins.contains(&max_pin) {
            candidate_pins.push(max_pin);
        }
        if min_pin.len() == self.contract.dim_order.len() && !candidate_pins.contains(&min_pin) {
            candidate_pins.push(min_pin);
        }
        candidate_pins
    }

    fn solve_int_chunk<M>(
        &self,
        z3: &mut Z3Process,
        mut chunk: Vec<BatchObligation<M>>,
        timeout_ms: u32,
        allow_split: bool,
    ) -> Result<ChunkResult<M>, String> {
        let refs: Vec<&BatchObligation<M>> = chunk.iter().collect();
        let base = self.build_active_base_constraints(&refs, z3.record_transcript);
        let record_tr = z3.record_transcript;
        let mut cert_opt: Option<String> = None;
        let mut fallback_nia: Option<(Vec<(String, i64)>, Option<String>)> = None;

        let initial_res = {
            let z3_ctx = &z3.ctx;
            let mut comp = IntCompiler::new(z3_ctx, self, false);
            for bc in &base {
                let ba = comp.compile_bool(bc)?;
                comp.aux_assertions.push(ba);
            }

            let mut indicators: Vec<Bool<'_>> = Vec::with_capacity(chunk.len());
            if chunk.len() == 1 {
                let ga = comp.compile_bool(&chunk[0].guard)?;
                let va = comp.compile_bool(&chunk[0].violation)?;
                comp.aux_assertions.push(ga);
                comp.aux_assertions.push(va);
            } else {
                for (idx, ob) in chunk.iter().enumerate() {
                    let ga = comp.compile_bool(&ob.guard)?;
                    let va = comp.compile_bool(&ob.violation)?;
                    let conj = Bool::and(z3_ctx, &[&ga, &va]);
                    let ind = Bool::new_const(z3_ctx, format!("__int_ind_{}", idx));
                    comp.aux_assertions.push(ind._eq(&conj));
                    indicators.push(ind);
                }
                let ind_refs: Vec<&Bool<'_>> = indicators.iter().collect();
                comp.aux_assertions.push(Bool::or(z3_ctx, &ind_refs));
            }
            comp.emit_shared_factor_axioms();

            let solver = if !comp.used_bv_bridge {
                match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                }
            } else {
                Solver::new(z3_ctx)
            };
            let mut params = Params::new(z3_ctx);
            params.set_u32("timeout", timeout_ms);
            solver.set_params(&params);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some(format_solver_certificate(&solver));
                    }
                    Some(ChunkResult::Unsat)
                }
                SatResult::Unknown => {
                    let reason = match solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    fallback_nia = Some((
                        Vec::new(),
                        Some(format!("Z3 returned unknown ({})", reason)),
                    ));
                    None
                }
                SatResult::Sat => {
                    if record_tr {
                        cert_opt = Some(format_solver_certificate(&solver));
                    }
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 model on SAT outcome".to_string())?;
                    if comp.bilinear_is_exact(&model) {
                        if record_tr {
                            cert_opt = Some(format_solver_certificate(&solver));
                        }
                        let hit_idx = if chunk.len() == 1 {
                            0usize
                        } else {
                            let mut found = 0usize;
                            for (idx, ind) in indicators.iter().enumerate() {
                                if model.eval(ind, true).and_then(|b| b.as_bool()) == Some(true) {
                                    found = idx;
                                    break;
                                }
                            }
                            found
                        };
                        let hit_ob = chunk.swap_remove(hit_idx);
                        let mut probes = BTreeMap::new();
                        for (pname, pexpr) in &hit_ob.probe_exprs {
                            let past = comp.compile_sym(pexpr)?;
                            if let Some(pv) = eval_int_ast_i64(&model, &past) {
                                probes.insert(pname.clone(), pv);
                            }
                        }
                        let witness_refs: Vec<&str> =
                            hit_ob.witness_vars.iter().map(|s| s.as_str()).collect();
                        let witness = self.extract_int_witness(&model, &comp, &witness_refs);
                        Some(ChunkResult::Hit {
                            meta: hit_ob.meta,
                            witness,
                            probes,
                        })
                    } else {
                        let mut lia_dim_pin = Vec::new();
                        for d in &self.contract.dim_order {
                            if let Some(d_ast) = comp.var_map.get(d) {
                                if let Some(dv) = eval_int_ast_i64(&model, d_ast) {
                                    lia_dim_pin.push((d.clone(), dv));
                                }
                            } else if let Some(&dv) = self.dim_defaults.get(d) {
                                lia_dim_pin.push((d.clone(), dv));
                            }
                        }
                        fallback_nia = Some((lia_dim_pin, None));
                        None
                    }
                }
            }
        };

        if let Some(c_str) = cert_opt {
            z3.transcript.push(c_str);
        }
        if let Some(done) = initial_res {
            return Ok(done);
        }

        let (lia_dim_pin, lia_timeout_reason) = match fallback_nia {
            Some(pair) => pair,
            None => (Vec::new(), None),
        };
        let candidate_pins = self.build_candidate_dim_pins(&lia_dim_pin);

        let mut nia_cert: Option<String> = None;
        let out = {
            let z3_ctx = &z3.ctx;
            let try_batch_nia = |items: &[BatchObligation<M>],
                                 pins: &[(String, i64)],
                                 t_ms: u32|
             -> Result<
                (SatResult, Solver<'_>, IntCompiler<'_, '_>, Vec<Bool<'_>>),
                String,
            > {
                let mut comp = IntCompiler::new(z3_ctx, self, true);
                for bc in &base {
                    let ba = comp.compile_bool(bc)?;
                    comp.aux_assertions.push(ba);
                }
                let mut indicators: Vec<Bool<'_>> = Vec::with_capacity(items.len());
                if items.len() == 1 {
                    let ga = comp.compile_bool(&items[0].guard)?;
                    let va = comp.compile_bool(&items[0].violation)?;
                    comp.aux_assertions.push(ga);
                    comp.aux_assertions.push(va);
                } else {
                    for (idx, ob) in items.iter().enumerate() {
                        let ga = comp.compile_bool(&ob.guard)?;
                        let va = comp.compile_bool(&ob.violation)?;
                        let conj = Bool::and(z3_ctx, &[&ga, &va]);
                        let ind = Bool::new_const(z3_ctx, format!("__nia_ind_{}", idx));
                        comp.aux_assertions.push(ind._eq(&conj));
                        indicators.push(ind);
                    }
                    let ind_refs: Vec<&Bool<'_>> = indicators.iter().collect();
                    comp.aux_assertions.push(Bool::or(z3_ctx, &ind_refs));
                }
                for (dn, dv) in pins {
                    let d_ast = comp.get_or_declare_var(dn);
                    comp.aux_assertions
                        .push(d_ast._eq(&Int::from_i64(z3_ctx, *dv)));
                }
                let solver = Solver::new(z3_ctx);
                let mut params = Params::new(z3_ctx);
                params.set_u32("timeout", t_ms);
                solver.set_params(&params);
                for a in &comp.aux_assertions {
                    solver.assert(a);
                }
                let res = solver.check();
                Ok((res, solver, comp, indicators))
            };

            let mut pin_hit = None;
            for pin_set in &candidate_pins {
                let (res, solver, mut comp, indicators) = try_batch_nia(&chunk, pin_set, 45)?;
                if res == SatResult::Sat {
                    if record_tr {
                        nia_cert = Some(format_solver_certificate(&solver));
                    }
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 QF_NIA model on SAT outcome".to_string())?;
                    let hit_idx = if chunk.len() == 1 {
                        0usize
                    } else {
                        let mut found = 0usize;
                        for (idx, ind) in indicators.iter().enumerate() {
                            if model.eval(ind, true).and_then(|b| b.as_bool()) == Some(true) {
                                found = idx;
                                break;
                            }
                        }
                        found
                    };
                    let mut probes = BTreeMap::new();
                    for (pname, pexpr) in &chunk[hit_idx].probe_exprs {
                        let past = comp.compile_sym(pexpr)?;
                        if let Some(pv) = eval_int_ast_i64(&model, &past) {
                            probes.insert(pname.clone(), pv);
                        }
                    }
                    let witness_refs: Vec<&str> = chunk[hit_idx]
                        .witness_vars
                        .iter()
                        .map(|s| s.as_str())
                        .collect();
                    let witness = self.extract_int_witness(&model, &comp, &witness_refs);
                    pin_hit = Some((hit_idx, witness, probes));
                    break;
                }
            }

            if let Some((hit_idx, witness, probes)) = pin_hit {
                let hit_ob = chunk.swap_remove(hit_idx);
                ChunkResult::Hit {
                    meta: hit_ob.meta,
                    witness,
                    probes,
                }
            } else if let Some(lia_reason) = lia_timeout_reason {
                let rest = if allow_split { chunk } else { Vec::new() };
                ChunkResult::NeedSplit(rest, lia_reason)
            } else {
                let nia_timeout_ms = if allow_split { 450 } else { 2500 };
                let (res, solver, mut comp, indicators) =
                    try_batch_nia(&chunk, &[], nia_timeout_ms)?;
                match res {
                    SatResult::Unsat => {
                        if record_tr {
                            nia_cert = Some(format_solver_certificate(&solver));
                        }
                        ChunkResult::Unsat
                    }
                    SatResult::Unknown => {
                        let reason = match solver.get_reason_unknown() {
                            Some(r) => r,
                            None => "unknown".to_string(),
                        };
                        let rest = if allow_split { chunk } else { Vec::new() };
                        ChunkResult::NeedSplit(
                            rest,
                            format!("Z3 QF_NIA returned unknown ({})", reason),
                        )
                    }
                    SatResult::Sat => {
                        if record_tr {
                            nia_cert = Some(format_solver_certificate(&solver));
                        }
                        let model = solver
                            .get_model()
                            .ok_or_else(|| "Missing Z3 QF_NIA model on SAT outcome".to_string())?;
                        let hit_idx = if chunk.len() == 1 {
                            0usize
                        } else {
                            let mut found = 0usize;
                            for (idx, ind) in indicators.iter().enumerate() {
                                if model.eval(ind, true).and_then(|b| b.as_bool()) == Some(true) {
                                    found = idx;
                                    break;
                                }
                            }
                            found
                        };
                        let hit_ob = chunk.swap_remove(hit_idx);
                        let mut probes = BTreeMap::new();
                        for (pname, pexpr) in &hit_ob.probe_exprs {
                            let past = comp.compile_sym(pexpr)?;
                            if let Some(pv) = eval_int_ast_i64(&model, &past) {
                                probes.insert(pname.clone(), pv);
                            }
                        }
                        let witness_refs: Vec<&str> =
                            hit_ob.witness_vars.iter().map(|s| s.as_str()).collect();
                        let witness = self.extract_int_witness(&model, &comp, &witness_refs);
                        ChunkResult::Hit {
                            meta: hit_ob.meta,
                            witness,
                            probes,
                        }
                    }
                }
            }
        };
        if let Some(c_str) = nia_cert {
            z3.transcript.push(c_str);
        }
        Ok(out)
    }

    fn extract_bv_witness<'ctx>(
        &self,
        model: &z3::Model<'ctx>,
        comp: &BvCompiler<'ctx, '_>,
        witness_vars: &[&str],
    ) -> BTreeMap<String, i64> {
        let mut witness = BTreeMap::new();
        for d in &self.contract.dim_order {
            if let Some(ast) = comp.var_map.get(d) {
                if let Some(v) = eval_bv_ast_i64(model, ast) {
                    witness.insert(d.clone(), v);
                    continue;
                }
            }
            if let Some(&def_v) = self.dim_defaults.get(d) {
                witness.insert(d.clone(), def_v);
            }
        }
        for &wv in witness_vars {
            if !witness.contains_key(wv) {
                if let Some(ast) = comp.var_map.get(wv) {
                    if let Some(v) = eval_bv_ast_i64(model, ast) {
                        witness.insert(wv.to_string(), v);
                    }
                }
            }
        }
        for ((t_name, _), ast) in &comp.uninterp_map {
            if let Some(v) = eval_bv_ast_i64(model, ast) {
                witness.insert(format!("load({})", t_name), v);
            }
        }
        witness
    }

    fn extract_int_witness<'ctx>(
        &self,
        model: &z3::Model<'ctx>,
        comp: &IntCompiler<'ctx, '_>,
        witness_vars: &[&str],
    ) -> BTreeMap<String, i64> {
        let mut witness = BTreeMap::new();
        for d in &self.contract.dim_order {
            if let Some(ast) = comp.var_map.get(d) {
                if let Some(v) = eval_int_ast_i64(model, ast) {
                    witness.insert(d.clone(), v);
                    continue;
                }
            }
            if let Some(&def_v) = self.dim_defaults.get(d) {
                witness.insert(d.clone(), def_v);
            }
        }
        for &wv in witness_vars {
            if !witness.contains_key(wv) {
                if let Some(ast) = comp.var_map.get(wv) {
                    if let Some(v) = eval_int_ast_i64(model, ast) {
                        witness.insert(wv.to_string(), v);
                    }
                }
            }
        }
        for ((t_name, _), ast) in &comp.uninterp_map {
            if let Some(v) = eval_int_ast_i64(model, ast) {
                witness.insert(format!("load({})", t_name), v);
            }
        }
        witness
    }

    pub fn check_qf_fp_with_offsets(
        &self,
        z3: &mut Z3Process,
        guard: &BoolExpr,
        tensor_leaves: &[(String, String, Option<SymExpr>)],
        fp_smt2_script: &str,
        witness_vars: &[&str],
        timeout_ms: u32,
    ) -> Result<SatOutcome, String> {
        if self.domain_empty && !z3.record_transcript {
            return Ok(SatOutcome::Unsat);
        }
        let mut unc = self
            .find_any_unconstrained_in_env()
            .or_else(|| self.find_unconstrained_bool(guard));
        if unc.is_none() {
            for (_, _, oe_opt) in tensor_leaves {
                if let Some(oe) = oe_opt {
                    if let Some(u) = self.find_unconstrained_sym(oe) {
                        unc = Some(u);
                        break;
                    }
                }
            }
        }
        if let Some(t_unc) = unc {
            return Ok(SatOutcome::Unknown(format!(
                "Missing index_domain contract on indirect tensor '{}'",
                t_unc
            )));
        }

        let record_tr = z3.record_transcript;
        let mut fp_eq_lines = String::new();
        let mut neq_witness: Option<BTreeMap<String, i64>> = None;
        for i in 0..tensor_leaves.len() {
            for j in (i + 1)..tensor_leaves.len() {
                if tensor_leaves[i].1 != tensor_leaves[j].1 {
                    continue;
                }
                let (Some(off_i), Some(off_j)) = (&tensor_leaves[i].2, &tensor_leaves[j].2) else {
                    continue;
                };
                if off_i == off_j {
                    fp_eq_lines.push_str(&format!(
                        "(assert (= {} {}))\n",
                        tensor_leaves[i].0, tensor_leaves[j].0
                    ));
                    continue;
                }
                let neq_cond = BoolExpr::cmp(CmpOp::Ne, off_i.clone(), off_j.clone());
                z3.record_transcript = false;
                let sub_res = self.check_single(z3, guard, &neq_cond, witness_vars);
                z3.record_transcript = record_tr;
                match sub_res? {
                    SatOutcome::Unsat => {
                        fp_eq_lines.push_str(&format!(
                            "(assert (= {} {}))\n",
                            tensor_leaves[i].0, tensor_leaves[j].0
                        ));
                    }
                    SatOutcome::Sat(w) => {
                        if neq_witness.is_none() {
                            neq_witness = Some(w);
                        }
                    }
                    SatOutcome::Unknown(r) => {
                        return Ok(SatOutcome::Unknown(r));
                    }
                }
            }
        }

        let full_fp_script = if fp_eq_lines.is_empty() {
            fp_smt2_script.to_string()
        } else {
            format!("{}{}", fp_eq_lines, fp_smt2_script)
        };

        let mut probe_lines = String::new();
        if !tensor_leaves.is_empty() && tensor_leaves.len() <= 4 {
            let basis_bits: [u32; 10] = [
                0.0f32.to_bits(),
                (-0.0f32).to_bits(),
                1.0f32.to_bits(),
                (-1.0f32).to_bits(),
                2.0f32.to_bits(),
                0.5f32.to_bits(),
                1.0e10f32.to_bits(),
                (-1.0e10f32).to_bits(),
                1.8446744e19f32.to_bits(),
                (-1.8446744e19f32).to_bits(),
            ];
            let basis_lits: Vec<String> = basis_bits.iter().map(|b| f32_bits_to_smt2(*b)).collect();
            for (fp_var, _, _) in tensor_leaves {
                let mut opts = Vec::with_capacity(basis_lits.len());
                for lit in &basis_lits {
                    opts.push(format!("(= {} {})", fp_var, lit));
                }
                probe_lines.push_str(&format!("(assert (or {}))\n", opts.join(" ")));
            }
        }

        let mut cert_opt: Option<String> = None;
        let fp_res = {
            let z3_ctx = &z3.ctx;
            let mut quick_sat = false;
            if !probe_lines.is_empty() {
                let probe_solver = match Solver::new_for_logic(z3_ctx, "QF_FP") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                };
                let mut p_params = Params::new(z3_ctx);
                p_params.set_u32("timeout", 600);
                probe_solver.set_params(&p_params);
                let probe_script = format!("{}{}", full_fp_script, probe_lines);
                probe_solver.from_string(probe_script.as_str());
                if probe_solver.check() == SatResult::Sat {
                    quick_sat = true;
                    if record_tr {
                        cert_opt = Some(format!("(reset)\n{}(check-sat)\n", probe_script));
                    }
                }
            }

            if quick_sat {
                Ok(Some(()))
            } else {
                let solver = match Solver::new_for_logic(z3_ctx, "QF_FP") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                };
                let mut params = Params::new(z3_ctx);
                params.set_u32("timeout", timeout_ms);
                solver.set_params(&params);
                solver.from_string(full_fp_script.as_str());

                match solver.check() {
                    SatResult::Unsat => {
                        if record_tr {
                            cert_opt = Some(format!("(reset)\n{}(check-sat)\n", full_fp_script));
                        }
                        Ok(None)
                    }
                    SatResult::Unknown => {
                        let reason = match solver.get_reason_unknown() {
                            Some(r) => r,
                            None => "unknown".to_string(),
                        };
                        Err(format!("Z3 QF_FP returned unknown ({})", reason))
                    }
                    SatResult::Sat => {
                        if record_tr {
                            cert_opt = Some(format!("(reset)\n{}(check-sat)\n", full_fp_script));
                        }
                        Ok(Some(()))
                    }
                }
            }
        };

        match fp_res {
            Ok(None) => {
                if let Some(c_str) = cert_opt {
                    z3.transcript.push(c_str);
                }
                Ok(SatOutcome::Unsat)
            }
            Err(r) => Ok(SatOutcome::Unknown(r)),
            Ok(Some(())) => {
                let witness = match neq_witness {
                    Some(w) => w,
                    None => {
                        z3.record_transcript = false;
                        let g_res =
                            self.check_single(z3, &BoolExpr::Lit(true), guard, witness_vars);
                        z3.record_transcript = record_tr;
                        match g_res? {
                            SatOutcome::Unsat => return Ok(SatOutcome::Unsat),
                            SatOutcome::Unknown(r) => return Ok(SatOutcome::Unknown(r)),
                            SatOutcome::Sat(w) => w,
                        }
                    }
                };
                if let Some(c_str) = cert_opt {
                    z3.transcript.push(c_str);
                }
                Ok(SatOutcome::Sat(witness))
            }
        }
    }

    pub fn minimize_dims_exprs(
        &self,
        _z3: &mut Z3Process,
        constraints: &[BoolExpr],
        i128_eq: Option<(&SymExpr, i128)>,
    ) -> Result<Option<BTreeMap<String, i64>>, String> {
        if self.contract.dim_order.is_empty() || self.domain_empty {
            return Ok(None);
        }
        let mut cfg = Config::new();
        cfg.set_model_generation(true);
        cfg.set_timeout_msec(1000);
        let opt_ctx = Context::new(&cfg);
        let mut comp = IntCompiler::new(&opt_ctx, self, true);
        for d_name in &self.contract.dim_order {
            comp.get_or_declare_var(d_name);
            if let Some(dcs) = self.dim_constraints.get(d_name) {
                for dc in dcs {
                    let a = comp.compile_bool(dc)?;
                    comp.aux_assertions.push(a);
                }
            }
        }
        for ec in &self.exec_constraints {
            let a = comp.compile_bool(ec)?;
            comp.aux_assertions.push(a);
        }
        for c in constraints {
            let a = comp.compile_bool(c)?;
            comp.aux_assertions.push(a);
        }
        if let Some((se, target_v)) = i128_eq {
            let lhs = comp.compile_sym(se)?;
            let rhs = int_from_i128(&opt_ctx, target_v)?;
            comp.aux_assertions.push(lhs._eq(&rhs));
        }

        let opt = Optimize::new(&opt_ctx);
        for a in &comp.aux_assertions {
            opt.assert(a);
        }

        let dim_asts: Vec<Int<'_>> = self
            .contract
            .dim_order
            .iter()
            .map(|d| comp.get_or_declare_var(d))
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
            match eval_int_ast_i64(&model, d_ast) {
                Some(v) => {
                    sol.insert(d_name.clone(), v);
                }
                None => return Ok(None),
            }
        }
        Ok(Some(sol))
    }
}

enum ChunkResult<M> {
    Unsat,
    Hit {
        meta: M,
        witness: BTreeMap<String, i64>,
        probes: BTreeMap<String, i64>,
    },
    NeedSplit(Vec<BatchObligation<M>>, String),
}

struct BvCompiler<'ctx, 'a> {
    ctx: &'ctx Context,
    env: &'a SmtContext<'a>,
    var_map: BTreeMap<String, BV<'ctx>>,
    sym_memo: BTreeMap<SymExpr, BV<'ctx>>,
    bool_memo: BTreeMap<BoolExpr, Bool<'ctx>>,
    uninterp_map: BTreeMap<(String, SymExpr), BV<'ctx>>,
    aux_assertions: Vec<Bool<'ctx>>,
    fresh_seq: usize,
}

impl<'ctx, 'a> BvCompiler<'ctx, 'a> {
    fn new(ctx: &'ctx Context, env: &'a SmtContext<'a>) -> Self {
        Self {
            ctx,
            env,
            var_map: BTreeMap::new(),
            sym_memo: BTreeMap::new(),
            bool_memo: BTreeMap::new(),
            uninterp_map: BTreeMap::new(),
            aux_assertions: Vec::new(),
            fresh_seq: 0,
        }
    }

    fn fresh_bv(&mut self, prefix: &str) -> BV<'ctx> {
        self.fresh_seq += 1;
        BV::new_const(self.ctx, format!("__{}_{}", prefix, self.fresh_seq), 64)
    }

    fn get_or_declare_var(&mut self, name: &str) -> BV<'ctx> {
        if let Some(v) = self.var_map.get(name) {
            return v.clone();
        }
        let ast = BV::new_const(self.ctx, name, 64);
        if name.starts_with("__f2i_") {
            self.aux_assertions
                .push(ast.bvsge(&BV::from_i64(self.ctx, 0, 64)));
            self.aux_assertions
                .push(ast.bvsle(&BV::from_i64(self.ctx, i64::from(i32::MAX), 64)));
        } else if let Some((lo, hi)) = self.env.var_bounds.get(name).copied() {
            if lo >= BV_SAFE_LO && hi <= BV_SAFE_HI {
                self.aux_assertions
                    .push(ast.bvsge(&BV::from_i64(self.ctx, lo as i64, 64)));
                self.aux_assertions
                    .push(ast.bvsle(&BV::from_i64(self.ctx, hi as i64, 64)));
            }
            if let Some(db) = self.env.contract.dims.get(name) {
                if db.divisible_by > 1 {
                    let zero = BV::from_i64(self.ctx, 0, 64);
                    if (db.divisible_by as u64).is_power_of_two() {
                        let mask = BV::from_i64(self.ctx, db.divisible_by - 1, 64);
                        self.aux_assertions.push(ast.bvand(&mask)._eq(&zero));
                    } else {
                        let div_bv = BV::from_i64(self.ctx, db.divisible_by, 64);
                        self.aux_assertions.push(ast.bvsmod(&div_bv)._eq(&zero));
                    }
                }
            }
        }
        self.var_map.insert(name.to_string(), ast.clone());
        ast
    }

    fn compile_euclid_const(
        &mut self,
        n: &SymExpr,
        d: i64,
    ) -> Result<(BV<'ctx>, BV<'ctx>), String> {
        if d <= 0 {
            return Err(format!("Non-positive Euclidean divisor {}", d));
        }
        let na = self.compile_sym(n)?;
        let n_bounds = self.env.infer_bounds(n);
        if let Some((lo, hi)) = n_bounds {
            if lo >= 0 && hi < i128::from(d) {
                return Ok((BV::from_i64(self.ctx, 0, 64), na));
            }
            if lo == hi {
                let q = lo.div_euclid(i128::from(d)) as i64;
                let r = lo.rem_euclid(i128::from(d)) as i64;
                return Ok((BV::from_i64(self.ctx, q, 64), BV::from_i64(self.ctx, r, 64)));
            }
        }
        if (d as u64).is_power_of_two() {
            let sh = BV::from_u64(self.ctx, u64::from((d as u64).trailing_zeros()), 64);
            let q = if n_bounds.is_some_and(|(lo, _)| lo >= 0) {
                na.bvlshr(&sh)
            } else {
                na.bvashr(&sh)
            };
            let r = na.bvand(&BV::from_i64(self.ctx, d - 1, 64));
            return Ok((q, r));
        }
        let d_bv = BV::from_i64(self.ctx, d, 64);
        if n_bounds.is_some_and(|(lo, _)| lo >= 0) {
            Ok((na.bvudiv(&d_bv), na.bvurem(&d_bv)))
        } else {
            let r = na.bvsmod(&d_bv);
            let q = na.bvsub(&r).bvsdiv(&d_bv);
            Ok((q, r))
        }
    }

    fn compile_sym(&mut self, expr: &SymExpr) -> Result<BV<'ctx>, String> {
        if let Some(cached) = self.sym_memo.get(expr) {
            return Ok(cached.clone());
        }
        let built = match expr {
            SymExpr::Const(v) => BV::from_i64(self.ctx, *v, 64),
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    self.get_or_declare_var(n)
                } else if let Some(se) = self.env.scalar_exprs.get(n) {
                    self.compile_sym(se)?
                } else if !self.env.allowed_symbols.contains(n) {
                    return Err(format!(
                        "Unbound symbolic identifier '{}' outside closed contract environment",
                        n
                    ));
                } else {
                    self.get_or_declare_var(n)
                }
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.compile_sym(inner)?,
            SymExpr::Add(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvadd(&rb)
            }
            SymExpr::Sub(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvsub(&rb)
            }
            SymExpr::Mul(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvmul(&rb)
            }
            SymExpr::FloorDiv(n, d) => self.compile_euclid_const(n, *d)?.0,
            SymExpr::Mod(n, d) => {
                if *d > 0 {
                    if (*d as u64).is_power_of_two() && self.env.known_pow2_align(n) >= *d {
                        BV::from_i64(self.ctx, 0, 64)
                    } else if let SymExpr::Var(vn) = n.strip_narrow() {
                        if self
                            .env
                            .contract
                            .dims
                            .get(vn)
                            .is_some_and(|db| db.divisible_by > 1 && db.divisible_by % *d == 0)
                        {
                            BV::from_i64(self.ctx, 0, 64)
                        } else {
                            self.compile_euclid_const(n, *d)?.1
                        }
                    } else {
                        self.compile_euclid_const(n, *d)?.1
                    }
                } else {
                    return Err(format!("Non-positive Euclidean divisor {}", d));
                }
            }
            SymExpr::CeilDiv(n, d) => {
                let (q, r) = self.compile_euclid_const(n, *d)?;
                let zero = BV::from_i64(self.ctx, 0, 64);
                let one = BV::from_i64(self.ctx, 1, 64);
                r._eq(&zero).ite(&q, &q.bvadd(&one))
            }
            SymExpr::AlignUp(e, a) => {
                if *a <= 1 {
                    self.compile_sym(e)?
                } else if (*a as u64).is_power_of_two() {
                    let ea = self.compile_sym(e)?;
                    ea.bvadd(&BV::from_i64(self.ctx, *a - 1, 64))
                        .bvand(&BV::from_i64(self.ctx, -(*a), 64))
                } else {
                    let (q, r) = self.compile_euclid_const(e, *a)?;
                    let zero = BV::from_i64(self.ctx, 0, 64);
                    let one = BV::from_i64(self.ctx, 1, 64);
                    let q_up = r._eq(&zero).ite(&q, &q.bvadd(&one));
                    q_up.bvmul(&BV::from_i64(self.ctx, *a, 64))
                }
            }
            SymExpr::SymDiv(n, d) => {
                if let SymExpr::Const(c) = d.strip_narrow() {
                    self.compile_euclid_const(n, *c)?.0
                } else {
                    let na = self.compile_sym(n)?;
                    let db = self.compile_sym(d)?;
                    self.aux_assertions
                        .push(db.bvsge(&BV::from_i64(self.ctx, 1, 64)));
                    if self.env.infer_bounds(n).is_some_and(|(lo, _)| lo >= 0) {
                        na.bvudiv(&db)
                    } else {
                        let r = na.bvsmod(&db);
                        na.bvsub(&r).bvsdiv(&db)
                    }
                }
            }
            SymExpr::SymMod(n, d) => {
                if let SymExpr::Const(c) = d.strip_narrow() {
                    self.compile_euclid_const(n, *c)?.1
                } else {
                    let na = self.compile_sym(n)?;
                    let db = self.compile_sym(d)?;
                    self.aux_assertions
                        .push(db.bvsge(&BV::from_i64(self.ctx, 1, 64)));
                    if self.env.infer_bounds(n).is_some_and(|(lo, _)| lo >= 0) {
                        na.bvurem(&db)
                    } else {
                        na.bvsmod(&db)
                    }
                }
            }
            SymExpr::BitAnd(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvand(&rb)
            }
            SymExpr::BitOr(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvor(&rb)
            }
            SymExpr::BitXor(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvxor(&rb)
            }
            SymExpr::BitShl(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                la.bvshl(&rb)
            }
            SymExpr::BitShr(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                if self.env.infer_bounds(l).is_some_and(|(lo, _)| lo >= 0) {
                    la.bvlshr(&rb)
                } else {
                    la.bvashr(&rb)
                }
            }
            SymExpr::UninterpretedLoad { tensor, index } => {
                let key = (tensor.clone(), (**index).clone());
                if let Some(existing) = self.uninterp_map.get(&key) {
                    return Ok(existing.clone());
                }
                let _ = self.compile_sym(index)?;
                let sym = self.fresh_bv(&format!("load_{}", tensor));
                if let Some(dom) = self
                    .env
                    .contract
                    .tensors
                    .get(tensor)
                    .and_then(|tb| tb.index_domain.as_ref())
                {
                    let min_e = parse_contract_expr(&dom.min_expr)?;
                    let max_e = parse_contract_expr(&dom.max_exclusive_dim)?;
                    let min_bv = self.compile_sym(&min_e)?;
                    let max_bv = self.compile_sym(&max_e)?;
                    self.aux_assertions.push(sym.bvsge(&min_bv));
                    self.aux_assertions.push(sym.bvslt(&max_bv));
                } else {
                    self.aux_assertions.push(sym.bvsge(&BV::from_i64(
                        self.ctx,
                        i64::from(i32::MIN),
                        64,
                    )));
                    self.aux_assertions.push(sym.bvsle(&BV::from_i64(
                        self.ctx,
                        i64::from(i32::MAX),
                        64,
                    )));
                }
                self.uninterp_map.insert(key, sym.clone());
                sym
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cb = self.compile_bool(cond)?;
                let tv = self.compile_sym(then_val)?;
                let ev = self.compile_sym(else_val)?;
                cb.ite(&tv, &ev)
            }
            SymExpr::UnknownVal(_) => {
                return Err(format!(
                    "Non-lowerable expression in SMT context: {:?}",
                    expr
                ));
            }
        };
        self.sym_memo.insert(expr.clone(), built.clone());
        Ok(built)
    }

    fn compile_bool(&mut self, bexpr: &BoolExpr) -> Result<Bool<'ctx>, String> {
        if let Some(cached) = self.bool_memo.get(bexpr) {
            return Ok(cached.clone());
        }
        let built = match bexpr {
            BoolExpr::Lit(v) => Bool::from_bool(self.ctx, *v),
            BoolExpr::Not(a) => self.compile_bool(a)?.not(),
            BoolExpr::And(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                Bool::and(self.ctx, &[&la, &rb])
            }
            BoolExpr::Or(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                Bool::or(self.ctx, &[&la, &rb])
            }
            BoolExpr::Xor(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                la.xor(&rb)
            }
            BoolExpr::Cmp { op, lhs, rhs } => {
                let la = self.compile_sym(lhs)?;
                let rb = self.compile_sym(rhs)?;
                match op {
                    CmpOp::Eq => la._eq(&rb),
                    CmpOp::Ne => la._eq(&rb).not(),
                    CmpOp::Lt => la.bvslt(&rb),
                    CmpOp::Le => la.bvsle(&rb),
                    CmpOp::Gt => la.bvsgt(&rb),
                    CmpOp::Ge => la.bvsge(&rb),
                }
            }
            BoolExpr::Var(v) | BoolExpr::UnknownPred(v) => {
                return Err(format!("Unresolved predicate '{}' in SMT context", v));
            }
        };
        self.bool_memo.insert(bexpr.clone(), built.clone());
        Ok(built)
    }
}

struct IntCompiler<'ctx, 'a> {
    ctx: &'ctx Context,
    env: &'a SmtContext<'a>,
    exact_products: bool,
    used_bv_bridge: bool,
    var_map: BTreeMap<String, Int<'ctx>>,
    sym_memo: BTreeMap<SymExpr, Int<'ctx>>,
    bool_memo: BTreeMap<BoolExpr, Bool<'ctx>>,
    euclid_memo: BTreeMap<(SymExpr, i64), (Int<'ctx>, Int<'ctx>)>,
    sym_euclid_memo: BTreeMap<(SymExpr, SymExpr), (Int<'ctx>, Int<'ctx>)>,
    prod_memo: BTreeMap<(SymExpr, SymExpr), Int<'ctx>>,
    uninterp_map: BTreeMap<(String, SymExpr), Int<'ctx>>,
    bilinear_obligations: Vec<(Int<'ctx>, Int<'ctx>, Int<'ctx>)>,
    aux_assertions: Vec<Bool<'ctx>>,
    fresh_seq: usize,
}

impl<'ctx, 'a> IntCompiler<'ctx, 'a> {
    fn new(ctx: &'ctx Context, env: &'a SmtContext<'a>, exact_products: bool) -> Self {
        Self {
            ctx,
            env,
            exact_products,
            used_bv_bridge: false,
            var_map: BTreeMap::new(),
            sym_memo: BTreeMap::new(),
            bool_memo: BTreeMap::new(),
            euclid_memo: BTreeMap::new(),
            sym_euclid_memo: BTreeMap::new(),
            prod_memo: BTreeMap::new(),
            uninterp_map: BTreeMap::new(),
            bilinear_obligations: Vec::new(),
            aux_assertions: Vec::new(),
            fresh_seq: 0,
        }
    }

    fn fresh_int(&mut self, prefix: &str) -> Int<'ctx> {
        self.fresh_seq += 1;
        Int::new_const(self.ctx, format!("__{}_{}", prefix, self.fresh_seq))
    }

    fn get_or_declare_var(&mut self, name: &str) -> Int<'ctx> {
        if let Some(v) = self.var_map.get(name) {
            return v.clone();
        }
        let ast = Int::new_const(self.ctx, name);
        if name.starts_with("__f2i_") {
            self.aux_assertions
                .push(ast.ge(&Int::from_i64(self.ctx, 0)));
            self.aux_assertions
                .push(ast.le(&Int::from_i64(self.ctx, i64::from(i32::MAX))));
        } else if let Some((lo, hi)) = self.env.var_bounds.get(name).copied() {
            if let Ok(lo_a) = int_from_i128(self.ctx, lo) {
                self.aux_assertions.push(ast.ge(&lo_a));
            }
            if let Ok(hi_a) = int_from_i128(self.ctx, hi) {
                self.aux_assertions.push(ast.le(&hi_a));
            }
            if let Some(db) = self.env.contract.dims.get(name) {
                if db.divisible_by > 1 {
                    let q = self.fresh_int(&format!("dim_q_{}", name));
                    let div_i128 = i128::from(db.divisible_by);
                    let q_lo = (lo + div_i128 - 1).div_euclid(div_i128);
                    let q_hi = hi.div_euclid(div_i128);
                    if let Ok(qlo_a) = int_from_i128(self.ctx, q_lo) {
                        self.aux_assertions.push(q.ge(&qlo_a));
                    }
                    if let Ok(qhi_a) = int_from_i128(self.ctx, q_hi) {
                        self.aux_assertions.push(q.le(&qhi_a));
                    }
                    let dv = Int::from_i64(self.ctx, db.divisible_by);
                    self.aux_assertions
                        .push(ast._eq(&Int::mul(self.ctx, &[&dv, &q])));
                    self.euclid_memo.insert(
                        (SymExpr::Var(name.to_string()), db.divisible_by),
                        (q, Int::from_i64(self.ctx, 0)),
                    );
                }
            }
        }
        self.var_map.insert(name.to_string(), ast.clone());
        ast
    }

    fn has_known_zero_rem(&self, expr: &SymExpr, divisor: i64) -> bool {
        if divisor <= 1 {
            return true;
        }
        if (divisor as u64).is_power_of_two() && self.env.known_pow2_align(expr) >= divisor {
            return true;
        }
        if let SymExpr::Var(vn) = expr.strip_narrow() {
            if self
                .env
                .contract
                .dims
                .get(vn)
                .is_some_and(|db| db.divisible_by > 1 && db.divisible_by % divisor == 0)
            {
                return true;
            }
            if let Some(se) = self.env.scalar_exprs.get(vn) {
                return self.has_known_zero_rem(se, divisor);
            }
        }
        false
    }

    fn unwrap_scalar_expr<'b>(&'b self, mut expr: &'b SymExpr) -> &'b SymExpr {
        let mut depth = 0usize;
        while depth < 16 {
            expr = expr.strip_narrow();
            if let SymExpr::Var(vn) = expr {
                if !vn.starts_with("__f2i_") {
                    if let Some(se) = self.env.scalar_exprs.get(vn) {
                        expr = se;
                        depth += 1;
                        continue;
                    }
                }
            }
            if let SymExpr::Mod(inner, m) = expr {
                if *m > 0 {
                    if let Some((lo, hi)) = self.env.infer_bounds(inner) {
                        if lo >= 0 && hi < i128::from(*m) {
                            expr = inner;
                            depth += 1;
                            continue;
                        }
                    }
                }
            }
            break;
        }
        expr
    }

    fn decompose_euclid_const(
        &mut self,
        num_e: &SymExpr,
        divisor: i64,
    ) -> Result<(Int<'ctx>, Int<'ctx>), String> {
        if divisor <= 0 {
            return Err(format!("Non-positive Euclidean divisor {}", divisor));
        }
        let canon = self.unwrap_scalar_expr(num_e).clone();
        if divisor == 1 {
            let na = self.compile_sym(&canon)?;
            return Ok((na, Int::from_i64(self.ctx, 0)));
        }
        if let SymExpr::Var(ref vn) = canon {
            if let Some(db) = self.env.contract.dims.get(vn) {
                if db.divisible_by > 1 && db.divisible_by % divisor == 0 {
                    let _ = self.get_or_declare_var(vn);
                    if let Some((dim_q, _)) = self
                        .euclid_memo
                        .get(&(SymExpr::Var(vn.clone()), db.divisible_by))
                        .cloned()
                    {
                        let mult = db.divisible_by / divisor;
                        let q_scaled = if mult == 1 {
                            dim_q
                        } else {
                            let ma = Int::from_i64(self.ctx, mult);
                            Int::mul(self.ctx, &[&ma, &dim_q])
                        };
                        return Ok((q_scaled, Int::from_i64(self.ctx, 0)));
                    }
                }
            }
        }
        if let Some(bounds) = self.env.infer_bounds(&canon) {
            if bounds.0 >= 0 && bounds.1 < i128::from(divisor) {
                let na = self.compile_sym(&canon)?;
                return Ok((Int::from_i64(self.ctx, 0), na));
            }
            if bounds.0 == bounds.1 {
                let qv = bounds.0.div_euclid(i128::from(divisor));
                let rv = bounds.0.rem_euclid(i128::from(divisor));
                return Ok((int_from_i128(self.ctx, qv)?, int_from_i128(self.ctx, rv)?));
            }
        }
        let key = (canon.clone(), divisor);
        if let Some(pair) = self.euclid_memo.get(&key) {
            return Ok(pair.clone());
        }
        if let SymExpr::Add(ref l, ref r) = canon {
            if self.has_known_zero_rem(l, divisor) {
                let (ql, _) = self.decompose_euclid_const(l, divisor)?;
                let (qr, rr) = self.decompose_euclid_const(r, divisor)?;
                let q = Int::add(self.ctx, &[&ql, &qr]);
                self.euclid_memo.insert(key, (q.clone(), rr.clone()));
                return Ok((q, rr));
            }
            if self.has_known_zero_rem(r, divisor) {
                let (ql, rl) = self.decompose_euclid_const(l, divisor)?;
                let (qr, _) = self.decompose_euclid_const(r, divisor)?;
                let q = Int::add(self.ctx, &[&ql, &qr]);
                self.euclid_memo.insert(key, (q.clone(), rl.clone()));
                return Ok((q, rl));
            }
        }
        if let SymExpr::Sub(ref l, ref r) = canon {
            if self.has_known_zero_rem(r, divisor) {
                let (ql, rl) = self.decompose_euclid_const(l, divisor)?;
                let (qr, _) = self.decompose_euclid_const(r, divisor)?;
                let q = Int::sub(self.ctx, &[&ql, &qr]);
                self.euclid_memo.insert(key, (q.clone(), rl.clone()));
                return Ok((q, rl));
            }
            if self.has_known_zero_rem(l, divisor) {
                if let SymExpr::Const(c) = *self.unwrap_scalar_expr(r) {
                    let neg_c = -i128::from(c);
                    let (ql, _) = self.decompose_euclid_const(l, divisor)?;
                    let qc = int_from_i128(self.ctx, neg_c.div_euclid(i128::from(divisor)))?;
                    let rc = int_from_i128(self.ctx, neg_c.rem_euclid(i128::from(divisor)))?;
                    let q = Int::add(self.ctx, &[&ql, &qc]);
                    self.euclid_memo.insert(key, (q.clone(), rc.clone()));
                    return Ok((q, rc));
                }
            }
        }
        let na = self.compile_sym(&canon)?;
        if self.has_known_zero_rem(&canon, divisor) {
            let q = self.fresh_int(&format!("q_{}", divisor));
            let r = Int::from_i64(self.ctx, 0);
            let d_ast = Int::from_i64(self.ctx, divisor);
            let dq = Int::mul(self.ctx, &[&d_ast, &q]);
            self.aux_assertions.push(na._eq(&dq));
            self.euclid_memo.insert(key, (q.clone(), r.clone()));
            return Ok((q, r));
        }
        let q = self.fresh_int(&format!("q_{}", divisor));
        let r = self.fresh_int(&format!("r_{}", divisor));
        let d_ast = Int::from_i64(self.ctx, divisor);
        let dq = Int::mul(self.ctx, &[&d_ast, &q]);
        let rhs = Int::add(self.ctx, &[&dq, &r]);
        self.aux_assertions.push(na._eq(&rhs));
        self.aux_assertions.push(r.ge(&Int::from_i64(self.ctx, 0)));
        self.aux_assertions.push(r.lt(&d_ast));
        self.euclid_memo.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    fn decompose_euclid_sym(
        &mut self,
        num_e: &SymExpr,
        den_e: &SymExpr,
    ) -> Result<(Int<'ctx>, Int<'ctx>), String> {
        if let SymExpr::Const(c) = den_e.strip_narrow() {
            return self.decompose_euclid_const(num_e, *c);
        }
        let key = (num_e.strip_narrow().clone(), den_e.strip_narrow().clone());
        if let Some(pair) = self.sym_euclid_memo.get(&key) {
            return Ok(pair.clone());
        }
        let num_a = self.compile_sym(num_e)?;
        let den_a = self.compile_sym(den_e)?;
        let (n_lo, n_hi) = self
            .env
            .infer_bounds(num_e)
            .ok_or_else(|| format!("Unbounded numerator in symbolic division: {:?}", num_e))?;
        let (d_lo, d_hi) = self
            .env
            .infer_bounds(den_e)
            .ok_or_else(|| format!("Unbounded denominator in symbolic division: {:?}", den_e))?;
        let q = self.fresh_int("sym_q");
        let r = self.fresh_int("sym_r");
        let q_lo = if n_lo >= 0 { 0 } else { n_lo.min(-n_hi) };
        let q_hi = n_hi.abs().max(n_lo.abs());
        let q_lo_a = int_from_i128(self.ctx, q_lo)?;
        let q_hi_a = int_from_i128(self.ctx, q_hi)?;
        self.aux_assertions
            .push(den_a.ge(&Int::from_i64(self.ctx, 1)));
        self.aux_assertions.push(q.ge(&q_lo_a));
        self.aux_assertions.push(q.le(&q_hi_a));
        self.aux_assertions.push(r.ge(&Int::from_i64(self.ctx, 0)));
        self.aux_assertions.push(r.lt(&den_a));

        let prod_a = self.build_mccormick_ast(
            &q,
            &den_a,
            (q_lo, q_hi),
            (d_lo.max(1), d_hi.max(1)),
            &SymExpr::Var("__sym_q".to_string()),
            den_e,
        )?;
        let sum_a = Int::add(self.ctx, &[&prod_a, &r]);
        self.aux_assertions.push(num_a._eq(&sum_a));
        self.sym_euclid_memo.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    fn build_mccormick_ast(
        &mut self,
        x_ast: &Int<'ctx>,
        y_ast: &Int<'ctx>,
        x_bounds: (i128, i128),
        y_bounds: (i128, i128),
        lhs_e: &SymExpr,
        rhs_e: &SymExpr,
    ) -> Result<Int<'ctx>, String> {
        for (ep, ex, ey) in &self.bilinear_obligations {
            if (ex == x_ast && ey == y_ast) || (ex == y_ast && ey == x_ast) {
                return Ok(ep.clone());
            }
        }
        let (x_lo, x_hi) = x_bounds;
        let (y_lo, y_hi) = y_bounds;
        let x_span = if x_hi >= x_lo {
            x_hi.checked_sub(x_lo)
        } else {
            None
        };
        let y_span = if y_hi >= y_lo {
            y_hi.checked_sub(y_lo)
        } else {
            None
        };
        let small_side = match (x_span, y_span) {
            (Some(xs), Some(ys)) if xs <= 16 && xs <= ys => Some((x_ast, y_ast, x_lo, x_hi)),
            (_, Some(ys)) if ys <= 16 => Some((y_ast, x_ast, y_lo, y_hi)),
            (Some(xs), _) if xs <= 16 => Some((x_ast, y_ast, x_lo, x_hi)),
            _ => None,
        };
        if let Some((disc_ast, other_ast, lo, hi)) = small_side {
            let hi_c = int_from_i128(self.ctx, hi)?;
            let mut acc = if hi == 0 {
                Int::from_i64(self.ctx, 0)
            } else if hi == 1 {
                other_ast.clone()
            } else {
                Int::mul(self.ctx, &[&hi_c, other_ast])
            };
            let mut k = hi;
            while k > lo {
                k -= 1;
                let kc = int_from_i128(self.ctx, k)?;
                let term = if k == 0 {
                    Int::from_i64(self.ctx, 0)
                } else if k == 1 {
                    other_ast.clone()
                } else {
                    Int::mul(self.ctx, &[&kc, other_ast])
                };
                acc = disc_ast._eq(&kc).ite(&term, &acc);
            }
            let p = self.fresh_int("lin_prod");
            self.aux_assertions.push(p._eq(&acc));
            return Ok(p);
        }
        let p = self.fresh_int("mccormick_prod");

        let p00 = x_lo.checked_mul(y_lo).ok_or_else(|| {
            format!(
                "128-bit McCormick envelope overflow: {:?} * {:?}",
                lhs_e, rhs_e
            )
        })?;
        let p11 = x_hi.checked_mul(y_hi).ok_or_else(|| {
            format!(
                "128-bit McCormick envelope overflow: {:?} * {:?}",
                lhs_e, rhs_e
            )
        })?;
        let p10 = x_hi.checked_mul(y_lo).ok_or_else(|| {
            format!(
                "128-bit McCormick envelope overflow: {:?} * {:?}",
                lhs_e, rhs_e
            )
        })?;
        let p01 = x_lo.checked_mul(y_hi).ok_or_else(|| {
            format!(
                "128-bit McCormick envelope overflow: {:?} * {:?}",
                lhs_e, rhs_e
            )
        })?;

        let p_lo = p00.min(p11).min(p10).min(p01);
        let p_hi = p00.max(p11).max(p10).max(p01);

        self.aux_assertions
            .push(p.ge(&int_from_i128(self.ctx, p_lo)?));
        self.aux_assertions
            .push(p.le(&int_from_i128(self.ctx, p_hi)?));

        let xlo_a = int_from_i128(self.ctx, x_lo)?;
        let xhi_a = int_from_i128(self.ctx, x_hi)?;
        let ylo_a = int_from_i128(self.ctx, y_lo)?;
        let yhi_a = int_from_i128(self.ctx, y_hi)?;

        let plane = |ax: &Int<'ctx>, ay: &Int<'ctx>, c: i128| -> Result<Int<'ctx>, String> {
            let t1 = Int::mul(self.ctx, &[ax, y_ast]);
            let t2 = Int::mul(self.ctx, &[ay, x_ast]);
            let s12 = Int::add(self.ctx, &[&t1, &t2]);
            let ca = int_from_i128(self.ctx, c)?;
            Ok(Int::sub(self.ctx, &[&s12, &ca]))
        };

        self.aux_assertions.push(p.ge(&plane(&xlo_a, &ylo_a, p00)?));
        self.aux_assertions.push(p.ge(&plane(&xhi_a, &yhi_a, p11)?));
        self.aux_assertions.push(p.le(&plane(&xhi_a, &ylo_a, p10)?));
        self.aux_assertions.push(p.le(&plane(&xlo_a, &yhi_a, p01)?));

        if self.exact_products {
            self.aux_assertions
                .push(p._eq(&Int::mul(self.ctx, &[x_ast, y_ast])));
        } else {
            let zero = Int::from_i64(self.ctx, 0);
            let one = Int::from_i64(self.ctx, 1);
            self.aux_assertions
                .push(x_ast._eq(&zero).implies(&p._eq(&zero)));
            self.aux_assertions
                .push(y_ast._eq(&zero).implies(&p._eq(&zero)));
            self.aux_assertions
                .push(x_ast._eq(&one).implies(&p._eq(y_ast)));
            self.aux_assertions
                .push(y_ast._eq(&one).implies(&p._eq(x_ast)));
            let both_pos = Bool::and(self.ctx, &[&x_ast.ge(&one), &y_ast.ge(&one)]);
            let ge_both = Bool::and(self.ctx, &[&p.ge(x_ast), &p.ge(y_ast)]);
            self.aux_assertions.push(both_pos.implies(&ge_both));
        }

        self.bilinear_obligations
            .push((p.clone(), x_ast.clone(), y_ast.clone()));
        Ok(p)
    }

    fn emit_shared_factor_axioms(&mut self) {
        if self.exact_products {
            return;
        }
        let one = Int::from_i64(self.ctx, 1);
        let n = self.bilinear_obligations.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let (p1, x1a, y1a) = &self.bilinear_obligations[i];
                let (p2, x2a, y2a) = &self.bilinear_obligations[j];
                let shared = if y1a == y2a {
                    Some((
                        y1a.clone(),
                        x1a.clone(),
                        x2a.clone(),
                        p1.clone(),
                        p2.clone(),
                    ))
                } else if x1a == x2a {
                    Some((
                        x1a.clone(),
                        y1a.clone(),
                        y2a.clone(),
                        p1.clone(),
                        p2.clone(),
                    ))
                } else if x1a == y2a {
                    Some((
                        x1a.clone(),
                        y1a.clone(),
                        x2a.clone(),
                        p1.clone(),
                        p2.clone(),
                    ))
                } else if y1a == x2a {
                    Some((
                        y1a.clone(),
                        x1a.clone(),
                        y2a.clone(),
                        p1.clone(),
                        p2.clone(),
                    ))
                } else {
                    None
                };
                if let Some((yf, a1, a2, pa1, pa2)) = shared {
                    self.aux_assertions
                        .push(a1._eq(&a2).implies(&pa1._eq(&pa2)));
                    let d12 = Int::sub(self.ctx, &[&a1, &a2]);
                    let dp12 = Int::sub(self.ctx, &[&pa1, &pa2]);
                    let c12 = Bool::and(self.ctx, &[&yf.ge(&one), &d12.ge(&one)]);
                    self.aux_assertions.push(c12.implies(&dp12.ge(&yf)));

                    let d21 = Int::sub(self.ctx, &[&a2, &a1]);
                    let dp21 = Int::sub(self.ctx, &[&pa2, &pa1]);
                    let c21 = Bool::and(self.ctx, &[&yf.ge(&one), &d21.ge(&one)]);
                    self.aux_assertions.push(c21.implies(&dp21.ge(&yf)));
                }
            }
        }
    }

    fn bilinear_is_exact(&self, model: &z3::Model<'ctx>) -> bool {
        if self.exact_products {
            return true;
        }
        for (p, x, y) in &self.bilinear_obligations {
            let pv = eval_int_ast_i128(model, p);
            let xv = eval_int_ast_i128(model, x);
            let yv = eval_int_ast_i128(model, y);
            let xyv = match (xv, yv) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
            if pv.is_none() || pv != xyv {
                return false;
            }
        }
        true
    }

    fn compile_bv_bridge_op(
        &mut self,
        l: &SymExpr,
        r: &SymExpr,
        la: &Int<'ctx>,
        rb: &Int<'ctx>,
        op: fn(&BV<'ctx>, &BV<'ctx>) -> BV<'ctx>,
    ) -> Int<'ctx> {
        self.used_bv_bridge = true;
        let bl = self.env.infer_bounds(l);
        let br = self.env.infer_bounds(r);
        if let (Some((llo, lhi)), Some((rlo, rhi))) = (bl, br) {
            if llo >= 0 && rlo >= 0 && lhi < (1i128 << 30) && rhi < (1i128 << 30) {
                let max_v = lhi.max(rhi) as u64;
                let mut width = 1u32;
                while width < 31 && (1u64 << width) <= max_v {
                    width += 1;
                }
                let lbv = BV::from_int(la, width);
                let rbv = BV::from_int(rb, width);
                let obv = op(&lbv, &rbv);
                return Int::from_bv(&obv, false);
            }
        }
        let lbv = BV::from_int(la, 64);
        let rbv = BV::from_int(rb, 64);
        let obv = op(&lbv, &rbv);
        Int::from_bv(&obv, true)
    }

    fn collect_mul_factors(&self, expr: &SymExpr, scale: &mut i128, factors: &mut Vec<SymExpr>) {
        match expr {
            SymExpr::Const(c) => {
                *scale = scale.saturating_mul(i128::from(*c));
            }
            SymExpr::NarrowCast { expr: inner, .. } => {
                self.collect_mul_factors(inner, scale, factors);
            }
            SymExpr::Var(vn) => {
                if !vn.starts_with("__f2i_") {
                    if let Some(se) = self.env.scalar_exprs.get(vn) {
                        self.collect_mul_factors(se, scale, factors);
                        return;
                    }
                }
                factors.push(SymExpr::Var(vn.clone()));
            }
            SymExpr::Mul(l, r) => {
                self.collect_mul_factors(l, scale, factors);
                self.collect_mul_factors(r, scale, factors);
            }
            other => {
                factors.push(other.clone());
            }
        }
    }

    fn try_compile_const_bitand(
        &mut self,
        x: &SymExpr,
        x_ast: &Int<'ctx>,
        m: i64,
    ) -> Result<Option<Int<'ctx>>, String> {
        if m == 0 {
            return Ok(Some(Int::from_i64(self.ctx, 0)));
        }
        if m == -1 {
            return Ok(Some(x_ast.clone()));
        }
        if m < 0 && ((-m) as u64).is_power_of_two() {
            let (_, rem) = self.decompose_euclid_const(x, -m)?;
            return Ok(Some(Int::sub(self.ctx, &[x_ast, &rem])));
        }
        if m > 0 {
            let mu = m as u64;
            let tz = mu.trailing_zeros();
            if tz < 62 {
                let shifted = mu >> tz;
                if shifted < u64::MAX && (shifted + 1).is_power_of_two() {
                    let ones = (shifted + 1).trailing_zeros();
                    let top_bit = tz + ones;
                    if top_bit <= 62 {
                        let cap = 1i64 << top_bit;
                        let low_top = match self.env.infer_bounds(x) {
                            Some((lo, hi)) if lo >= 0 && hi < i128::from(cap) => x_ast.clone(),
                            _ => self.decompose_euclid_const(x, cap)?.1,
                        };
                        if tz == 0 {
                            return Ok(Some(low_top));
                        }
                        let rem = self.decompose_euclid_const(x, 1i64 << tz)?.1;
                        return Ok(Some(Int::sub(self.ctx, &[&low_top, &rem])));
                    }
                }
            }
        }
        Ok(None)
    }

    fn compile_sym(&mut self, expr: &SymExpr) -> Result<Int<'ctx>, String> {
        if let Some(cached) = self.sym_memo.get(expr) {
            return Ok(cached.clone());
        }
        let built = match expr {
            SymExpr::Const(v) => Int::from_i64(self.ctx, *v),
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    self.get_or_declare_var(n)
                } else if let Some(se) = self.env.scalar_exprs.get(n) {
                    self.compile_sym(se)?
                } else if !self.env.allowed_symbols.contains(n) {
                    return Err(format!(
                        "Unbound symbolic identifier '{}' outside closed contract environment",
                        n
                    ));
                } else {
                    self.get_or_declare_var(n)
                }
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.compile_sym(inner)?,
            SymExpr::Add(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                Int::add(self.ctx, &[&la, &rb])
            }
            SymExpr::Sub(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                Int::sub(self.ctx, &[&la, &rb])
            }
            SymExpr::Mul(_, _) => {
                let mut scale: i128 = 1;
                let mut factors: Vec<SymExpr> = Vec::new();
                self.collect_mul_factors(expr, &mut scale, &mut factors);
                let mut factor_asts: Vec<(SymExpr, Int<'ctx>)> = Vec::with_capacity(factors.len());
                factors.sort();
                for f in factors {
                    let fa = self.compile_sym(&f)?;
                    factor_asts.push((f, fa));
                }
                if scale == 0 || factor_asts.is_empty() {
                    int_from_i128(self.ctx, if scale == 0 { 0 } else { scale })?
                } else {
                    let mut iter = factor_asts.into_iter();
                    let (mut acc_expr, mut acc_ast) = match iter.next() {
                        Some(pair) => pair,
                        None => return int_from_i128(self.ctx, scale),
                    };
                    for (next_expr, next_ast) in iter {
                        let key = if acc_expr <= next_expr {
                            (acc_expr.clone(), next_expr.clone())
                        } else {
                            (next_expr.clone(), acc_expr.clone())
                        };
                        let p = if let Some(cached_p) = self.prod_memo.get(&key) {
                            cached_p.clone()
                        } else {
                            match (
                                self.env.infer_bounds(&acc_expr),
                                self.env.infer_bounds(&next_expr),
                            ) {
                                (Some(bl), Some(br)) => {
                                    let built_p = self.build_mccormick_ast(
                                        &acc_ast, &next_ast, bl, br, &acc_expr, &next_expr,
                                    )?;
                                    self.prod_memo.insert(key, built_p.clone());
                                    built_p
                                }
                                _ if self.exact_products => {
                                    let built_p = Int::mul(self.ctx, &[&acc_ast, &next_ast]);
                                    self.prod_memo.insert(key, built_p.clone());
                                    built_p
                                }
                                _ => {
                                    return Err(format!(
                                        "Unbounded symbolic product: {:?} * {:?}",
                                        acc_expr, next_expr
                                    ));
                                }
                            }
                        };
                        acc_ast = p;
                        acc_expr = SymExpr::Mul(Box::new(acc_expr), Box::new(next_expr));
                    }
                    if scale == 1 {
                        acc_ast
                    } else {
                        let sa = int_from_i128(self.ctx, scale)?;
                        Int::mul(self.ctx, &[&sa, &acc_ast])
                    }
                }
            }
            SymExpr::FloorDiv(n, d) => self.decompose_euclid_const(n, *d)?.0,
            SymExpr::Mod(n, d) => {
                if *d > 0 {
                    if self.has_known_zero_rem(n, *d) {
                        Int::from_i64(self.ctx, 0)
                    } else {
                        self.decompose_euclid_const(n, *d)?.1
                    }
                } else {
                    return Err(format!("Non-positive Euclidean divisor {}", d));
                }
            }
            SymExpr::SymDiv(n, d) => self.decompose_euclid_sym(n, d)?.0,
            SymExpr::SymMod(n, d) => self.decompose_euclid_sym(n, d)?.1,
            SymExpr::CeilDiv(n, d) => {
                if *d > 0 && self.has_known_zero_rem(n, *d) {
                    self.decompose_euclid_const(n, *d)?.0
                } else {
                    let (q, r) = self.decompose_euclid_const(n, *d)?;
                    let zero = Int::from_i64(self.ctx, 0);
                    let one = Int::from_i64(self.ctx, 1);
                    let q1 = Int::add(self.ctx, &[&q, &one]);
                    r._eq(&zero).ite(&q, &q1)
                }
            }
            SymExpr::AlignUp(e, a) => {
                if *a <= 1 || self.has_known_zero_rem(e, *a) {
                    self.compile_sym(e)?
                } else {
                    let (q, r) = self.decompose_euclid_const(e, *a)?;
                    let zero = Int::from_i64(self.ctx, 0);
                    let one = Int::from_i64(self.ctx, 1);
                    let aa = Int::from_i64(self.ctx, *a);
                    let q1 = Int::add(self.ctx, &[&q, &one]);
                    let t0 = Int::mul(self.ctx, &[&aa, &q]);
                    let t1 = Int::mul(self.ctx, &[&aa, &q1]);
                    r._eq(&zero).ite(&t0, &t1)
                }
            }
            SymExpr::BitAnd(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                if let SymExpr::Const(m) = r.strip_narrow() {
                    if let Some(res) = self.try_compile_const_bitand(l, &la, *m)? {
                        return Ok(res);
                    }
                }
                if let SymExpr::Const(m) = l.strip_narrow() {
                    if let Some(res) = self.try_compile_const_bitand(r, &rb, *m)? {
                        return Ok(res);
                    }
                }
                let align_l = self.env.known_pow2_align(l);
                let align_r = self.env.known_pow2_align(r);
                if let (Some((llo, lhi)), Some((rlo, rhi))) =
                    (self.env.infer_bounds(l), self.env.infer_bounds(r))
                {
                    if llo >= 0
                        && rlo >= 0
                        && ((align_l >= 2 && rhi < i128::from(align_l))
                            || (align_r >= 2 && lhi < i128::from(align_r)))
                    {
                        return Ok(Int::from_i64(self.ctx, 0));
                    }
                }
                self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvand)
            }
            SymExpr::BitOr(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                let align_l = self.env.known_pow2_align(l);
                let align_r = self.env.known_pow2_align(r);
                if let (Some((llo, lhi)), Some((rlo, rhi))) =
                    (self.env.infer_bounds(l), self.env.infer_bounds(r))
                {
                    if llo >= 0 && rlo >= 0 {
                        if lhi == 0 {
                            return Ok(rb);
                        }
                        if rhi == 0 {
                            return Ok(la);
                        }
                        if (align_l >= 2 && rhi < i128::from(align_l))
                            || (align_r >= 2 && lhi < i128::from(align_r))
                        {
                            return Ok(Int::add(self.ctx, &[&la, &rb]));
                        }
                    }
                }
                self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvor)
            }
            SymExpr::BitXor(l, r) => {
                let la = self.compile_sym(l)?;
                let rb = self.compile_sym(r)?;
                let align_l = self.env.known_pow2_align(l);
                let align_r = self.env.known_pow2_align(r);
                if let (Some((llo, lhi)), Some((rlo, rhi))) =
                    (self.env.infer_bounds(l), self.env.infer_bounds(r))
                {
                    if llo >= 0 && rlo >= 0 {
                        if lhi == 0 {
                            return Ok(rb);
                        }
                        if rhi == 0 {
                            return Ok(la);
                        }
                        if (align_l >= 2 && rhi < i128::from(align_l))
                            || (align_r >= 2 && lhi < i128::from(align_r))
                        {
                            return Ok(Int::add(self.ctx, &[&la, &rb]));
                        }
                    }
                }
                self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvxor)
            }
            SymExpr::BitShl(l, r) => {
                let la = self.compile_sym(l)?;
                if let SymExpr::Const(sh) = **r {
                    if sh == 0 {
                        return Ok(la);
                    }
                    if (1..=30).contains(&sh) {
                        let scale = Int::from_i64(self.ctx, 1i64 << sh);
                        return Ok(Int::mul(self.ctx, &[&scale, &la]));
                    }
                }
                let rb = self.compile_sym(r)?;
                self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvshl)
            }
            SymExpr::BitShr(l, r) => {
                let la = self.compile_sym(l)?;
                let l_nonneg = self.env.infer_bounds(l).is_some_and(|(lo, _)| lo >= 0);
                if let SymExpr::Const(sh) = **r {
                    if sh == 0 {
                        return Ok(la);
                    }
                    if l_nonneg && (1..=30).contains(&sh) {
                        return Ok(self.decompose_euclid_const(l, 1i64 << sh)?.0);
                    }
                }
                let rb = self.compile_sym(r)?;
                if l_nonneg {
                    self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvlshr)
                } else {
                    self.compile_bv_bridge_op(l, r, &la, &rb, BV::bvashr)
                }
            }
            SymExpr::UninterpretedLoad { tensor, index } => {
                let key = (tensor.clone(), (**index).clone());
                if let Some(existing) = self.uninterp_map.get(&key) {
                    return Ok(existing.clone());
                }
                let _ = self.compile_sym(index)?;
                let sym = self.fresh_int(&format!("load_{}", tensor));
                if let Some(dom) = self
                    .env
                    .contract
                    .tensors
                    .get(tensor)
                    .and_then(|tb| tb.index_domain.as_ref())
                {
                    let min_e = parse_contract_expr(&dom.min_expr)?;
                    let max_e = parse_contract_expr(&dom.max_exclusive_dim)?;
                    let min_a = self.compile_sym(&min_e)?;
                    let max_a = self.compile_sym(&max_e)?;
                    self.aux_assertions.push(sym.ge(&min_a));
                    self.aux_assertions.push(sym.lt(&max_a));
                } else {
                    self.aux_assertions
                        .push(sym.ge(&Int::from_i64(self.ctx, i64::from(i32::MIN))));
                    self.aux_assertions
                        .push(sym.le(&Int::from_i64(self.ctx, i64::from(i32::MAX))));
                }
                self.uninterp_map.insert(key, sym.clone());
                sym
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cb = self.compile_bool(cond)?;
                let tv = self.compile_sym(then_val)?;
                let ev = self.compile_sym(else_val)?;
                let v_ite = self.fresh_int("ite");
                self.aux_assertions.push(v_ite._eq(&cb.ite(&tv, &ev)));
                v_ite
            }
            SymExpr::UnknownVal(_) => {
                return Err(format!(
                    "Non-lowerable expression in SMT context: {:?}",
                    expr
                ));
            }
        };
        self.sym_memo.insert(expr.clone(), built.clone());
        Ok(built)
    }

    fn compile_bool(&mut self, bexpr: &BoolExpr) -> Result<Bool<'ctx>, String> {
        if let Some(cached) = self.bool_memo.get(bexpr) {
            return Ok(cached.clone());
        }
        let built = match bexpr {
            BoolExpr::Lit(v) => Bool::from_bool(self.ctx, *v),
            BoolExpr::Not(a) => self.compile_bool(a)?.not(),
            BoolExpr::And(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                Bool::and(self.ctx, &[&la, &rb])
            }
            BoolExpr::Or(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                Bool::or(self.ctx, &[&la, &rb])
            }
            BoolExpr::Xor(l, r) => {
                let la = self.compile_bool(l)?;
                let rb = self.compile_bool(r)?;
                la.xor(&rb)
            }
            BoolExpr::Cmp { op, lhs, rhs } => {
                let la = self.compile_sym(lhs)?;
                let rb = self.compile_sym(rhs)?;
                match op {
                    CmpOp::Eq => la._eq(&rb),
                    CmpOp::Ne => la._eq(&rb).not(),
                    CmpOp::Lt => la.lt(&rb),
                    CmpOp::Le => la.le(&rb),
                    CmpOp::Gt => la.gt(&rb),
                    CmpOp::Ge => la.ge(&rb),
                }
            }
            BoolExpr::Var(v) | BoolExpr::UnknownPred(v) => {
                return Err(format!("Unresolved predicate '{}' in SMT context", v));
            }
        };
        self.bool_memo.insert(bexpr.clone(), built.clone());
        Ok(built)
    }
}
