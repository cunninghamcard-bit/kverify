use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::StorageInputWitness;
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, collect_sym_vars, parse_contract_expr, BoolExpr,
    CmpOp, SymExpr, ValueExpr,
};
use kverify_middle::model::AnalyzedKernel;
use z3::ast::{Ast, Bool, Int, BV};
use z3::{Config, Context, Params, SatResult, Solver};

fn load_bounds(bits: u8, signed: bool) -> Option<(i128, i128)> {
    if !(1..=64).contains(&bits) {
        return None;
    }
    let limit = 1i128 << (bits - u8::from(signed));
    Some((if signed { -limit } else { 0 }, limit - 1))
}

pub fn is_opaque_sym_var(name: &str) -> bool {
    name.starts_with("__f2i_")
        || name.starts_with("__ub_int_")
        || name.starts_with("__bitcast_int_")
        || name.starts_with("__while_int_")
        || name.starts_with("__loop_sel_")
}

pub fn suffix_opaque_vars_sym(expr: &SymExpr, suffix: &str) -> SymExpr {
    match expr {
        SymExpr::Var(n) if is_opaque_sym_var(n) && !n.contains('@') => {
            SymExpr::Var(format!("{n}{suffix}"))
        }
        SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_) => expr.clone(),
        SymExpr::TruncBits { expr: e, bits } => SymExpr::TruncBits {
            expr: Box::new(suffix_opaque_vars_sym(e, suffix)),
            bits: *bits,
        },
        SymExpr::ZeroExt { expr: e, bits } => SymExpr::ZeroExt {
            expr: Box::new(suffix_opaque_vars_sym(e, suffix)),
            bits: *bits,
        },
        SymExpr::SignExt { expr: e, bits } => SymExpr::SignExt {
            expr: Box::new(suffix_opaque_vars_sym(e, suffix)),
            bits: *bits,
        },
        SymExpr::Add(l, r) => SymExpr::Add(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::Sub(l, r) => SymExpr::Sub(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::Mul(l, r) => SymExpr::Mul(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::FloorDiv(e, d) => {
            SymExpr::FloorDiv(Box::new(suffix_opaque_vars_sym(e, suffix)), *d)
        }
        SymExpr::CeilDiv(e, d) => SymExpr::CeilDiv(Box::new(suffix_opaque_vars_sym(e, suffix)), *d),
        SymExpr::Mod(e, d) => SymExpr::Mod(Box::new(suffix_opaque_vars_sym(e, suffix)), *d),
        SymExpr::SignedDiv(l, r) => SymExpr::SignedDiv(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::SignedRem(l, r) => SymExpr::SignedRem(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::SymDiv(l, r) => SymExpr::SymDiv(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::SymMod(l, r) => SymExpr::SymMod(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::AlignUp(e, a) => SymExpr::AlignUp(Box::new(suffix_opaque_vars_sym(e, suffix)), *a),
        SymExpr::BitAnd(l, r) => SymExpr::BitAnd(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::BitOr(l, r) => SymExpr::BitOr(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::BitXor(l, r) => SymExpr::BitXor(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::BitShl(l, r) => SymExpr::BitShl(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::BitShr(l, r) => SymExpr::BitShr(
            Box::new(suffix_opaque_vars_sym(l, suffix)),
            Box::new(suffix_opaque_vars_sym(r, suffix)),
        ),
        SymExpr::UninterpretedLoad {
            tensor,
            index,
            bits,
            signed,
        } => SymExpr::UninterpretedLoad {
            tensor: tensor.clone(),
            index: Box::new(suffix_opaque_vars_sym(index, suffix)),
            bits: *bits,
            signed: *signed,
        },
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => SymExpr::Ite {
            cond: Box::new(suffix_opaque_vars_bool(cond, suffix)),
            then_val: Box::new(suffix_opaque_vars_sym(then_val, suffix)),
            else_val: Box::new(suffix_opaque_vars_sym(else_val, suffix)),
        },
    }
}

pub fn suffix_opaque_vars_bool(bexpr: &BoolExpr, suffix: &str) -> BoolExpr {
    match bexpr {
        BoolExpr::Lit(_) | BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => bexpr.clone(),
        BoolExpr::FpCmp { .. } => bexpr.clone(),
        BoolExpr::Not(a) => BoolExpr::Not(Box::new(suffix_opaque_vars_bool(a, suffix))),
        BoolExpr::And(l, r) => BoolExpr::And(
            Box::new(suffix_opaque_vars_bool(l, suffix)),
            Box::new(suffix_opaque_vars_bool(r, suffix)),
        ),
        BoolExpr::Or(l, r) => BoolExpr::Or(
            Box::new(suffix_opaque_vars_bool(l, suffix)),
            Box::new(suffix_opaque_vars_bool(r, suffix)),
        ),
        BoolExpr::Xor(l, r) => BoolExpr::Xor(
            Box::new(suffix_opaque_vars_bool(l, suffix)),
            Box::new(suffix_opaque_vars_bool(r, suffix)),
        ),
        BoolExpr::Cmp { op, lhs, rhs } => BoolExpr::Cmp {
            op: *op,
            lhs: Box::new(suffix_opaque_vars_sym(lhs, suffix)),
            rhs: Box::new(suffix_opaque_vars_sym(rhs, suffix)),
        },
    }
}

fn implicit_int_domain_i128(name: &str) -> (i128, i128) {
    if name.starts_with("__f2i_u32_") {
        (0, 4_294_967_040)
    } else if name.starts_with("__f2i_s32_") {
        (-2_147_483_648, 2_147_483_520)
    } else if name.starts_with("__f2i_s64_") {
        (-9_223_372_036_854_775_808, 9_223_371_487_098_961_920)
    } else if name.starts_with("__f2i_u64_") {
        (0, 18_446_742_974_197_923_840)
    } else if name.starts_with("__loop_sel_b_")
        || name.starts_with("__ub_int_u1_")
        || name.starts_with("__f2i_cmpf_")
    {
        (0, 1)
    } else if name.starts_with("__loop_sel_k_") {
        (0, i128::from(i32::MAX))
    } else if name.starts_with("__ub_int_u8_") {
        (0, i128::from(u8::MAX))
    } else if name.starts_with("__ub_int_s8_") {
        (i128::from(i8::MIN), i128::from(i8::MAX))
    } else if name.starts_with("__ub_int_u16_") {
        (0, i128::from(u16::MAX))
    } else if name.starts_with("__ub_int_s16_") {
        (i128::from(i16::MIN), i128::from(i16::MAX))
    } else if name.starts_with("__ub_int_u32_") {
        (0, i128::from(u32::MAX))
    } else if name.starts_with("__ub_int_s32_") {
        (i128::from(i32::MIN), i128::from(i32::MAX))
    } else if name.starts_with("__ub_int_u64_") {
        (0, i128::from(u64::MAX))
    } else if name.starts_with("__ub_int_s64_")
        || name.starts_with("__bitcast_int_")
        || name.starts_with("__while_int_")
    {
        (i128::from(i64::MIN), i128::from(i64::MAX))
    } else {
        (i128::from(i32::MIN), i128::from(i32::MAX))
    }
}

fn sym_const_from_i128_f2i(val: i128) -> Option<SymExpr> {
    if let Ok(iv) = i64::try_from(val) {
        return Some(SymExpr::Const(iv));
    }
    if val >= 0 && val <= i128::from(u64::MAX) {
        let uv = val as u64;
        let half = (uv >> 1) as i64;
        let rem = (uv & 1) as i64;
        return Some(SymExpr::add(
            SymExpr::mul(SymExpr::Const(half), SymExpr::Const(2)),
            SymExpr::Const(rem),
        ));
    }
    None
}

fn f32_ulp_gap_exclusion(name: &str, raw_i64: i64) -> Option<BoolExpr> {
    let val: i128 = if name.starts_with("__f2i_u64_") {
        i128::from(raw_i64 as u64)
    } else {
        i128::from(raw_i64)
    };
    let (dom_lo, dom_hi) = implicit_int_domain_i128(name);
    if val < dom_lo || val > dom_hi {
        let target = sym_const_from_i128_f2i(val)?;
        return Some(BoolExpr::cmp(
            CmpOp::Ne,
            SymExpr::Var(name.to_string()),
            target,
        ));
    }
    let abs_k: u128 = val.unsigned_abs();
    let exact_cap: u128 = 1u128 << 24;
    if abs_k <= exact_cap {
        return None;
    }
    let bit_len = u128::BITS - abs_k.leading_zeros();
    let shift = bit_len - 24;
    if shift > 40 {
        let target = sym_const_from_i128_f2i(val)?;
        return Some(BoolExpr::cmp(
            CmpOp::Ne,
            SymExpr::Var(name.to_string()),
            target,
        ));
    }
    let step_u: u128 = 1u128 << shift;
    if (abs_k & (step_u - 1)) == 0 {
        return None;
    }
    let step_i64 = 1i64 << shift;
    let v_sym = SymExpr::Var(name.to_string());
    let aligned = BoolExpr::cmp(
        CmpOp::Eq,
        SymExpr::Mod(Box::new(v_sym.clone()), step_i64),
        SymExpr::Const(0),
    );
    if val >= 0 {
        let oct_lo = (1u128 << (23 + shift)) as i128;
        let oct_lo_e = sym_const_from_i128_f2i(oct_lo)?;
        Some(BoolExpr::or(
            BoolExpr::cmp(CmpOp::Lt, v_sym, oct_lo_e),
            aligned,
        ))
    } else {
        let neg_oct_hi = -((1u128 << (23 + shift)) as i128);
        let neg_oct_hi_e = sym_const_from_i128_f2i(neg_oct_hi)?;
        Some(BoolExpr::or(
            BoolExpr::cmp(CmpOp::Gt, v_sym, neg_oct_hi_e),
            aligned,
        ))
    }
}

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
    cert_entries: Vec<String>,
    obligation_count: usize,
    pub failed_static: usize,
    pub record_transcript: bool,
    pub obligation_group: &'static str,
}

impl Z3Process {
    pub fn spawn(record_transcript: bool) -> Result<Self, String> {
        Ok(Self {
            cert_entries: Vec::new(),
            obligation_count: 0,
            failed_static: 0,
            record_transcript,
            obligation_group: "contract",
        })
    }

    pub fn snapshot(&self) -> (usize, usize, usize) {
        (
            self.cert_entries.len(),
            self.obligation_count,
            self.failed_static,
        )
    }

    pub fn restore(&mut self, snap: (usize, usize, usize)) {
        self.cert_entries.truncate(snap.0);
        self.obligation_count = snap.1;
        self.failed_static = snap.2;
    }

    pub fn probe(
        &mut self,
        query: impl FnOnce(&mut Self) -> Result<SatOutcome, String>,
    ) -> Result<SatOutcome, String> {
        let first_len = self.cert_entries.len();
        let first_obs = self.obligation_count;
        let outcome = query(self)?;
        if matches!(outcome, SatOutcome::Sat(_)) {
            self.cert_entries.truncate(first_len);
            self.obligation_count = first_obs;
            self.record("reachable auxiliary");
        }
        Ok(outcome)
    }

    pub fn probe_seed(
        &mut self,
        query: impl FnOnce(&mut Self) -> Result<SatOutcome, String>,
    ) -> Result<SatOutcome, String> {
        let first_len = self.cert_entries.len();
        let first_obs = self.obligation_count;
        let outcome = query(self)?;
        self.cert_entries.truncate(first_len);
        self.obligation_count = first_obs;
        if matches!(outcome, SatOutcome::Sat(_)) {
            self.record("reachable auxiliary");
        }
        Ok(outcome)
    }

    pub fn record(&mut self, status: &str) {
        if self.record_transcript {
            self.cert_entries
                .push(format!("; context {} {status}\n", self.obligation_group));
        }
    }

    pub fn push_cert(&mut self, block: String, unsat: bool) {
        if self.record_transcript {
            self.obligation_count += 1;
            let id = self.obligation_count;
            let expected = if unsat { "unsat" } else { "sat" };
            let grp = self.obligation_group;
            self.cert_entries.push(format!(
                "; obligation {id} {grp} smt_{expected}\n; query {id} {grp} expected {expected}\n{block}"
            ));
        }
    }

    pub fn export_certificate(&self) -> String {
        format!(
            "; obligations {}\n{}",
            self.obligation_count,
            self.cert_entries.concat()
        )
    }
}

pub fn f32_bits_to_smt2(bits: u32) -> String {
    let sign = (bits >> 31) & 1;
    let exp = (bits >> 23) & 0xff;
    let sig = bits & 0x007f_ffff;
    format!("(fp #b{} #x{:02x} #b{:023b})", sign, exp, sig)
}

pub fn sanitize_smt2_script_with_solver(raw: &str, exact_nia: bool) -> String {
    let solver_id = if exact_nia { 6 } else { 2 };
    let mut block = format!("(reset)\n(set-option :smt.arith.solver {solver_id})\n");
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty()
            || t == "(reset)"
            || t == "(check-sat)"
            || matches!(t, "(pb2bv-model-converter)" | "pb2bv-model-converter")
        {
            continue;
        }
        block.push_str(line);
        block.push('\n');
    }
    block.push_str("(check-sat)\n");
    block
}

pub fn sanitize_smt2_script(raw: &str) -> String {
    sanitize_smt2_script_with_solver(raw, false)
}

fn compute_rlimit_steps(budget_units: u32, is_bitblasted: bool) -> u32 {
    let scale = if is_bitblasted { 4_000 } else { 10_000 };
    let floor = if is_bitblasted { 400_000 } else { 100_000 };
    budget_units.saturating_mul(scale).max(floor)
}

pub fn make_isolated_z3_context_with_budget(budget_units: u32, is_bitblasted: bool) -> Context {
    let rlimit_steps = compute_rlimit_steps(budget_units, is_bitblasted).saturating_add(500_000);
    let mut cfg = Config::new();
    cfg.set_model_generation(true);
    cfg.set_param_value("rlimit", &rlimit_steps.to_string());
    Context::new(&cfg)
}

pub fn format_assertions_certificate<'ctx>(
    z3_ctx: &'ctx Context,
    assertions: &[Bool<'ctx>],
    exact_nia: bool,
) -> String {
    let printer = Solver::new(z3_ctx);
    for assertion in assertions {
        printer.assert(assertion);
    }
    sanitize_smt2_script_with_solver(&printer.to_string(), exact_nia)
}

fn parse_decl_sort<'ctx>(z3_ctx: &'ctx Context, sort_raw: &str) -> Option<z3::Sort<'ctx>> {
    match sort_raw {
        "Int" => Some(z3::Sort::int(z3_ctx)),
        "Bool" => Some(z3::Sort::bool(z3_ctx)),
        "Real" => Some(z3::Sort::real(z3_ctx)),
        "Float32" | "(_ FloatingPoint 8 24)" => Some(z3::Sort::float32(z3_ctx)),
        "Float64" | "(_ FloatingPoint 11 53)" => Some(z3::Sort::double(z3_ctx)),
        _ => {
            if let Some(bv_sz) = sort_raw
                .strip_prefix("(_ BitVec ")
                .and_then(|s| s.strip_suffix(')'))
                .and_then(|s| s.trim().parse::<u32>().ok())
            {
                return Some(z3::Sort::bitvector(z3_ctx, bv_sz));
            }
            if let Some(fp_dims) = sort_raw
                .strip_prefix("(_ FloatingPoint ")
                .and_then(|s| s.strip_suffix(')'))
            {
                let mut parts = fp_dims.split_whitespace();
                let eb = parts.next()?.parse::<u32>().ok()?;
                let sb = parts.next()?.parse::<u32>().ok()?;
                if parts.next().is_none() {
                    return Some(z3::Sort::float(z3_ctx, eb, sb));
                }
            }
            None
        }
    }
}

pub fn specialize_sat<'ctx>(
    z3_ctx: &'ctx Context,
    mut script: String,
    model: &z3::Model<'ctx>,
) -> String {
    let mut pins = String::new();
    for line in script.lines() {
        let Some(rest) = line.trim().strip_prefix("(declare-fun ") else {
            continue;
        };
        let Some(rest) = rest.strip_suffix(')') else {
            continue;
        };
        let Some((sym_tok, sort_raw)) = rest.split_once(" () ") else {
            continue;
        };
        let sym = sym_tok.trim();
        let raw_name = match sym.strip_prefix('|').and_then(|s| s.strip_suffix('|')) {
            Some(inner) => inner,
            None => sym,
        };
        let Some(sort) = parse_decl_sort(z3_ctx, sort_raw.trim()) else {
            continue;
        };
        let term = z3::FuncDecl::new(z3_ctx, raw_name, &[], &sort).apply(&[]);
        if let Some(value) = model.get_const_interp(&term) {
            pins.push_str(&format!("(assert (= {sym} {value}))\n"));
        }
    }
    if let Some(idx) = script.rfind("(check-sat)") {
        script.insert_str(idx, &pins);
    }
    script
}

fn parse_z3_int_i128(raw: &str) -> Option<i128> {
    let t = raw.trim();
    if let Some(inner) = t.strip_prefix("(- ").and_then(|s| s.strip_suffix(')')) {
        let mag = inner.trim().parse::<i128>().ok()?;
        return mag.checked_neg();
    }
    t.parse::<i128>().ok()
}

pub fn configure_solver_budget<'ctx>(
    solver: &Solver<'ctx>,
    z3_ctx: &'ctx Context,
    budget_units: u32,
    is_bitblasted: bool,
) {
    let rlimit_steps = compute_rlimit_steps(budget_units, is_bitblasted);
    let mut params = Params::new(z3_ctx);
    params.set_u32("rlimit", rlimit_steps);
    params.set_u32("random_seed", 0);
    solver.set_params(&params);
}

pub fn verify_raw_smt2_unsat(
    z3: &mut Z3Process,
    smt2_body: &str,
    budget_units: u32,
    is_bitblasted: bool,
) -> bool {
    let local_ctx = make_isolated_z3_context_with_budget(budget_units, is_bitblasted);
    let solver = Solver::new(&local_ctx);
    configure_solver_budget(&solver, &local_ctx, budget_units, is_bitblasted);
    solver.from_string(smt2_body);
    if solver.check() == SatResult::Unsat {
        if z3.record_transcript {
            z3.push_cert(sanitize_smt2_script(smt2_body), true);
        }
        true
    } else {
        false
    }
}

fn configure_nia_solver_budget<'ctx>(
    solver: &Solver<'ctx>,
    z3_ctx: &'ctx Context,
    budget_units: u32,
    is_bitblasted: bool,
) {
    let rlimit_steps = compute_rlimit_steps(budget_units, is_bitblasted);
    let mut params = Params::new(z3_ctx);
    params.set_u32("rlimit", rlimit_steps);
    params.set_u32("random_seed", 0);
    if !is_bitblasted {
        params.set_bool("ignore_solver1", true);
        params.set_u32("solver2_unknown", 0);
    }
    solver.set_params(&params);
}

struct WideRangeQuery<'a> {
    base: &'a [BoolExpr],
    guard: &'a BoolExpr,
    lo_expr: &'a SymExpr,
    hi_expr: &'a SymExpr,
    min_v: i128,
    max_v: i128,
}

fn validate_contract_sym_expr(
    raw: &str,
    field_ctx: &str,
    contract: &KernelContract,
) -> Result<SymExpr, String> {
    let parsed = parse_contract_expr(raw).map_err(|e| {
        format!(
            "Invalid contract expression in {} ('{}'): {}",
            field_ctx, raw, e
        )
    })?;
    let mut refs = BTreeSet::new();
    collect_sym_vars(&parsed, &mut refs);
    for v in refs {
        if !contract.dims.contains_key(&v) && !contract.scalar_bindings.contains_key(&v) {
            return Err(format!(
                "Undeclared symbol '{}' referenced in {} ('{}')",
                v, field_ctx, raw
            ));
        }
    }
    Ok(parsed)
}

fn detect_scalar_cycle(
    node: &str,
    scalar_exprs: &BTreeMap<String, SymExpr>,
    visiting: &mut BTreeSet<String>,
    visited: &mut BTreeSet<String>,
) -> Result<(), String> {
    if visited.contains(node) {
        return Ok(());
    }
    if !visiting.insert(node.to_string()) {
        return Err(format!(
            "Cyclic scalar_bindings dependency involving '{}'",
            node
        ));
    }
    if let Some(expr) = scalar_exprs.get(node) {
        let mut refs = BTreeSet::new();
        collect_sym_vars(expr, &mut refs);
        for dep in refs {
            if scalar_exprs.contains_key(&dep) {
                detect_scalar_cycle(&dep, scalar_exprs, visiting, visited)?;
            }
        }
    }
    visiting.remove(node);
    visited.insert(node.to_string());
    Ok(())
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
    f2i_sources: BTreeMap<String, ValueExpr>,
    last_f2i_storage: RefCell<Vec<StorageInputWitness>>,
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
            f2i_sources: BTreeMap::new(),
            last_f2i_storage: RefCell::new(Vec::new()),
        };
        ctx.declare_var("__dma_row");
        ctx.declare_var("__dma_row_1");
        ctx.declare_var("__dma_row_2");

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
                let mut d_conjs = vec![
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
                if div > 1 {
                    d_conjs.push(BoolExpr::cmp(
                        CmpOp::Eq,
                        SymExpr::Mod(Box::new(SymExpr::Var(d_name.clone())), div),
                        SymExpr::Const(0),
                    ));
                }
                ctx.dim_constraints.insert(d_name.clone(), d_conjs);
            }
        }

        for s_name in &contract.scalar_order {
            if let Some(sb) = contract.scalar_bindings.get(s_name) {
                if (sb.value_domain.is_some()
                    || sb.raw_bits.is_some()
                    || sb.min_abs_f32_bits.is_some()
                    || sb.max_abs_f32_bits.is_some())
                    && sb.abi_type.is_none()
                {
                    sb.resolve_f32_value(&contract.dims, s_name)?;
                    continue;
                }
                match parse_contract_expr(&sb.expr) {
                    Ok(s_expr) => {
                        let mut refs = BTreeSet::new();
                        collect_sym_vars(&s_expr, &mut refs);
                        for v in refs {
                            if !contract.dims.contains_key(&v)
                                && !contract.scalar_bindings.contains_key(&v)
                            {
                                return Err(format!(
                                    "Undeclared symbol '{}' referenced in scalar_bindings.{} ('{}')",
                                    v, s_name, sb.expr
                                ));
                            }
                        }
                        ctx.declare_var(s_name);
                        if !matches!(&s_expr, SymExpr::Var(vn) if vn == s_name) {
                            ctx.scalar_exprs.insert(s_name.clone(), s_expr);
                        }
                    }
                    Err(e) => {
                        let is_fp_binding = sb.value_domain.is_some()
                            || sb.min_abs_f32_bits.is_some()
                            || sb.max_abs_f32_bits.is_some()
                            || sb.expr.trim().parse::<f32>().is_ok_and(|v| v.is_finite());
                        if is_fp_binding {
                            let _ = sb.resolve_f32_value(&contract.dims, s_name)?;
                            ctx.declare_var(s_name);
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
        }
        let mut visiting = BTreeSet::new();
        let mut visited = BTreeSet::new();
        for s_name in ctx.scalar_exprs.keys() {
            detect_scalar_cycle(s_name, &ctx.scalar_exprs, &mut visiting, &mut visited)?;
        }
        for s_name in &contract.scalar_order {
            if let Some(s_expr) = ctx.scalar_exprs.get(s_name).cloned() {
                if let Some((slo, shi)) = ctx.infer_bounds(&s_expr) {
                    ctx.set_var_bounds_i128(s_name, slo, shi);
                }
            }
        }
        let _ = validate_contract_sym_expr(&contract.block_dim_expr, "block_dim_expr", contract)?;
        if let Some(ref dsm) = contract.dynamic_shared_mem_bytes_expr {
            let _ = validate_contract_sym_expr(dsm, "dynamic_shared_mem_bytes_expr", contract)?;
        }
        if let Some(ref lg) = contract.launch_grid {
            let _ = validate_contract_sym_expr(&lg.x.expr, "launch_grid.x.expr", contract)?;
            if let Some(ref y) = lg.y {
                let _ = validate_contract_sym_expr(&y.expr, "launch_grid.y.expr", contract)?;
            }
            if let Some(ref z) = lg.z {
                let _ = validate_contract_sym_expr(&z.expr, "launch_grid.z.expr", contract)?;
            }
        }
        for t_name in &contract.tensor_order {
            if let Some(tb) = contract.tensors.get(t_name) {
                let _ = validate_contract_sym_expr(
                    &tb.total_elements_expr,
                    &format!("tensors.{}.total_elements_expr", t_name),
                    contract,
                )?;
                if let Some(ref ls) = tb.logical_slice_bytes_per_block_expr {
                    let _ = validate_contract_sym_expr(
                        ls,
                        &format!("tensors.{}.logical_slice_bytes_per_block_expr", t_name),
                        contract,
                    )?;
                }
                if let Some(ref us) = tb.updated_slice_bytes_expr {
                    let _ = validate_contract_sym_expr(
                        us,
                        &format!("tensors.{}.updated_slice_bytes_expr", t_name),
                        contract,
                    )?;
                }
                if let Some(ref bx) = tb.tma_box_bytes_expr {
                    let _ = validate_contract_sym_expr(
                        bx,
                        &format!("tensors.{}.tma_box_bytes_expr", t_name),
                        contract,
                    )?;
                }
                if let Some(ref idom) = tb.index_domain {
                    let _ = validate_contract_sym_expr(
                        &idom.min_expr,
                        &format!("tensors.{}.index_domain.min_expr", t_name),
                        contract,
                    )?;
                    let _ = validate_contract_sym_expr(
                        &idom.max_exclusive_dim,
                        &format!("tensors.{}.index_domain.max_exclusive_dim", t_name),
                        contract,
                    )?;
                }
            }
        }
        if ctx.domain_empty {
            return Err(
                "Contract host domain is jointly unsatisfiable (empty dimension domain)"
                    .to_string(),
            );
        }
        Ok(ctx)
    }

    fn verify_static_obligation(&self, z3: &mut Z3Process, guard: &BoolExpr, violation: &BoolExpr) {
        if *guard == BoolExpr::Lit(false) || *violation == BoolExpr::Lit(false) {
            z3.push_cert(
                "(reset)\n(set-option :smt.arith.solver 2)\n(assert false)\n(check-sat)\n"
                    .to_string(),
                true,
            );
            return;
        }
        let mut used = BTreeSet::new();
        for ec in &self.exec_constraints {
            self.collect_expanded_bool_vars(ec, &mut used);
        }
        self.collect_expanded_bool_vars(guard, &mut used);
        self.collect_expanded_bool_vars(violation, &mut used);
        let record_tr = z3.record_transcript;
        let prove = |exact| -> Result<Option<String>, String> {
            let isolated = make_isolated_z3_context_with_budget(200, false);
            let z3_ctx = &isolated;
            let mut comp = IntCompiler::new(z3_ctx, self, exact);
            for d_name in &self.contract.dim_order {
                if used.contains(d_name) {
                    if let Some(dcs) = self.dim_constraints.get(d_name) {
                        for dc in dcs {
                            let ba = comp.compile_bool(dc)?;
                            comp.aux_assertions.push(ba);
                        }
                    }
                }
            }
            for ec in &self.exec_constraints {
                let ba = comp.compile_bool(ec)?;
                comp.aux_assertions.push(ba);
            }
            let ga = comp.compile_bool(guard)?;
            let va = comp.compile_bool(violation)?;
            comp.aux_assertions.push(ga);
            comp.aux_assertions.push(va);
            comp.emit_shared_factor_axioms();
            let orig_len = comp.aux_assertions.len();
            let solver = if !exact && !comp.used_bv_bridge {
                let s = match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                };
                configure_solver_budget(&s, z3_ctx, 200, false);
                s
            } else {
                let s = Solver::new(z3_ctx);
                configure_nia_solver_budget(&s, z3_ctx, 200, comp.used_bv_bridge);
                s
            };
            for a in &comp.aux_assertions {
                solver.assert(a);
            }
            if solver.check() == SatResult::Unsat {
                let pre = if record_tr {
                    format_assertions_certificate(z3_ctx, &comp.aux_assertions[..orig_len], exact)
                } else {
                    String::new()
                };
                Ok(Some(pre))
            } else {
                Ok(None)
            }
        };
        let cert_opt = match prove(false) {
            Ok(Some(proof)) => Ok(Some(proof)),
            Ok(None) | Err(_) => prove(true),
        };
        match cert_opt {
            Ok(Some(c)) => z3.push_cert(format!("; static range or guard exclusion\n{c}"), true),
            Ok(None) | Err(_) => {
                z3.failed_static += 1;
                z3.record("inconclusive static_exclusion");
            }
        }
    }

    pub fn default_dim_point(&self) -> BTreeMap<String, i64> {
        self.dim_defaults.clone()
    }

    fn collect_guard_var_bounds(&self, bexpr: &BoolExpr, out: &mut BTreeMap<String, (i128, i128)>) {
        match bexpr {
            BoolExpr::And(l, r) => {
                self.collect_guard_var_bounds(l, out);
                self.collect_guard_var_bounds(r, out);
            }
            BoolExpr::Cmp { op, lhs, rhs } => {
                if let SymExpr::Var(vn) = lhs.as_ref() {
                    if vn.starts_with("__dma_row") {
                        if let Some((rlo, rhi)) = self.infer_bounds(rhs) {
                            let entry = out.entry(vn.clone()).or_insert((0, BV_SAFE_HI));
                            match op {
                                CmpOp::Ge => entry.0 = entry.0.max(rlo),
                                CmpOp::Gt => entry.0 = entry.0.max(rlo.saturating_add(1)),
                                CmpOp::Le => entry.1 = entry.1.min(rhi),
                                CmpOp::Lt => entry.1 = entry.1.min(rhi.saturating_sub(1)),
                                CmpOp::Eq => {
                                    entry.0 = entry.0.max(rlo);
                                    entry.1 = entry.1.min(rhi);
                                }
                                CmpOp::Ne => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn declare_var(&mut self, name: &str) -> String {
        self.allowed_symbols.insert(name.to_string());
        name.to_string()
    }

    pub fn set_f2i_sources(&mut self, sources: &BTreeMap<String, ValueExpr>) {
        self.f2i_sources = sources.clone();
    }

    pub fn take_f2i_storage_inputs(&self) -> Vec<StorageInputWitness> {
        std::mem::take(&mut *self.last_f2i_storage.borrow_mut())
    }

    pub fn can_compile_sym(&self, expr: &SymExpr) -> bool {
        if expr.first_unknown().is_some() {
            return false;
        }
        let mut vars = BTreeSet::new();
        collect_sym_vars(expr, &mut vars);
        vars.iter().all(|v| {
            self.allowed_symbols.contains(v)
                || is_opaque_sym_var(v)
                || self.scalar_exprs.contains_key(v)
        })
    }

    pub fn can_compile_bool(&self, bexpr: &BoolExpr) -> bool {
        match bexpr {
            BoolExpr::Lit(_) => true,
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) | BoolExpr::FpCmp { .. } => false,
            BoolExpr::Not(x) => self.can_compile_bool(x),
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
                self.can_compile_bool(l) && self.can_compile_bool(r)
            }
            BoolExpr::Cmp { lhs, rhs, .. } => {
                self.can_compile_sym(lhs) && self.can_compile_sym(rhs)
            }
        }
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

    pub fn bind_launch_domain(&mut self, arch: &HardwareSpec) -> Result<(), String> {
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

        Ok(())
    }
    pub fn bind_exec_domain(
        &mut self,
        arch: &HardwareSpec,
        kernel: &AnalyzedKernel,
        active_loops: &[usize],
    ) -> Result<(), String> {
        self.f2i_sources = kernel.f2i_sources.clone();
        self.bind_launch_domain(arch)?;
        for &lp_idx in active_loops {
            {
                let lp = kernel
                    .loops
                    .get(lp_idx)
                    .ok_or_else(|| format!("Missing loop domain {lp_idx}"))?;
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
                if let Some(bv) = self.var_bounds.get(n).copied() {
                    return Some(bv);
                }
                if is_opaque_sym_var(n) {
                    return Some(implicit_int_domain_i128(n));
                }
                if let Some(se) = self.scalar_exprs.get(n) {
                    return self.infer_bounds(se);
                }
                None
            }
            SymExpr::TruncBits { expr: inner, bits } | SymExpr::ZeroExt { expr: inner, bits } => {
                if *bits == 0 {
                    return Some((0, 0));
                }
                if *bits > 120 {
                    return None;
                }
                let modulus = 1i128 << *bits;
                if let Some((lo, hi)) = self.infer_bounds(inner) {
                    if lo >= 0 && hi < modulus {
                        return Some((lo, hi));
                    }
                    if lo.div_euclid(modulus) == hi.div_euclid(modulus) {
                        return Some((lo.rem_euclid(modulus), hi.rem_euclid(modulus)));
                    }
                }
                Some((0, modulus - 1))
            }
            SymExpr::SignExt { expr: inner, bits } => {
                if *bits == 0 {
                    return Some((0, 0));
                }
                if *bits > 120 {
                    return None;
                }
                let modulus = 1i128 << *bits;
                let half = 1i128 << (*bits - 1);
                if let Some((lo, hi)) = self.infer_bounds(inner) {
                    if let (Some(loh), Some(hih)) = (lo.checked_add(half), hi.checked_add(half)) {
                        if loh.div_euclid(modulus) == hih.div_euclid(modulus) {
                            return Some((
                                loh.rem_euclid(modulus) - half,
                                hih.rem_euclid(modulus) - half,
                            ));
                        }
                    }
                }
                Some((-half, half - 1))
            }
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
            SymExpr::Mod(n, d) if *d > 0 => {
                let d = i128::from(*d);
                if let Some((lo, hi)) = self.infer_bounds(n) {
                    if lo.div_euclid(d) == hi.div_euclid(d) {
                        return Some((lo.rem_euclid(d), hi.rem_euclid(d)));
                    }
                }
                Some((0, d - 1))
            }
            SymExpr::SignedDiv(n, d) | SymExpr::SignedRem(n, d) => {
                let (l, h) = self.infer_bounds(n)?;
                let (a, b) = self.infer_bounds(d)?;
                if a <= 0 && b >= 0 {
                    return None;
                }
                if matches!(expr, SymExpr::SignedRem(..)) {
                    if l == h && a == b {
                        let r = l.checked_rem(a)?;
                        return Some((r, r));
                    }
                    let limit = a.checked_abs()?.max(b.checked_abs()?) - 1;
                    Some((l.min(0).max(-limit), h.max(0).min(limit)))
                } else {
                    let qs = [
                        l.checked_div(a)?,
                        l.checked_div(b)?,
                        h.checked_div(a)?,
                        h.checked_div(b)?,
                    ];
                    Some((*qs.iter().min()?, *qs.iter().max()?))
                }
            }
            SymExpr::SymDiv(n, d) => {
                let bn = self.infer_bounds(n)?;
                let bd = self.infer_bounds(d)?;
                if bd.0 <= 0 {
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
            SymExpr::SymMod(n, d) => {
                let bd = self.infer_bounds(d)?;
                if bd.0 == bd.1 && bd.0 > 0 {
                    if let Some((lo, hi)) = self.infer_bounds(n) {
                        if lo.div_euclid(bd.0) == hi.div_euclid(bd.0) {
                            return Some((lo.rem_euclid(bd.0), hi.rem_euclid(bd.0)));
                        }
                    }
                }
                if bd.0 <= 0 {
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
                if let SymExpr::Ite { cond, .. } = expr {
                    if let Some(v) = kverify_ir::expr::eval_const_bool(cond) {
                        return self.infer_bounds(if v { then_val } else { else_val });
                    }
                    if let BoolExpr::Cmp { op, lhs, rhs } = cond.as_ref() {
                        if let (Some((l, h)), Some((a, b))) =
                            (self.infer_bounds(lhs), self.infer_bounds(rhs))
                        {
                            if lhs == then_val && rhs == else_val {
                                match op {
                                    CmpOp::Ge | CmpOp::Gt => return Some((l.max(a), h.max(b))),
                                    CmpOp::Le | CmpOp::Lt => return Some((l.min(a), h.min(b))),
                                    _ => (),
                                }
                            }
                            if *op == CmpOp::Lt
                                && a == 0
                                && b == 0
                                && rhs == &Box::new(SymExpr::Const(0))
                            {
                                if l >= 0 {
                                    return self.infer_bounds(else_val);
                                }
                                if h < 0 {
                                    return self.infer_bounds(then_val);
                                }
                            }
                        }
                    }
                }
                let bt = self.infer_bounds(then_val)?;
                let be = self.infer_bounds(else_val)?;
                Some((bt.0.min(be.0), bt.1.max(be.1)))
            }
            SymExpr::UninterpretedLoad {
                tensor,
                bits,
                signed,
                ..
            } => {
                if let Some(tb) = self.contract.tensors.get(tensor) {
                    if let Some(dom) = tb.index_domain.as_ref() {
                        let min_e = parse_contract_expr(&dom.min_expr).ok()?;
                        let max_e = parse_contract_expr(&dom.max_exclusive_dim).ok()?;
                        let bmin = self.infer_bounds(&min_e)?;
                        let bmax = self.infer_bounds(&max_e)?;
                        return Some((bmin.0, bmax.1.checked_sub(1)?));
                    }
                }
                load_bounds(*bits, *signed)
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
            SymExpr::TruncBits { expr: inner, bits }
            | SymExpr::ZeroExt { expr: inner, bits }
            | SymExpr::SignExt { expr: inner, bits } => self
                .known_pow2_align(inner)
                .min(1i64 << (*bits).min(MAX_P2)),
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
                | (SymExpr::Const(0), SymExpr::Mod(inner, d)) = (&**lhs, &**rhs)
                {
                    if *d > 0 {
                        let divisible_by_dim =
                            match &**inner {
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
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) | BoolExpr::FpCmp { .. } => None,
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
            SymExpr::TruncBits { expr: inner, .. }
            | SymExpr::ZeroExt { expr: inner, .. }
            | SymExpr::SignExt { expr: inner, .. } => self.find_unconstrained_sym(inner),
            SymExpr::UninterpretedLoad { tensor, index, .. } => {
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
            | SymExpr::SignedDiv(l, r)
            | SymExpr::SignedRem(l, r)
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
            BoolExpr::Lit(_)
            | BoolExpr::Var(_)
            | BoolExpr::UnknownPred(_)
            | BoolExpr::FpCmp { .. } => None,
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
                        self.allowed_symbols.contains(n) || is_opaque_sym_var(n),
                    )
                }
            }
            SymExpr::TruncBits { expr: inner, bits }
            | SymExpr::ZeroExt { expr: inner, bits }
            | SymExpr::SignExt { expr: inner, bits } => {
                let (hl, ok) = self.sym_bv64_profile(inner);
                (hl, ok && *bits <= 64)
            }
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
                    || matches!(n.as_ref(), SymExpr::Var(vn) if self.contract.dims.contains_key(vn))
                    || self
                        .infer_bounds(n)
                        .is_some_and(|(n0, n1)| (n1 - n0) <= (1i128 << 32));
                (hn, ok_div)
            }
            SymExpr::SignedDiv(n, d)
            | SymExpr::SignedRem(n, d)
            | SymExpr::SymDiv(n, d)
            | SymExpr::SymMod(n, d) => {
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
            SymExpr::UninterpretedLoad { tensor, index, .. } => {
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
            BoolExpr::FpCmp { .. } => (false, true),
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
        if self.domain_empty {
            self.verify_static_obligation(z3, guard, &BoolExpr::Lit(true));
            return Ok(RangeOutcome::Unsat);
        }
        if self.eval_static_bool(guard) == Some(false) {
            self.verify_static_obligation(z3, guard, &BoolExpr::Lit(true));
            return Ok(RangeOutcome::Unsat);
        }
        if let (Some((lo_b, _)), Some((_, hi_b))) =
            (self.infer_bounds(lo_expr), self.infer_bounds(hi_expr))
        {
            if lo_b >= min_v && hi_b <= max_v {
                if min_v >= i128::from(i64::MIN) && max_v <= i128::from(i64::MAX) {
                    let viol = BoolExpr::or(
                        BoolExpr::cmp(CmpOp::Lt, lo_expr.clone(), SymExpr::Const(min_v as i64)),
                        BoolExpr::cmp(CmpOp::Gt, hi_expr.clone(), SymExpr::Const(max_v as i64)),
                    );
                    self.verify_static_obligation(z3, guard, &viol);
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
                    let pv = probes
                        .get("__range_probe")
                        .copied()
                        .ok_or("Missing range model probe")?;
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
            if used.contains(d_name) {
                if let Some(dcs) = self.dim_constraints.get(d_name) {
                    base.extend(dcs.iter().cloned());
                }
            }
        }
        base.extend(self.exec_constraints.iter().cloned());

        let query = WideRangeQuery {
            base: &base,
            guard,
            lo_expr,
            hi_expr,
            min_v,
            max_v,
        };
        let record_tr = z3.record_transcript;
        let mut cert_opt: Option<(String, bool)> = None;
        let out = {
            let lia_ctx = make_isolated_z3_context_with_budget(1000, false);
            let (lia_solver, mut lia_comp, lia_orig_len) =
                self.compile_wide_range_solver(&lia_ctx, &query, false, 1000)?;
            match lia_solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some((
                            format_assertions_certificate(
                                &lia_ctx,
                                &lia_comp.aux_assertions[..lia_orig_len],
                                false,
                            ),
                            true,
                        ));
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
                    if lia_comp.bilinear_obligations.is_empty()
                        && lia_comp.bilinear_is_exact(&model)
                    {
                        if let Some(t_unc) = unconstrained {
                            RangeOutcome::Unknown(format!(
                                "Missing index_domain contract on indirect tensor '{}'",
                                t_unc
                            ))
                        } else {
                            let probed = match probe_expr {
                                Some(pe) => {
                                    let pa = lia_comp.compile_sym(pe)?;
                                    eval_int_ast_i64(&model, &pa)
                                        .ok_or("Unrepresentable range probe")?
                                }
                                None => 0,
                            };
                            let witness = self.extract_int_witness(&model, &lia_comp, witness_vars);
                            if record_tr {
                                let raw_cert = format_assertions_certificate(
                                    &lia_ctx,
                                    &lia_comp.aux_assertions[..lia_orig_len],
                                    false,
                                );
                                cert_opt =
                                    Some((specialize_sat(&lia_ctx, raw_cert, &model), false));
                            }
                            RangeOutcome::Sat { witness, probed }
                        }
                    } else {
                        let nia_ctx = make_isolated_z3_context_with_budget(2500, false);
                        let (nia_solver, mut nia_comp, nia_orig_len) =
                            self.compile_wide_range_solver(&nia_ctx, &query, true, 2500)?;
                        match nia_solver.check() {
                            SatResult::Unsat => {
                                if record_tr {
                                    cert_opt = Some((
                                        format_assertions_certificate(
                                            &nia_ctx,
                                            &nia_comp.aux_assertions[..nia_orig_len],
                                            true,
                                        ),
                                        true,
                                    ));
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
                                    let nia_model = nia_solver.get_model().ok_or_else(|| {
                                        "Missing Z3 QF_NIA model on SAT outcome".to_string()
                                    })?;
                                    let probed = match probe_expr {
                                        Some(pe) => {
                                            let pa = nia_comp.compile_sym(pe)?;
                                            eval_int_ast_i64(&nia_model, &pa)
                                                .ok_or("Unrepresentable range probe")?
                                        }
                                        None => 0,
                                    };
                                    let witness = self.extract_int_witness(
                                        &nia_model,
                                        &nia_comp,
                                        witness_vars,
                                    );
                                    if record_tr {
                                        let raw_cert = format_assertions_certificate(
                                            &nia_ctx,
                                            &nia_comp.aux_assertions[..nia_orig_len],
                                            true,
                                        );
                                        cert_opt = Some((
                                            specialize_sat(&nia_ctx, raw_cert, &nia_model),
                                            false,
                                        ));
                                    }
                                    RangeOutcome::Sat { witness, probed }
                                }
                            }
                        }
                    }
                }
            }
        };
        if let Some((c_str, is_unsat)) = cert_opt {
            z3.push_cert(c_str, is_unsat);
        }
        Ok(out)
    }

    fn compile_wide_range_solver<'ctx>(
        &self,
        z3_ctx: &'ctx Context,
        query: &WideRangeQuery<'_>,
        exact_products: bool,
        budget_units: u32,
    ) -> Result<(Solver<'ctx>, IntCompiler<'ctx, '_>, usize), String> {
        let mut comp = IntCompiler::new(z3_ctx, self, exact_products);
        for bc in query.base {
            let ba = comp.compile_bool(bc)?;
            comp.aux_assertions.push(ba);
        }
        let g_ast = comp.compile_bool(query.guard)?;
        let lo_ast = comp.compile_sym(query.lo_expr)?;
        let hi_ast = comp.compile_sym(query.hi_expr)?;
        let min_ast = int_from_i128(z3_ctx, query.min_v)?;
        let max_ast = int_from_i128(z3_ctx, query.max_v)?;
        let viol_ast = Bool::or(z3_ctx, &[&lo_ast.lt(&min_ast), &hi_ast.gt(&max_ast)]);
        comp.aux_assertions.push(g_ast);
        comp.aux_assertions.push(viol_ast);
        comp.emit_shared_factor_axioms();
        let orig_len = comp.aux_assertions.len();

        let solver = if !exact_products && !comp.used_bv_bridge {
            let s = match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                Some(s) => s,
                None => Solver::new(z3_ctx),
            };
            configure_solver_budget(&s, z3_ctx, budget_units, false);
            s
        } else {
            let s = Solver::new(z3_ctx);
            configure_nia_solver_budget(&s, z3_ctx, budget_units, comp.used_bv_bridge);
            s
        };
        for a in &comp.aux_assertions {
            solver.assert(a);
        }
        Ok((solver, comp, orig_len))
    }

    pub fn check_batch<M>(
        &self,
        z3: &mut Z3Process,
        obligations: Vec<BatchObligation<M>>,
    ) -> Result<BatchOutcome<M>, String> {
        if obligations.is_empty() {
            return Ok(BatchOutcome::AllUnsat);
        }
        if self.domain_empty {
            self.verify_static_obligation(z3, &BoolExpr::Lit(true), &BoolExpr::Lit(true));
            return Ok(BatchOutcome::AllUnsat);
        }

        let mut scoped_ctx = Self {
            contract: self.contract,
            allowed_symbols: self.allowed_symbols.clone(),
            var_bounds: self.var_bounds.clone(),
            scalar_exprs: self.scalar_exprs.clone(),
            dim_defaults: self.dim_defaults.clone(),
            dim_constraints: self.dim_constraints.clone(),
            exec_constraints: self.exec_constraints.clone(),
            domain_empty: self.domain_empty,
            fresh_counter: self.fresh_counter,
            f2i_sources: self.f2i_sources.clone(),
            last_f2i_storage: RefCell::new(Vec::new()),
        };

        let env_unconstrained = scoped_ctx.find_any_unconstrained_in_env();
        let mut constrained_bv: Vec<BatchObligation<M>> = Vec::new();
        let mut constrained_int: Vec<BatchObligation<M>> = Vec::new();
        let mut constrained_f2i: Vec<BatchObligation<M>> = Vec::new();
        let mut unconstrained_obs: Vec<(String, BatchObligation<M>)> = Vec::new();

        for (ob_idx, mut ob) in obligations.into_iter().enumerate() {
            let mut dma_bounds = BTreeMap::new();
            scoped_ctx.collect_guard_var_bounds(&ob.guard, &mut dma_bounds);
            if !dma_bounds.is_empty() {
                for (old_v, (dlo, dhi)) in dma_bounds {
                    let scoped_v = format!("{}_s{}", old_v, ob_idx);
                    let rep_var = SymExpr::Var(scoped_v.clone());
                    ob.guard = kverify_ir::expr::subst_bool(&ob.guard, &old_v, &rep_var);
                    ob.violation = kverify_ir::expr::subst_bool(&ob.violation, &old_v, &rep_var);
                    for (_, pe) in &mut ob.probe_exprs {
                        *pe = kverify_ir::expr::subst_sym(pe, &old_v, &rep_var);
                    }
                    scoped_ctx.set_var_bounds_i128(&scoped_v, dlo, dhi.max(dlo));
                }
            }
            if scoped_ctx.eval_static_bool(&ob.guard) == Some(false)
                || scoped_ctx.eval_static_bool(&ob.violation) == Some(false)
            {
                scoped_ctx.verify_static_obligation(z3, &ob.guard, &ob.violation);
                continue;
            }
            let joint = BoolExpr::and(ob.guard.clone(), ob.violation.clone());
            if scoped_ctx.eval_static_bool(&joint) == Some(false) {
                scoped_ctx.verify_static_obligation(z3, &ob.guard, &ob.violation);
                continue;
            }
            let unc = env_unconstrained
                .clone()
                .or_else(|| scoped_ctx.find_unconstrained_bool(&ob.guard))
                .or_else(|| scoped_ctx.find_unconstrained_bool(&ob.violation));
            if let Some(t_name) = unc {
                unconstrained_obs.push((t_name, ob));
            } else if !scoped_ctx.f2i_sources.is_empty() && scoped_ctx.obligation_has_f2i(&ob) {
                constrained_f2i.push(ob);
            } else if scoped_ctx.obligation_uses_bv64(&ob) {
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
            match scoped_ctx.solve_bv64_chunk(z3, chunk, 350)? {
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
                ChunkResult::NeedSplit(mut items, _) => {
                    if items.len() <= 1 {
                        match scoped_ctx.solve_bv64_chunk(z3, items, 1500)? {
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
                    } else {
                        let mid = items.len() / 2;
                        let right = items.split_off(mid);
                        for sub in [items, right] {
                            match scoped_ctx.solve_bv64_chunk(z3, sub, 200)? {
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
            match scoped_ctx.solve_int_chunk(z3, chunk, 350, true)? {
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
                            match scoped_ctx.solve_int_chunk(z3, sub, 200, false)? {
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

        let mut f2i_drain = constrained_f2i.into_iter();
        loop {
            let mut chunk: Vec<BatchObligation<M>> = f2i_drain.by_ref().take(24).collect();
            if chunk.is_empty() {
                break;
            }
            if chunk.len() >= 2 && scoped_ctx.try_discharge_int_slice_unsat(z3, &chunk, 350)? {
                continue;
            }
            let halves: Vec<Vec<BatchObligation<M>>> = if chunk.len() >= 6 {
                let right = chunk.split_off(chunk.len() / 2);
                vec![chunk, right]
            } else {
                vec![chunk]
            };
            for sub in halves {
                if sub.len() >= 2 && scoped_ctx.try_discharge_int_slice_unsat(z3, &sub, 250)? {
                    continue;
                }
                for f2i_ob in sub {
                    match scoped_ctx.solve_and_refine_f2i_obligation(z3, f2i_ob)? {
                        ChunkResult::Unsat => {}
                        ChunkResult::Hit {
                            meta,
                            witness,
                            probes,
                        } => {
                            *self.last_f2i_storage.borrow_mut() =
                                scoped_ctx.take_f2i_storage_inputs();
                            return Ok(BatchOutcome::Hit {
                                meta,
                                witness,
                                probes,
                            });
                        }
                        ChunkResult::NeedSplit(_, r) => {
                            if first_unknown.is_none() {
                                first_unknown = Some(r);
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
            let single_res = if scoped_ctx.obligation_uses_bv64(&u_ob) {
                scoped_ctx.solve_bv64_chunk(z3, vec![u_ob], 250)?
            } else {
                scoped_ctx.solve_int_chunk(z3, vec![u_ob], 250, true)?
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

    fn obligation_has_f2i<M>(&self, ob: &BatchObligation<M>) -> bool {
        let mut vars = BTreeSet::new();
        self.collect_expanded_bool_vars(&ob.guard, &mut vars);
        self.collect_expanded_bool_vars(&ob.violation, &mut vars);
        for (_, pe) in &ob.probe_exprs {
            self.collect_expanded_sym_vars(pe, &mut vars);
        }
        vars.iter().any(|v| v.starts_with("__f2i_"))
    }

    fn eval_probe_with_f2i_witness(
        &self,
        expr: &SymExpr,
        w: &BTreeMap<String, i64>,
    ) -> Option<i64> {
        let mut cur = expr.clone();
        for (sname, se) in &self.scalar_exprs {
            cur = kverify_ir::expr::subst_sym(&cur, sname, se);
        }
        for (wk, &wv) in w {
            cur = kverify_ir::expr::subst_sym(&cur, wk, &SymExpr::Const(wv));
            let kv_name = format!("__kv_{wk}");
            cur = kverify_ir::expr::subst_sym(&cur, &kv_name, &SymExpr::Const(wv));
        }
        cur.eval_const_i64()
    }

    fn finalize_f2i_witness(
        &self,
        mut jw: BTreeMap<String, i64>,
        cand_w: &BTreeMap<String, i64>,
        targets: &[(String, i64)],
        tensor_leaves: &[(String, String, Option<SymExpr>)],
        source_formats: &BTreeMap<String, String>,
        preserve_cand_extras: bool,
    ) -> BTreeMap<String, i64> {
        let storage_inputs = crate::verify_num::build_storage_input_witnesses(
            tensor_leaves,
            source_formats,
            self.contract,
            &jw,
        );
        *self.last_f2i_storage.borrow_mut() = storage_inputs;
        if preserve_cand_extras {
            for (ck, &cv) in cand_w {
                if !ck.starts_with("__f2i_") && !jw.contains_key(ck) {
                    jw.insert(ck.clone(), cv);
                }
            }
        }
        jw.retain(|k, _| !k.starts_with("__f2i_"));
        for (fv, kv) in targets {
            let (base_fv, inst_opt) = match fv.split_once('@') {
                Some((b, inst)) => (b, Some(inst)),
                None => (fv.as_str(), None),
            };
            let dst_label = base_fv.rsplit(':').next().map_or(base_fv, |v| v);
            let pub_key = match inst_opt {
                Some(inst) => format!("cvt({dst_label}@{inst})"),
                None => format!("cvt({dst_label})"),
            };
            jw.insert(pub_key, *kv);
        }
        jw
    }

    fn try_discharge_int_slice_unsat<M>(
        &self,
        z3: &mut Z3Process,
        slice: &[BatchObligation<M>],
        budget_units: u32,
    ) -> Result<bool, String> {
        if slice.is_empty() {
            return Ok(true);
        }
        let refs: Vec<&BatchObligation<M>> = slice.iter().collect();
        let base = self.build_active_base_constraints(&refs, false);
        let record_tr = z3.record_transcript;
        let cert_opt = {
            let local_ctx = make_isolated_z3_context_with_budget(budget_units, false);
            let z3_ctx = &local_ctx;
            let mut comp = IntCompiler::new(z3_ctx, self, false);
            for bc in &base {
                let ba = comp.compile_bool(bc)?;
                comp.aux_assertions.push(ba);
            }
            if slice.len() == 1 {
                let ga = comp.compile_bool(&slice[0].guard)?;
                let va = comp.compile_bool(&slice[0].violation)?;
                comp.aux_assertions.push(ga);
                comp.aux_assertions.push(va);
            } else {
                let mut indicators: Vec<Bool<'_>> = Vec::with_capacity(slice.len());
                for (idx, ob) in slice.iter().enumerate() {
                    let ga = comp.compile_bool(&ob.guard)?;
                    let va = comp.compile_bool(&ob.violation)?;
                    let conj = Bool::and(z3_ctx, &[&ga, &va]);
                    let ind = Bool::new_const(z3_ctx, format!("__int_ind_{idx}"));
                    comp.aux_assertions.push(ind._eq(&conj));
                    indicators.push(ind);
                }
                let ind_refs: Vec<&Bool<'_>> = indicators.iter().collect();
                comp.aux_assertions.push(Bool::or(z3_ctx, &ind_refs));
            }
            comp.emit_shared_factor_axioms();
            let orig_len = comp.aux_assertions.len();
            let solver = if !comp.used_bv_bridge {
                match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                }
            } else {
                Solver::new(z3_ctx)
            };
            configure_solver_budget(&solver, z3_ctx, budget_units, comp.used_bv_bridge);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }
            match solver.check() {
                SatResult::Unsat => {
                    let c = if record_tr {
                        Some(format_assertions_certificate(
                            z3_ctx,
                            &comp.aux_assertions[..orig_len],
                            false,
                        ))
                    } else {
                        None
                    };
                    Some(c)
                }
                SatResult::Sat | SatResult::Unknown => None,
            }
        };
        match cert_opt {
            Some(Some(c_str)) => {
                z3.push_cert(c_str, true);
                Ok(true)
            }
            Some(None) => Ok(true),
            None => Ok(false),
        }
    }

    fn solve_and_refine_f2i_obligation<M>(
        &self,
        z3: &mut Z3Process,
        ob: BatchObligation<M>,
    ) -> Result<ChunkResult<M>, String> {
        if self.try_discharge_int_slice_unsat(z3, std::slice::from_ref(&ob), 500)? {
            return Ok(ChunkResult::Unsat);
        }
        let mut all_ob_vars = BTreeSet::new();
        self.collect_expanded_bool_vars(&ob.guard, &mut all_ob_vars);
        self.collect_expanded_bool_vars(&ob.violation, &mut all_ob_vars);
        for (_, pe) in &ob.probe_exprs {
            self.collect_expanded_sym_vars(pe, &mut all_ob_vars);
        }
        let f2i_vars: Vec<String> = all_ob_vars
            .iter()
            .filter(|v| v.starts_with("__f2i_"))
            .cloned()
            .collect();
        let all_have_sources = f2i_vars.iter().all(|fv| {
            let base = fv.split('@').next().map_or(fv.as_str(), |v| v);
            self.f2i_sources.contains_key(base)
        });
        if !all_have_sources {
            return Ok(ChunkResult::NeedSplit(
                vec![ob],
                "Unsupported floating-point expression in float-to-integer preimage check"
                    .to_string(),
            ));
        }

        let dummy_targets: Vec<(String, i64)> = f2i_vars.iter().map(|fv| (fv.clone(), 0)).collect();
        let Some(dummy_q) = crate::verify_num::build_f2i_joint_preimage_query(
            &dummy_targets,
            &self.f2i_sources,
            self.contract,
            &all_ob_vars,
        ) else {
            return Ok(ChunkResult::NeedSplit(
                vec![ob],
                "Unsupported floating-point expression in float-to-integer preimage check"
                    .to_string(),
            ));
        };
        let dummy_leaves_ok = dummy_q
            .tensor_leaves
            .iter()
            .all(|(_, _, oe)| oe.as_ref().is_some_and(|e| self.can_compile_sym(e)));
        let dummy_binds_ok = dummy_q
            .int_bool_bindings
            .iter()
            .all(|(_, be)| self.can_compile_bool(be));
        if !dummy_leaves_ok || !dummy_binds_ok {
            return Ok(ChunkResult::NeedSplit(
                vec![ob],
                "Non-closed address or predicate in float-to-integer preimage check".to_string(),
            ));
        }

        let mut ref_ctx = Self {
            contract: self.contract,
            allowed_symbols: self.allowed_symbols.clone(),
            var_bounds: self.var_bounds.clone(),
            scalar_exprs: self.scalar_exprs.clone(),
            dim_defaults: self.dim_defaults.clone(),
            dim_constraints: self.dim_constraints.clone(),
            exec_constraints: self.exec_constraints.clone(),
            domain_empty: self.domain_empty,
            fresh_counter: self.fresh_counter,
            f2i_sources: self.f2i_sources.clone(),
            last_f2i_storage: RefCell::new(Vec::new()),
        };

        let mut tried_dense_seed = false;
        for _iter in 0..48 {
            let use_dense = !tried_dense_seed;
            tried_dense_seed = true;
            let dense_guard = if use_dense {
                let mut dg = ob.guard.clone();
                let dense_cap: i64 = 1i64 << 24;
                for fv in &f2i_vars {
                    let (dlo, _) = implicit_int_domain_i128(fv);
                    let lo_c = if dlo >= 0 { 0 } else { -dense_cap };
                    dg = BoolExpr::and(
                        dg,
                        BoolExpr::cmp(CmpOp::Ge, SymExpr::Var(fv.clone()), SymExpr::Const(lo_c)),
                    );
                    dg = BoolExpr::and(
                        dg,
                        BoolExpr::cmp(
                            CmpOp::Le,
                            SymExpr::Var(fv.clone()),
                            SymExpr::Const(dense_cap),
                        ),
                    );
                }
                Some(dg)
            } else {
                None
            };
            let prev_tr = z3.record_transcript;
            z3.record_transcript = false;
            let mut seed_hit = None;
            if let Some(dg) = dense_guard {
                let dense_ob = BatchObligation {
                    guard: dg,
                    violation: ob.violation.clone(),
                    witness_vars: ob.witness_vars.clone(),
                    probe_exprs: ob.probe_exprs.clone(),
                    meta: (),
                };
                if let Ok(ChunkResult::Hit {
                    witness, probes, ..
                }) = ref_ctx.solve_int_chunk(z3, vec![dense_ob], 500, true)
                {
                    seed_hit = Some((witness, probes));
                }
            }
            let (cand_w, cand_probes) = match seed_hit {
                Some(pair) => {
                    z3.record_transcript = prev_tr;
                    pair
                }
                None => {
                    let probe_ob = BatchObligation {
                        guard: ob.guard.clone(),
                        violation: ob.violation.clone(),
                        witness_vars: ob.witness_vars.clone(),
                        probe_exprs: ob.probe_exprs.clone(),
                        meta: (),
                    };
                    let int_res_raw = ref_ctx.solve_int_chunk(z3, vec![probe_ob], 500, true);
                    z3.record_transcript = prev_tr;
                    match int_res_raw? {
                        ChunkResult::Unsat => {
                            return ref_ctx.solve_int_chunk(z3, vec![ob], 500, true);
                        }
                        ChunkResult::NeedSplit(_, reason) => {
                            return Ok(ChunkResult::NeedSplit(vec![ob], reason));
                        }
                        ChunkResult::Hit {
                            witness, probes, ..
                        } => (witness, probes),
                    }
                }
            };

            let mut targets: Vec<(String, i64)> = Vec::with_capacity(f2i_vars.len());
            let mut gap_added = false;
            for fv in &f2i_vars {
                let kv = match cand_w.get(fv) {
                    Some(&v) => v,
                    None => 0,
                };
                if let Some(gap_excl) = f32_ulp_gap_exclusion(fv, kv) {
                    ref_ctx.add_constraint(gap_excl);
                    gap_added = true;
                }
                targets.push((fv.clone(), kv));
            }
            if gap_added {
                continue;
            }

            let Some(q) = crate::verify_num::build_f2i_joint_preimage_query(
                &targets,
                &self.f2i_sources,
                self.contract,
                &all_ob_vars,
            ) else {
                return Ok(ChunkResult::NeedSplit(
                    vec![ob],
                    "Unsupported floating-point expression in float-to-integer preimage check"
                        .to_string(),
                ));
            };
            let leaves_ok = q
                .tensor_leaves
                .iter()
                .all(|(_, _, oe)| oe.as_ref().is_some_and(|e| ref_ctx.can_compile_sym(e)));
            let binds_ok = q
                .int_bool_bindings
                .iter()
                .all(|(_, be)| ref_ctx.can_compile_bool(be));
            if !leaves_ok || !binds_ok {
                return Ok(ChunkResult::NeedSplit(
                    vec![ob],
                    "Non-closed address or predicate in float-to-integer preimage check"
                        .to_string(),
                ));
            }

            let mut tuple_eq = BoolExpr::Lit(true);
            for (fv, kv) in &targets {
                let val_128 = if fv.starts_with("__f2i_u64_") {
                    i128::from(*kv as u64)
                } else {
                    i128::from(*kv)
                };
                let Some(rhs_c) = sym_const_from_i128_f2i(val_128) else {
                    return Ok(ChunkResult::NeedSplit(
                        vec![ob],
                        format!("Out-of-range integer value for {fv}"),
                    ));
                };
                tuple_eq = BoolExpr::and(
                    tuple_eq,
                    BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(fv.clone()), rhs_c),
                );
            }

            let mut pinned_coords = BoolExpr::Lit(true);
            for (ck, &cv) in &cand_w {
                if ck.starts_with("__f2i_") || ck.starts_with("load(") {
                    continue;
                }
                if ref_ctx.allowed_symbols.contains(ck) && all_ob_vars.contains(ck) {
                    pinned_coords = BoolExpr::and(
                        pinned_coords,
                        BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(ck.clone()), SymExpr::Const(cv)),
                    );
                } else {
                    let kv_ck = format!("__kv_{ck}");
                    if ref_ctx.allowed_symbols.contains(&kv_ck) && all_ob_vars.contains(&kv_ck) {
                        pinned_coords = BoolExpr::and(
                            pinned_coords,
                            BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(kv_ck), SymExpr::Const(cv)),
                        );
                    }
                }
            }

            let base_joint = BoolExpr::and(ob.guard.clone(), ob.violation.clone());
            let tuple_guard = BoolExpr::and(base_joint, tuple_eq.clone());
            let pinned_guard = BoolExpr::and(tuple_guard.clone(), pinned_coords);
            let wvars_refs: Vec<&str> = ob.witness_vars.iter().map(String::as_str).collect();

            let pinned_probe = z3.probe(|pz3| {
                ref_ctx.check_combined_int_fp(
                    pz3,
                    &pinned_guard,
                    &q.tensor_leaves,
                    &q.int_bool_bindings,
                    &q.script,
                    &wvars_refs,
                    2500,
                )
            })?;
            if matches!(pinned_probe, SatOutcome::Sat(_)) {
                match ref_ctx.check_combined_int_fp(
                    z3,
                    &pinned_guard,
                    &q.tensor_leaves,
                    &q.int_bool_bindings,
                    &q.script,
                    &wvars_refs,
                    2500,
                )? {
                    SatOutcome::Sat(jw) => {
                        let clean_w = self.finalize_f2i_witness(
                            jw,
                            &cand_w,
                            &targets,
                            &q.tensor_leaves,
                            &q.source_formats,
                            true,
                        );
                        return Ok(ChunkResult::Hit {
                            meta: ob.meta,
                            witness: clean_w,
                            probes: cand_probes,
                        });
                    }
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        return Ok(ChunkResult::NeedSplit(vec![ob], r));
                    }
                }
            }

            let tuple_probe = z3.probe(|pz3| {
                ref_ctx.check_combined_int_fp(
                    pz3,
                    &tuple_guard,
                    &q.tensor_leaves,
                    &q.int_bool_bindings,
                    &q.script,
                    &wvars_refs,
                    2500,
                )
            })?;
            match tuple_probe {
                SatOutcome::Sat(_) => {
                    match ref_ctx.check_combined_int_fp(
                        z3,
                        &tuple_guard,
                        &q.tensor_leaves,
                        &q.int_bool_bindings,
                        &q.script,
                        &wvars_refs,
                        2500,
                    )? {
                        SatOutcome::Sat(jw) => {
                            let mut eval_map = jw.clone();
                            for (fv, kv) in &targets {
                                eval_map.insert(fv.clone(), *kv);
                            }
                            let mut new_probes = BTreeMap::new();
                            for (pname, pexpr) in &ob.probe_exprs {
                                let Some(pv) = self.eval_probe_with_f2i_witness(pexpr, &eval_map)
                                else {
                                    let msg = format!(
                                        "Unresolved probe '{pname}' on float-to-integer witness"
                                    );
                                    return Ok(ChunkResult::NeedSplit(vec![ob], msg));
                                };
                                new_probes.insert(pname.clone(), pv);
                            }
                            let clean_w = self.finalize_f2i_witness(
                                jw,
                                &cand_w,
                                &targets,
                                &q.tensor_leaves,
                                &q.source_formats,
                                false,
                            );
                            return Ok(ChunkResult::Hit {
                                meta: ob.meta,
                                witness: clean_w,
                                probes: new_probes,
                            });
                        }
                        SatOutcome::Unsat => {
                            ref_ctx.add_constraint(BoolExpr::not(tuple_eq));
                        }
                        SatOutcome::Unknown(r) => {
                            return Ok(ChunkResult::NeedSplit(vec![ob], r));
                        }
                    }
                }
                SatOutcome::Unsat => {
                    ref_ctx.add_constraint(BoolExpr::not(tuple_eq));
                }
                SatOutcome::Unknown(r) => {
                    return Ok(ChunkResult::NeedSplit(
                        vec![ob],
                        format!("Inconclusive float-to-integer preimage check: {r}"),
                    ));
                }
            }
        }

        Ok(ChunkResult::NeedSplit(
            vec![ob],
            "Float-to-integer preimage refinement exceeded iteration budget".to_string(),
        ))
    }

    fn solve_bv64_chunk<M>(
        &self,
        z3: &mut Z3Process,
        mut chunk: Vec<BatchObligation<M>>,
        budget_units: u32,
    ) -> Result<ChunkResult<M>, String> {
        let refs: Vec<&BatchObligation<M>> = chunk.iter().collect();
        let base = self.build_active_base_constraints(&refs, false);
        let record_tr = z3.record_transcript;
        let mut cert_opt: Option<(String, bool)> = None;
        let res = {
            let local_ctx = make_isolated_z3_context_with_budget(budget_units, true);
            let z3_ctx = &local_ctx;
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
            let orig_len = comp.aux_assertions.len();

            let solver = match Solver::new_for_logic(z3_ctx, "QF_BV") {
                Some(s) => s,
                None => Solver::new(z3_ctx),
            };
            configure_solver_budget(&solver, z3_ctx, budget_units, true);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some((
                            format_assertions_certificate(
                                z3_ctx,
                                &comp.aux_assertions[..orig_len],
                                false,
                            ),
                            true,
                        ));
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
                    if record_tr {
                        let raw_cert = format_assertions_certificate(
                            z3_ctx,
                            &comp.aux_assertions[..orig_len],
                            false,
                        );
                        cert_opt = Some((specialize_sat(z3_ctx, raw_cert, &model), false));
                    }
                    ChunkResult::Hit {
                        meta: hit_ob.meta,
                        witness,
                        probes,
                    }
                }
            }
        };
        if let Some((c_str, is_unsat)) = cert_opt {
            z3.push_cert(c_str, is_unsat);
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
        budget_units: u32,
        allow_split: bool,
    ) -> Result<ChunkResult<M>, String> {
        let refs: Vec<&BatchObligation<M>> = chunk.iter().collect();
        let base = self.build_active_base_constraints(&refs, false);
        let record_tr = z3.record_transcript;
        let mut cert_opt: Option<(String, bool)> = None;
        let mut fallback_nia: Option<(Vec<(String, i64)>, Option<String>)> = None;

        let initial_res = {
            let local_ctx = make_isolated_z3_context_with_budget(budget_units, false);
            let z3_ctx = &local_ctx;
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
            let orig_len = comp.aux_assertions.len();

            let solver = if !comp.used_bv_bridge {
                match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                }
            } else {
                Solver::new(z3_ctx)
            };
            configure_solver_budget(&solver, z3_ctx, budget_units, comp.used_bv_bridge);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    if record_tr {
                        cert_opt = Some((
                            format_assertions_certificate(
                                z3_ctx,
                                &comp.aux_assertions[..orig_len],
                                false,
                            ),
                            true,
                        ));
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
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 model on SAT outcome".to_string())?;
                    if comp.bilinear_obligations.is_empty() && comp.bilinear_is_exact(&model) {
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
                        if record_tr {
                            let raw_cert = format_assertions_certificate(
                                z3_ctx,
                                &comp.aux_assertions[..orig_len],
                                false,
                            );
                            cert_opt = Some((specialize_sat(z3_ctx, raw_cert, &model), false));
                        }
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

        if let Some((c_str, is_unsat)) = cert_opt {
            z3.push_cert(c_str, is_unsat);
        }
        if let Some(done) = initial_res {
            return Ok(done);
        }

        let (lia_dim_pin, lia_timeout_reason) = match fallback_nia {
            Some(pair) => pair,
            None => (Vec::new(), None),
        };
        let candidate_pins = self.build_candidate_dim_pins(&lia_dim_pin);

        enum NiaOutcome {
            Unsat(Option<String>),
            Unknown(String),
            Sat {
                hit_idx: usize,
                witness: BTreeMap<String, i64>,
                probes: BTreeMap<String, i64>,
                cert: Option<String>,
            },
        }

        let run_nia_attempt = |items: &[BatchObligation<M>],
                               pins: &[(String, i64)],
                               t_ms: u32|
         -> Result<NiaOutcome, String> {
            let local_ctx = make_isolated_z3_context_with_budget(t_ms, false);
            let z3_ctx = &local_ctx;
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
            let orig_len = comp.aux_assertions.len();
            let solver = Solver::new(z3_ctx);
            configure_nia_solver_budget(&solver, z3_ctx, t_ms, comp.used_bv_bridge);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }
            match solver.check() {
                SatResult::Unsat => {
                    let cert = if record_tr {
                        Some(format_assertions_certificate(
                            z3_ctx,
                            &comp.aux_assertions[..orig_len],
                            true,
                        ))
                    } else {
                        None
                    };
                    Ok(NiaOutcome::Unsat(cert))
                }
                SatResult::Unknown => {
                    let reason = match solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    Ok(NiaOutcome::Unknown(reason))
                }
                SatResult::Sat => {
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 QF_NIA model on SAT outcome".to_string())?;
                    let hit_idx = if items.len() == 1 {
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
                    for (pname, pexpr) in &items[hit_idx].probe_exprs {
                        let past = comp.compile_sym(pexpr)?;
                        if let Some(pv) = eval_int_ast_i64(&model, &past) {
                            probes.insert(pname.clone(), pv);
                        }
                    }
                    let witness_refs: Vec<&str> = items[hit_idx]
                        .witness_vars
                        .iter()
                        .map(|s| s.as_str())
                        .collect();
                    let witness = self.extract_int_witness(&model, &comp, &witness_refs);
                    let cert = if record_tr {
                        let raw = format_assertions_certificate(
                            z3_ctx,
                            &comp.aux_assertions[..orig_len],
                            true,
                        );
                        Some(specialize_sat(z3_ctx, raw, &model))
                    } else {
                        None
                    };
                    Ok(NiaOutcome::Sat {
                        hit_idx,
                        witness,
                        probes,
                        cert,
                    })
                }
            }
        };

        let mut nia_cert: Option<(String, bool)> = None;
        let out = {
            let mut pin_hit = None;
            for pin_set in &candidate_pins {
                if let NiaOutcome::Sat {
                    hit_idx,
                    witness,
                    probes,
                    cert,
                } = run_nia_attempt(&chunk, pin_set, 120)?
                {
                    if let Some(c) = cert {
                        nia_cert = Some((c, false));
                    }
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
            } else if allow_split && chunk.len() > 1 && lia_timeout_reason.is_some() {
                let msg = match lia_timeout_reason {
                    Some(r) => r,
                    None => String::from("Z3 returned unknown"),
                };
                ChunkResult::NeedSplit(chunk, msg)
            } else {
                let nia_budget_units = if allow_split && chunk.len() > 1 {
                    1000
                } else {
                    2500
                };
                match run_nia_attempt(&chunk, &[], nia_budget_units)? {
                    NiaOutcome::Unsat(cert) => {
                        if let Some(c) = cert {
                            nia_cert = Some((c, true));
                        }
                        ChunkResult::Unsat
                    }
                    NiaOutcome::Unknown(reason) => {
                        let rest = if allow_split { chunk } else { Vec::new() };
                        ChunkResult::NeedSplit(
                            rest,
                            format!("Z3 QF_NIA returned unknown ({})", reason),
                        )
                    }
                    NiaOutcome::Sat {
                        hit_idx,
                        witness,
                        probes,
                        cert,
                    } => {
                        if let Some(c) = cert {
                            nia_cert = Some((c, false));
                        }
                        let hit_ob = chunk.swap_remove(hit_idx);
                        ChunkResult::Hit {
                            meta: hit_ob.meta,
                            witness,
                            probes,
                        }
                    }
                }
            }
        };
        if let Some((c_str, is_unsat)) = nia_cert {
            z3.push_cert(c_str, is_unsat);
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
            let pub_k = match wv.strip_prefix("__kv_") {
                Some(clean) => clean,
                None => wv,
            };
            if !witness.contains_key(pub_k) {
                if let Some(ast) = comp.var_map.get(wv) {
                    if let Some(v) = eval_bv_ast_i64(model, ast) {
                        witness.insert(pub_k.to_string(), v);
                    }
                }
            }
        }
        for (name, ast) in &comp.var_map {
            if name.starts_with("step_") || is_opaque_sym_var(name) {
                if let Some(v) = eval_bv_ast_i64(model, ast) {
                    witness.insert(name.clone(), v);
                }
            }
        }
        for ((t_name, offset, _, _), (address, ast)) in &comp.uninterp_map {
            if let Some(v) = eval_bv_ast_i64(model, ast) {
                if let Some(addr) = eval_bv_ast_i64(model, address) {
                    witness.insert(format!("load({t_name},{addr})"), v);
                } else {
                    witness.insert(format!("load({t_name},{offset:?})"), v);
                }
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
            let pub_k = match wv.strip_prefix("__kv_") {
                Some(clean) => clean,
                None => wv,
            };
            if !witness.contains_key(pub_k) {
                if let Some(ast) = comp.var_map.get(wv) {
                    if let Some(v) = eval_int_ast_i64(model, ast) {
                        witness.insert(pub_k.to_string(), v);
                    }
                }
            }
        }
        for (name, ast) in &comp.var_map {
            if name.starts_with("step_") || is_opaque_sym_var(name) {
                if name.starts_with("__f2i_u64_") || name.starts_with("__ub_int_u64_") {
                    if let Some(v128) = eval_int_ast_i128(model, ast) {
                        if v128 >= 0 && v128 <= i128::from(u64::MAX) {
                            witness.insert(name.clone(), (v128 as u64) as i64);
                            continue;
                        }
                    }
                }
                if let Some(v) = eval_int_ast_i64(model, ast) {
                    witness.insert(name.clone(), v);
                }
            }
        }
        for ((t_name, offset, _, _), (address, ast)) in &comp.uninterp_map {
            if let Some(v) = eval_int_ast_i64(model, ast) {
                if let Some(addr) = eval_int_ast_i64(model, address) {
                    witness.insert(format!("load({t_name},{addr})"), v);
                } else {
                    witness.insert(format!("load({t_name},{offset:?})"), v);
                }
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
        budget_units: u32,
    ) -> Result<SatOutcome, String> {
        self.check_combined_int_fp(
            z3,
            guard,
            tensor_leaves,
            &[],
            fp_smt2_script,
            witness_vars,
            budget_units,
        )
    }

    pub fn check_combined_int_fp(
        &self,
        z3: &mut Z3Process,
        guard: &BoolExpr,
        tensor_leaves: &[(String, String, Option<SymExpr>)],
        int_bool_bindings: &[(String, BoolExpr)],
        fp_smt2_script: &str,
        witness_vars: &[&str],
        budget_units: u32,
    ) -> Result<SatOutcome, String> {
        if self.domain_empty {
            self.verify_static_obligation(z3, &BoolExpr::Lit(true), &BoolExpr::Lit(true));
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

        let mut used = BTreeSet::new();
        for ec in &self.exec_constraints {
            self.collect_expanded_bool_vars(ec, &mut used);
        }
        self.collect_expanded_bool_vars(guard, &mut used);
        for (_, be) in int_bool_bindings {
            self.collect_expanded_bool_vars(be, &mut used);
        }
        for (_, _, oe_opt) in tensor_leaves {
            if let Some(oe) = oe_opt {
                self.collect_expanded_sym_vars(oe, &mut used);
            }
        }

        let record_tr = z3.record_transcript;
        if int_bool_bindings.is_empty() && !fp_smt2_script.contains("fp.to_real") {
            let fp_ctx = make_isolated_z3_context_with_budget(budget_units, true);
            let fp_solver = match Solver::new_for_logic(&fp_ctx, "QF_FP") {
                Some(s) => s,
                None => Solver::new(&fp_ctx),
            };
            configure_solver_budget(&fp_solver, &fp_ctx, budget_units, true);
            fp_solver.from_string(fp_smt2_script);
            if fp_solver.check() == SatResult::Unsat {
                if record_tr {
                    z3.push_cert(sanitize_smt2_script(fp_smt2_script), true);
                }
                return Ok(SatOutcome::Unsat);
            }
        }
        let (cert_opt, out) = {
            let local_ctx = make_isolated_z3_context_with_budget(budget_units, true);
            let mut off_vars: Vec<Option<String>> = Vec::with_capacity(tensor_leaves.len());
            let mut active_offs: Vec<(usize, String)> = Vec::new();
            for (idx, (_, _, oe_opt)) in tensor_leaves.iter().enumerate() {
                if oe_opt.is_some() {
                    let oname = format!("__leaf_off_{}", idx);
                    active_offs.push((idx, oname.clone()));
                    off_vars.push(Some(oname));
                } else {
                    off_vars.push(None);
                }
            }

            let mut bridge_decls = String::new();
            for (bname, _) in int_bool_bindings {
                bridge_decls.push_str(&format!("(declare-const {} Bool)\n", bname));
            }
            for (_, oname) in &active_offs {
                bridge_decls.push_str(&format!("(declare-const {} Int)\n", oname));
            }

            let mut alias_lines = String::new();
            for i in 0..tensor_leaves.len() {
                for j in (i + 1)..tensor_leaves.len() {
                    if matches!((&tensor_leaves[i].2,&tensor_leaves[j].2),(Some(SymExpr::Const(a)),Some(SymExpr::Const(b))) if a!=b)
                        || tensor_leaves[i].1 != tensor_leaves[j].1
                    {
                        continue;
                    }
                    if let (Some(oi), Some(oj)) = (&off_vars[i], &off_vars[j]) {
                        alias_lines.push_str(&format!(
                            "(assert (=> (= {} {}) (= {} {})))\n",
                            oi, oj, tensor_leaves[i].0, tensor_leaves[j].0
                        ));
                    }
                }
            }
            let fp_inputs: Vec<_> = fp_smt2_script
                .lines()
                .filter_map(|line| {
                    line.trim()
                        .strip_prefix("(declare-const ")?
                        .strip_suffix(" (_ FloatingPoint 8 24))")
                })
                .collect();
            for (i, name) in fp_inputs.iter().enumerate() {
                alias_lines.push_str(&format!(
                    "(declare-const __kv_fp_bits_{i} (_ BitVec 32))\n(assert (= __kv_fp_bits_{i} (fp.to_ieee_bv {name})))\n"
                ));
            }
            let fp16_sources: Vec<&str> = fp_smt2_script
                .lines()
                .filter_map(|line| {
                    let rest = line.trim().strip_prefix("(declare-const ")?;
                    rest.strip_suffix(" (_ FloatingPoint 8 8))")
                        .or_else(|| rest.strip_suffix(" (_ FloatingPoint 5 11))"))
                })
                .collect();
            for (j, sname) in fp16_sources.iter().enumerate() {
                alias_lines.push_str(&format!(
                    "(declare-const __kv_fp16_bits_{j} (_ BitVec 16))\n(assert (= __kv_fp16_bits_{j} (fp.to_ieee_bv {sname})))\n"
                ));
            }
            let hazard_names: Vec<String> = fp_smt2_script
                .lines()
                .filter_map(|line| {
                    let label = line
                        .trim()
                        .strip_prefix("(declare-const __hazard_")?
                        .strip_suffix(" Bool)")?;
                    Some(format!("__hazard_{label}"))
                })
                .collect();

            let mut probe_lines = String::from("(declare-const __kv_bridge_probe Bool)\n");
            for (bname, _) in int_bool_bindings {
                probe_lines.push_str(&format!("(assert (=> __kv_bridge_probe {bname}))\n"));
            }
            for (_, oname) in &active_offs {
                probe_lines.push_str(&format!("(assert (=> __kv_bridge_probe (= {oname} 0)))\n"));
            }
            for i in 0..fp_inputs.len() {
                probe_lines.push_str(&format!(
                    "(assert (=> __kv_bridge_probe (= __kv_fp_bits_{i} #x00000000)))\n"
                ));
            }
            for j in 0..fp16_sources.len() {
                probe_lines.push_str(&format!(
                    "(assert (=> __kv_bridge_probe (= __kv_fp16_bits_{j} #x0000)))\n"
                ));
            }
            for hname in &hazard_names {
                probe_lines.push_str(&format!("(assert (=> __kv_bridge_probe {hname}))\n"));
            }

            let fp_stage = Solver::new(&local_ctx);
            let staged_script = format!("{bridge_decls}{fp_smt2_script}{alias_lines}{probe_lines}");
            fp_stage.from_string(staged_script.as_str());
            let staged_asts = fp_stage.get_assertions();
            let probe_count = int_bool_bindings.len()
                + active_offs.len()
                + fp_inputs.len()
                + fp16_sources.len()
                + hazard_names.len();
            if staged_asts.len() < probe_count {
                return Err("Incomplete staged QF_FP assertion vector".to_string());
            }
            let real_fp_len = staged_asts.len() - probe_count;
            let fp_asts = &staged_asts[..real_fp_len];
            let probe_slice = &staged_asts[real_fp_len..];
            let mut p_cursor = 0usize;

            let mut parsed_bools = Vec::with_capacity(int_bool_bindings.len());
            for _ in 0..int_bool_bindings.len() {
                let b_ast = probe_slice[p_cursor]
                    .nth_child(1)
                    .and_then(|d| d.as_bool())
                    .ok_or_else(|| "Failed extracting bridged Bool AST node".to_string())?;
                parsed_bools.push(b_ast);
                p_cursor += 1;
            }

            let mut parsed_offs = Vec::with_capacity(active_offs.len());
            for _ in 0..active_offs.len() {
                let eq_node = probe_slice[p_cursor]
                    .nth_child(1)
                    .ok_or_else(|| "Failed extracting bridged Int equality node".to_string())?;
                let c0 = eq_node
                    .nth_child(0)
                    .and_then(|d| d.as_int())
                    .ok_or_else(|| "Missing LHS Int child on bridge probe".to_string())?;
                let c1 = eq_node
                    .nth_child(1)
                    .and_then(|d| d.as_int())
                    .ok_or_else(|| "Missing RHS Int child on bridge probe".to_string())?;
                let o_ast = if c0.as_i64().is_none() { c0 } else { c1 };
                parsed_offs.push(o_ast);
                p_cursor += 1;
            }

            let mut parsed_fp_bits = Vec::with_capacity(fp_inputs.len());
            for _ in 0..fp_inputs.len() {
                let eq_node = probe_slice[p_cursor]
                    .nth_child(1)
                    .ok_or_else(|| "Failed extracting bridged BV equality node".to_string())?;
                let c0 = eq_node
                    .nth_child(0)
                    .and_then(|d| d.as_bv())
                    .ok_or_else(|| "Missing LHS BV child on bridge probe".to_string())?;
                let c1 = eq_node
                    .nth_child(1)
                    .and_then(|d| d.as_bv())
                    .ok_or_else(|| "Missing RHS BV child on bridge probe".to_string())?;
                let bv_ast = if c0.as_u64().is_none() { c0 } else { c1 };
                parsed_fp_bits.push(bv_ast);
                p_cursor += 1;
            }

            let mut parsed_fp16_bits = Vec::with_capacity(fp16_sources.len());
            for _ in 0..fp16_sources.len() {
                let eq_node = probe_slice[p_cursor]
                    .nth_child(1)
                    .ok_or_else(|| "Failed extracting bridged BV16 equality node".to_string())?;
                let c0 = eq_node
                    .nth_child(0)
                    .and_then(|d| d.as_bv())
                    .ok_or_else(|| "Missing LHS BV16 child on bridge probe".to_string())?;
                let c1 = eq_node
                    .nth_child(1)
                    .and_then(|d| d.as_bv())
                    .ok_or_else(|| "Missing RHS BV16 child on bridge probe".to_string())?;
                let bv_ast = if c0.as_u64().is_none() { c0 } else { c1 };
                parsed_fp16_bits.push(bv_ast);
                p_cursor += 1;
            }

            let mut parsed_hazards = Vec::with_capacity(hazard_names.len());
            for _ in 0..hazard_names.len() {
                let h_ast = probe_slice[p_cursor]
                    .nth_child(1)
                    .and_then(|d| d.as_bool())
                    .ok_or_else(|| "Failed extracting bridged hazard Bool AST node".to_string())?;
                parsed_hazards.push(h_ast);
                p_cursor += 1;
            }

            let mut comp = IntCompiler::new(&local_ctx, self, true);
            for d_name in &self.contract.dim_order {
                if used.contains(d_name) {
                    if let Some(dcs) = self.dim_constraints.get(d_name) {
                        for dc in dcs {
                            let ba = comp.compile_bool(dc)?;
                            comp.aux_assertions.push(ba);
                        }
                    }
                }
            }
            for ec in &self.exec_constraints {
                let ba = comp.compile_bool(ec)?;
                comp.aux_assertions.push(ba);
            }
            let ga = comp.compile_bool(guard)?;
            comp.aux_assertions.push(ga);

            for ((_, bexpr), b_ast) in int_bool_bindings.iter().zip(&parsed_bools) {
                let compiled = comp.compile_bool(bexpr)?;
                comp.aux_assertions.push(b_ast._eq(&compiled));
            }
            for (&(leaf_idx, _), ov) in active_offs.iter().zip(&parsed_offs) {
                if let Some(ref oe) = tensor_leaves[leaf_idx].2 {
                    let oa = comp.compile_sym(oe)?;
                    comp.aux_assertions.push(ov._eq(&oa));
                }
            }
            comp.aux_assertions.extend(fp_asts.iter().cloned());
            let orig_len = comp.aux_assertions.len();

            let solver = Solver::new(&local_ctx);
            configure_solver_budget(&solver, &local_ctx, budget_units, true);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    let cert = if record_tr {
                        Some((
                            format_assertions_certificate(
                                &local_ctx,
                                &comp.aux_assertions[..orig_len],
                                false,
                            ),
                            true,
                        ))
                    } else {
                        None
                    };
                    (cert, SatOutcome::Unsat)
                }
                SatResult::Unknown => {
                    let reason = match solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    (
                        None,
                        SatOutcome::Unknown(format!(
                            "Z3 combined Int+FP returned unknown ({})",
                            reason
                        )),
                    )
                }
                SatResult::Sat => {
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 model on combined Int+FP SAT".to_string())?;
                    let mut witness = self.extract_int_witness(&model, &comp, witness_vars);
                    for (name, bits_ast) in fp_inputs.iter().zip(&parsed_fp_bits) {
                        let v = model
                            .eval(bits_ast, true)
                            .and_then(|a| a.as_u64())
                            .ok_or_else(|| format!("Missing bits for {name}"))?;
                        witness.insert(format!("bits({name})"), v as i64);
                    }
                    for (sname, bits16_ast) in fp16_sources.iter().zip(&parsed_fp16_bits) {
                        if let Some(v16) = model.eval(bits16_ast, true).and_then(|a| a.as_u64()) {
                            let base_sym = match sname.strip_suffix("_source") {
                                Some(b) => b,
                                None => sname,
                            };
                            witness.insert(format!("storage_bits({base_sym})"), v16 as i64);
                        }
                    }
                    for (hname, h_ast) in hazard_names.iter().zip(&parsed_hazards) {
                        if model.eval(h_ast, true).and_then(|b| b.as_bool()) == Some(true) {
                            witness.insert(hname.clone(), 1);
                        }
                    }
                    for (&(leaf_idx, _), o_ast) in active_offs.iter().zip(&parsed_offs) {
                        if let Some(v) = eval_int_ast_i64(&model, o_ast) {
                            witness.insert(
                                format!(
                                    "offset({},{})",
                                    tensor_leaves[leaf_idx].1, tensor_leaves[leaf_idx].0
                                ),
                                v,
                            );
                        }
                    }
                    let cert = if record_tr {
                        let raw_cert = format_assertions_certificate(
                            &local_ctx,
                            &comp.aux_assertions[..orig_len],
                            false,
                        );
                        Some((specialize_sat(&local_ctx, raw_cert, &model), false))
                    } else {
                        None
                    };
                    (cert, SatOutcome::Sat(witness))
                }
            }
        };
        if let Some((c, is_unsat)) = cert_opt {
            z3.push_cert(c, is_unsat);
        }
        Ok(out)
    }

    pub fn verify_concrete_division_obligation(
        &self,
        z3: &mut Z3Process,
        obligations: &[(BoolExpr, SymExpr)],
        witness: &BTreeMap<String, i64>,
    ) -> Result<SatOutcome, String> {
        if self.domain_empty {
            self.verify_static_obligation(z3, &BoolExpr::Lit(true), &BoolExpr::Lit(true));
            return Ok(SatOutcome::Unsat);
        }
        if obligations.is_empty() {
            return Ok(SatOutcome::Unknown(
                "Concrete division witness lacks a lowered divisor obligation".to_string(),
            ));
        }

        let record_tr = z3.record_transcript;
        let (cert_opt, out) = {
            let local_ctx = make_isolated_z3_context_with_budget(1000, true);
            let fp_stage = Solver::new(&local_ctx);
            let mut comp = IntCompiler::new(&local_ctx, self, true);

            for d_name in &self.contract.dim_order {
                if let Some(dcs) = self.dim_constraints.get(d_name) {
                    for dc in dcs {
                        let ba = comp.compile_bool(dc)?;
                        comp.aux_assertions.push(ba);
                    }
                }
                if let Some(&dv) = witness.get(d_name) {
                    let da = comp.get_or_declare_var(d_name);
                    comp.aux_assertions
                        .push(da._eq(&Int::from_i64(&local_ctx, dv)));
                }
            }
            for s_name in &self.contract.scalar_order {
                if let Some(&sv) = witness.get(s_name) {
                    let sa = comp.get_or_declare_var(s_name);
                    comp.aux_assertions
                        .push(sa._eq(&Int::from_i64(&local_ctx, sv)));
                }
            }
            for ec in &self.exec_constraints {
                let ba = comp.compile_bool(ec)?;
                comp.aux_assertions.push(ba);
            }
            for coord in ["block_idx", "tid", "ctaid_x", "ctaid_y", "ctaid_z"] {
                if let Some(&cv) = witness.get(coord) {
                    let ca = comp.get_or_declare_var(coord);
                    comp.aux_assertions
                        .push(ca._eq(&Int::from_i64(&local_ctx, cv)));
                }
            }

            let mut f2i_vars = BTreeSet::new();
            let mut disjuncts = Vec::with_capacity(obligations.len());
            for (g_expr, div_expr) in obligations {
                collect_sym_vars(div_expr, &mut f2i_vars);
                let mut g_vars = BTreeSet::new();
                kverify_ir::expr::collect_bool_vars(g_expr, &mut g_vars);
                f2i_vars.extend(g_vars);
                let ga = comp.compile_bool(g_expr)?;
                let da = comp.compile_sym(div_expr)?;
                let zero_div = da._eq(&Int::from_i64(&local_ctx, 0));
                disjuncts.push(Bool::and(&local_ctx, &[&ga, &zero_div]));
            }
            let disj_refs: Vec<&Bool<'_>> = disjuncts.iter().collect();
            comp.aux_assertions.push(Bool::or(&local_ctx, &disj_refs));

            let mut fp_regs: Vec<(String, u32)> = Vec::new();
            for (wk, &wv) in witness {
                if let Some(inner) = wk.strip_prefix("bits(").and_then(|s| s.strip_suffix(')')) {
                    if let Ok(bits_u32) = u32::try_from(wv) {
                        let safe_sym = format!(
                            "__witness_fp_{}",
                            inner.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
                        );
                        fp_regs.push((safe_sym, bits_u32));
                    }
                }
            }

            let mut extra_fp_smt2 = String::new();
            for (fp_sym, bits_u32) in &fp_regs {
                extra_fp_smt2.push_str(&format!(
                    "(declare-const {fp_sym} (_ FloatingPoint 8 24))\n(assert (= {fp_sym} {}))\n",
                    f32_bits_to_smt2(*bits_u32)
                ));
            }

            for fv in f2i_vars {
                if !fv.starts_with("__f2i_") {
                    continue;
                }
                let reg_stem = fv
                    .find('%')
                    .map(|idx| &fv[idx..])
                    .map(|s| match s.find("__ssa") {
                        Some(p) => &s[..p],
                        None => s,
                    });
                let Some(stem) = reg_stem else {
                    continue;
                };
                let Some(&rv) = witness.get(stem) else {
                    continue;
                };
                let fa = comp.get_or_declare_var(&fv);
                comp.aux_assertions
                    .push(fa._eq(&Int::from_i64(&local_ctx, rv)));
                if !fp_regs.is_empty() {
                    let is_unsigned = fv.starts_with("__f2i_u32_");
                    let is_ftz = fv.contains("_ftz_");
                    let bv_target = if is_unsigned {
                        let Ok(uv) = u32::try_from(rv) else {
                            return Ok(SatOutcome::Unknown(format!(
                                "Out-of-range unsigned witness value {} for {}",
                                rv, fv
                            )));
                        };
                        format!("#x{:08x}", uv)
                    } else {
                        let Ok(sv) = i32::try_from(rv) else {
                            return Ok(SatOutcome::Unknown(format!(
                                "Out-of-range signed witness value {} for {}",
                                rv, fv
                            )));
                        };
                        format!("#x{:08x}", sv as u32)
                    };
                    let cvt_op = if is_unsigned {
                        "(_ fp.to_ubv 32)"
                    } else {
                        "(_ fp.to_sbv 32)"
                    };
                    let mut preimage_clauses = Vec::with_capacity(fp_regs.len());
                    for (fp_sym, _) in &fp_regs {
                        let src_term = if is_ftz {
                            format!(
                                "(ite (fp.isSubnormal {fp_sym}) (fp #b0 #x00 #b00000000000000000000000) {fp_sym})"
                            )
                        } else {
                            fp_sym.clone()
                        };
                        preimage_clauses.push(format!(
                            "(and (not (fp.isNaN {src_term})) (not (fp.isInfinite {src_term})) (= ({cvt_op} RTZ {src_term}) {bv_target}))"
                        ));
                    }
                    extra_fp_smt2
                        .push_str(&format!("(assert (or {}))\n", preimage_clauses.join(" ")));
                }
            }

            comp.emit_shared_factor_axioms();
            if !extra_fp_smt2.is_empty() {
                fp_stage.from_string(extra_fp_smt2.as_str());
            }
            let staged_fp = fp_stage.get_assertions();
            comp.aux_assertions.extend(staged_fp);
            let orig_len = comp.aux_assertions.len();

            let solver = Solver::new(&local_ctx);
            configure_solver_budget(&solver, &local_ctx, 1000, true);
            for a in &comp.aux_assertions {
                solver.assert(a);
            }

            match solver.check() {
                SatResult::Unsat => {
                    let cert = if record_tr {
                        Some((
                            format_assertions_certificate(
                                &local_ctx,
                                &comp.aux_assertions[..orig_len],
                                true,
                            ),
                            true,
                        ))
                    } else {
                        None
                    };
                    (cert, SatOutcome::Unsat)
                }
                SatResult::Unknown => {
                    let reason = match solver.get_reason_unknown() {
                        Some(r) => r,
                        None => "unknown".to_string(),
                    };
                    (
                        None,
                        SatOutcome::Unknown(format!(
                            "Concrete division witness check returned unknown ({})",
                            reason
                        )),
                    )
                }
                SatResult::Sat => {
                    let model = solver
                        .get_model()
                        .ok_or_else(|| "Missing Z3 model on division witness SAT".to_string())?;
                    let cert = if record_tr {
                        let raw_cert = format_assertions_certificate(
                            &local_ctx,
                            &comp.aux_assertions[..orig_len],
                            true,
                        );
                        Some((specialize_sat(&local_ctx, raw_cert, &model), false))
                    } else {
                        None
                    };
                    (cert, SatOutcome::Sat(witness.clone()))
                }
            }
        };
        if let Some((c, is_unsat)) = cert_opt {
            z3.push_cert(c, is_unsat);
        }
        Ok(out)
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
        let local_ctx = make_isolated_z3_context_with_budget(20_000, false);
        let z3_ctx = &local_ctx;
        let mut comp = IntCompiler::new(z3_ctx, self, true);
        let mut min_possible_sum: i128 = 0;
        for d_name in &self.contract.dim_order {
            comp.get_or_declare_var(d_name);
            if let Some(db) = self.contract.dims.get(d_name) {
                min_possible_sum = min_possible_sum.saturating_add(i128::from(db.min_val));
            }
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
            let rhs = int_from_i128(z3_ctx, target_v)?;
            comp.aux_assertions.push(lhs._eq(&rhs));
        }

        let solver = Solver::new(z3_ctx);
        configure_nia_solver_budget(&solver, z3_ctx, 250, comp.used_bv_bridge);
        for a in &comp.aux_assertions {
            solver.assert(a);
        }

        let dim_asts: Vec<Int<'_>> = self
            .contract
            .dim_order
            .iter()
            .map(|d| comp.get_or_declare_var(d))
            .collect();
        let dim_refs: Vec<&Int<'_>> = dim_asts.iter().collect();
        let sum_ast = Int::add(z3_ctx, &dim_refs);

        if solver.check() != SatResult::Sat {
            return Ok(None);
        }
        let extract_sol = |s: &Solver<'_>| -> Option<(BTreeMap<String, i64>, i128)> {
            let m = s.get_model()?;
            let mut map = BTreeMap::new();
            let mut acc: i128 = 0;
            for (d_name, d_ast) in self.contract.dim_order.iter().zip(dim_asts.iter()) {
                let v = eval_int_ast_i64(&m, d_ast)?;
                acc = acc.saturating_add(i128::from(v));
                map.insert(d_name.clone(), v);
            }
            Some((map, acc))
        };
        let Some((mut best_sol, mut hi_sum)) = extract_sol(&solver) else {
            return Ok(None);
        };
        let mut lo_sum = min_possible_sum;
        if lo_sum < hi_sum {
            let mut gallop: i128 = 0;
            for step_idx in 0..24 {
                let probe = lo_sum.saturating_add(gallop);
                if probe >= hi_sum {
                    break;
                }
                let probe_ast = int_from_i128(z3_ctx, probe)?;
                solver.push();
                solver.assert(&sum_ast.le(&probe_ast));
                match solver.check() {
                    SatResult::Sat => {
                        if let Some((cand_sol, cand_sum)) = extract_sol(&solver) {
                            best_sol = cand_sol;
                            hi_sum = cand_sum.min(probe);
                        }
                        solver.pop(1);
                        break;
                    }
                    SatResult::Unsat => {
                        solver.pop(1);
                        lo_sum = probe.saturating_add(1);
                        gallop = if step_idx == 0 {
                            16
                        } else {
                            gallop.saturating_mul(4)
                        };
                    }
                    SatResult::Unknown => {
                        solver.pop(1);
                        return Err("Shape optimum unproved after solver interruption".into());
                    }
                }
            }
        }
        while lo_sum < hi_sum {
            let mid = lo_sum + (hi_sum - lo_sum) / 2;
            let mid_ast = int_from_i128(z3_ctx, mid)?;
            solver.push();
            solver.assert(&sum_ast.le(&mid_ast));
            match solver.check() {
                SatResult::Sat => {
                    if let Some((cand_sol, cand_sum)) = extract_sol(&solver) {
                        best_sol = cand_sol;
                        hi_sum = cand_sum.min(mid);
                    } else {
                        solver.pop(1);
                        return Err("Missing shape optimization model".into());
                    }
                    solver.pop(1);
                }
                SatResult::Unsat => {
                    solver.pop(1);
                    lo_sum = mid.saturating_add(1);
                }
                SatResult::Unknown => {
                    solver.pop(1);
                    return Err("Shape optimization inconclusive".into());
                }
            }
        }
        Ok(Some(best_sol))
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
    uninterp_map: BTreeMap<(String, SymExpr, u8, bool), (BV<'ctx>, BV<'ctx>)>,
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
        if is_opaque_sym_var(name) {
            if let Some((lo, hi)) = self.env.var_bounds.get(name).copied() {
                self.aux_assertions
                    .push(ast.bvsge(&BV::from_i64(self.ctx, lo as i64, 64)));
                self.aux_assertions
                    .push(ast.bvsle(&BV::from_i64(self.ctx, hi as i64, 64)));
            } else {
                let (ilo, ihi) = implicit_int_domain_i128(name);
                if name.starts_with("__f2i_u64_") {
                    self.aux_assertions
                        .push(ast.bvule(&BV::from_u64(self.ctx, ihi as u64, 64)));
                } else if ilo >= i128::from(i64::MIN) && ihi <= i128::from(i64::MAX) {
                    self.aux_assertions
                        .push(ast.bvsge(&BV::from_i64(self.ctx, ilo as i64, 64)));
                    self.aux_assertions
                        .push(ast.bvsle(&BV::from_i64(self.ctx, ihi as i64, 64)));
                }
            }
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
                if is_opaque_sym_var(n) {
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
            SymExpr::TruncBits { expr: inner, bits } | SymExpr::ZeroExt { expr: inner, bits } => {
                let ia = self.compile_sym(inner)?;
                if *bits == 0 {
                    BV::from_i64(self.ctx, 0, 64)
                } else if *bits >= 64 {
                    ia
                } else {
                    ia.bvand(&BV::from_u64(self.ctx, (1u64 << *bits) - 1, 64))
                }
            }
            SymExpr::SignExt { expr: inner, bits } => {
                let ia = self.compile_sym(inner)?;
                if *bits == 0 {
                    BV::from_i64(self.ctx, 0, 64)
                } else if *bits >= 64 {
                    ia
                } else {
                    let sh = BV::from_u64(self.ctx, u64::from(64 - *bits), 64);
                    ia.bvshl(&sh).bvashr(&sh)
                }
            }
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
                    } else if let SymExpr::Var(vn) = &**n {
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
            SymExpr::SignedDiv(n, d) => self.compile_sym(n)?.bvsdiv(&self.compile_sym(d)?),
            SymExpr::SignedRem(n, d) => self.compile_sym(n)?.bvsrem(&self.compile_sym(d)?),
            SymExpr::SymDiv(n, d) => {
                if let SymExpr::Const(c) = &**d {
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
                if let SymExpr::Const(c) = &**d {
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
            SymExpr::UninterpretedLoad {
                tensor,
                index,
                bits,
                signed,
            } => {
                let key = (tensor.clone(), (**index).clone(), *bits, *signed);
                let address = self.compile_sym(index)?;
                let sym = self.fresh_bv(&format!("load_{}", tensor));
                let (lo, hi) = load_bounds(*bits, *signed).ok_or("Invalid indirect load width")?;
                let min = i64::try_from(lo).map_err(|_| "Load below signed bridge range")?;
                let max = i64::try_from(hi).map_err(|_| "Load exceeds signed bridge range")?;
                self.aux_assertions
                    .push(sym.bvsge(&BV::from_i64(self.ctx, min, 64)));
                self.aux_assertions
                    .push(sym.bvsle(&BV::from_i64(self.ctx, max, 64)));
                for ((other, _, width, sign), (addr, value)) in &self.uninterp_map {
                    if other != tensor {
                        continue;
                    }
                    if width != bits {
                        return Err(format!("Mixed-width reads of {tensor}"));
                    }
                    let same = if sign == signed {
                        sym._eq(value)
                    } else {
                        sym.extract(u32::from(*bits) - 1, 0)
                            ._eq(&value.extract(u32::from(*bits) - 1, 0))
                    };
                    self.aux_assertions.push(address._eq(addr).implies(&same));
                }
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
                }
                self.uninterp_map.insert(key, (address, sym.clone()));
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
            BoolExpr::FpCmp {
                op: CmpOp::Lt | CmpOp::Gt | CmpOp::Ne,
                unordered_true: false,
                lhs,
                rhs,
            } if lhs == rhs => Bool::from_bool(self.ctx, false),
            BoolExpr::FpCmp {
                op: CmpOp::Eq | CmpOp::Ge | CmpOp::Le,
                unordered_true: true,
                lhs,
                rhs,
            } if lhs == rhs => Bool::from_bool(self.ctx, true),
            BoolExpr::FpCmp { .. } => {
                return Err("Floating predicate requires IEEE-754 reachability".into())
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
    uninterp_map: BTreeMap<(String, SymExpr, u8, bool), (Int<'ctx>, Int<'ctx>)>,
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
        if is_opaque_sym_var(name) {
            let (lo, hi) = match self.env.var_bounds.get(name).copied() {
                Some(b) => b,
                None => implicit_int_domain_i128(name),
            };
            if let Ok(lo_a) = int_from_i128(self.ctx, lo) {
                self.aux_assertions.push(ast.ge(&lo_a));
            }
            if let Ok(hi_a) = int_from_i128(self.ctx, hi) {
                self.aux_assertions.push(ast.le(&hi_a));
            }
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
        if let SymExpr::Var(vn) = self.unwrap_scalar_expr(expr) {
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
            if let SymExpr::TruncBits { expr: inner, bits }
            | SymExpr::ZeroExt { expr: inner, bits } = expr
            {
                if *bits <= 120 {
                    let m = 1i128 << *bits;
                    if self
                        .env
                        .infer_bounds(inner)
                        .is_some_and(|(lo, hi)| lo >= 0 && hi < m)
                    {
                        expr = inner;
                        depth += 1;
                        continue;
                    }
                }
            }
            if let SymExpr::SignExt { expr: inner, bits } = expr {
                if *bits >= 1 && *bits <= 120 {
                    let h = 1i128 << (*bits - 1);
                    if self
                        .env
                        .infer_bounds(inner)
                        .is_some_and(|(lo, hi)| lo >= -h && hi < h)
                    {
                        expr = inner;
                        depth += 1;
                        continue;
                    }
                }
            }
            if let SymExpr::Var(vn) = expr {
                if !is_opaque_sym_var(vn) {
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
        if let SymExpr::Const(c) = self.unwrap_scalar_expr(den_e) {
            return self.decompose_euclid_const(num_e, *c);
        }
        let key = (
            self.unwrap_scalar_expr(num_e).clone(),
            self.unwrap_scalar_expr(den_e).clone(),
        );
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
        if d_lo <= 0 {
            return Ok((num_a.div(&den_a), num_a.modulo(&den_a)));
        }
        let q = self.fresh_int("sym_q");
        let r = self.fresh_int("sym_r");
        let q_lo = n_lo.div_euclid(if n_lo < 0 { d_lo } else { d_hi });
        let q_hi = n_hi.div_euclid(if n_hi < 0 { d_hi } else { d_lo });
        let q_lo_a = int_from_i128(self.ctx, q_lo)?;
        let q_hi_a = int_from_i128(self.ctx, q_hi)?;
        let zero = Int::from_i64(self.ctx, 0);
        self.aux_assertions.push(q.ge(&q_lo_a));
        self.aux_assertions.push(q.le(&q_hi_a));
        self.aux_assertions.push(r.ge(&zero));
        for k in 0..=2 {
            if q_lo < k && k <= q_hi {
                let cutoff = int_from_i128(self.ctx, k)?;
                let multiple = Int::mul(self.ctx, &[&cutoff, &den_a]);
                self.aux_assertions
                    .push(q.lt(&cutoff)._eq(&num_a.lt(&multiple)));
            }
        }

        let prod_a = self.build_mccormick_ast(
            &q,
            &den_a,
            (q_lo, q_hi),
            (d_lo, d_hi),
            &SymExpr::Var("__sym_q".to_string()),
            den_e,
        )?;
        let sum_a = Int::add(self.ctx, &[&prod_a, &r]);
        self.aux_assertions.push(r.lt(&den_a));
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
            (Some(xs), Some(ys)) if xs <= 64 && xs <= ys => Some((x_ast, y_ast, x_lo, x_hi)),
            (_, Some(ys)) if ys <= 64 => Some((y_ast, x_ast, y_lo, y_hi)),
            (Some(xs), _) if xs <= 64 => Some((x_ast, y_ast, x_lo, x_hi)),
            _ => None,
        };
        if let Some((disc_ast, other_ast, lo, hi)) =
            small_side.filter(|(_, _, lo, hi)| self.exact_products || lo == hi)
        {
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

    fn bv_to_int_exact(&self, bv: &BV<'ctx>, width: u32, signed: bool) -> Int<'ctx> {
        let one_bit = BV::from_u64(self.ctx, 1, 1);
        let zero_int = Int::from_i64(self.ctx, 0);
        let mut terms: Vec<Int<'ctx>> = Vec::with_capacity(width as usize);
        for k in 0..width {
            let bit = bv.extract(k, k);
            let weight = if signed && k + 1 == width {
                if width == 64 {
                    Int::from_i64(self.ctx, i64::MIN)
                } else {
                    Int::from_i64(self.ctx, -(1i64 << k))
                }
            } else {
                Int::from_i64(self.ctx, 1i64 << k)
            };
            terms.push(bit._eq(&one_bit).ite(&weight, &zero_int));
        }
        let refs: Vec<&Int<'ctx>> = terms.iter().collect();
        Int::add(self.ctx, &refs)
    }

    fn int_to_bv_exact(
        &mut self,
        ia: &Int<'ctx>,
        bounds: Option<(i128, i128)>,
        width: u32,
        signed: bool,
    ) -> BV<'ctx> {
        self.fresh_seq += 1;
        let bv = BV::new_const(self.ctx, format!("__bv_bridge_{}", self.fresh_seq), width);
        let decoded = self.bv_to_int_exact(&bv, width, signed);
        let in_range = if signed {
            let half = 1i128 << (width - 1);
            bounds.is_some_and(|(lo, hi)| lo >= -half && hi < half)
        } else {
            let lim = 1i128 << width;
            bounds.is_some_and(|(lo, hi)| lo >= 0 && hi < lim)
        };
        if in_range {
            self.aux_assertions.push(ia._eq(&decoded));
        } else {
            let q = self.fresh_int("bv_wrap_q");
            let modulus = if width == 64 {
                let two32 = Int::from_i64(self.ctx, 1i64 << 32);
                Int::mul(self.ctx, &[&two32, &two32])
            } else {
                Int::from_i64(self.ctx, 1i64 << width)
            };
            let wrapped = Int::add(self.ctx, &[&Int::mul(self.ctx, &[&modulus, &q]), &decoded]);
            self.aux_assertions.push(ia._eq(&wrapped));
        }
        bv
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
                let lbv = self.int_to_bv_exact(la, bl, width, false);
                let rbv = self.int_to_bv_exact(rb, br, width, false);
                let obv = op(&lbv, &rbv);
                return self.bv_to_int_exact(&obv, width, false);
            }
        }
        let lbv = self.int_to_bv_exact(la, bl, 64, true);
        let rbv = self.int_to_bv_exact(rb, br, 64, true);
        let obv = op(&lbv, &rbv);
        self.bv_to_int_exact(&obv, 64, true)
    }

    fn collect_mul_factors(
        &self,
        expr: &SymExpr,
        scale: &mut i128,
        factors: &mut Vec<SymExpr>,
    ) -> Result<(), String> {
        match expr {
            SymExpr::Const(c) => {
                *scale = scale
                    .checked_mul(i128::from(*c))
                    .ok_or("Integer coefficient exceeds 128 bits")?;
            }
            SymExpr::Var(vn) if !is_opaque_sym_var(vn) => {
                if let Some(se) = self.env.scalar_exprs.get(vn) {
                    return self.collect_mul_factors(se, scale, factors);
                }
                factors.push(expr.clone());
            }
            SymExpr::Mul(l, r) => {
                self.collect_mul_factors(l, scale, factors)?;
                self.collect_mul_factors(r, scale, factors)?;
            }
            other => factors.push(other.clone()),
        }
        Ok(())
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
                if is_opaque_sym_var(n) {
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
            SymExpr::TruncBits { expr: inner, bits } | SymExpr::ZeroExt { expr: inner, bits } => {
                if *bits == 0 {
                    Int::from_i64(self.ctx, 0)
                } else if *bits > 120 {
                    return Err(format!("Unsupported bit-width {} in IntCompiler", bits));
                } else {
                    let modulus = 1i128 << *bits;
                    if self
                        .env
                        .infer_bounds(inner)
                        .is_some_and(|(lo, hi)| lo >= 0 && hi < modulus)
                    {
                        self.compile_sym(inner)?
                    } else if *bits <= 62 {
                        self.decompose_euclid_const(inner, 1i64 << *bits)?.1
                    } else {
                        let ia = self.compile_sym(inner)?;
                        let ma = int_from_i128(self.ctx, modulus)?;
                        let q = self.fresh_int("trunc_q");
                        let r = self.fresh_int("trunc_r");
                        let mq = Int::mul(self.ctx, &[&ma, &q]);
                        let rhs = Int::add(self.ctx, &[&mq, &r]);
                        self.aux_assertions.push(ia._eq(&rhs));
                        self.aux_assertions.push(r.ge(&Int::from_i64(self.ctx, 0)));
                        self.aux_assertions.push(r.lt(&ma));
                        r
                    }
                }
            }
            SymExpr::SignExt { expr: inner, bits } => {
                if *bits == 0 {
                    Int::from_i64(self.ctx, 0)
                } else if *bits > 120 {
                    return Err(format!("Unsupported SignExt width {} in IntCompiler", bits));
                } else {
                    let modulus = 1i128 << *bits;
                    let half = 1i128 << (*bits - 1);
                    if self
                        .env
                        .infer_bounds(inner)
                        .is_some_and(|(lo, hi)| lo >= -half && hi < half)
                    {
                        self.compile_sym(inner)?
                    } else {
                        let peeled = match inner.as_ref() {
                            SymExpr::TruncBits { expr: e, bits: b2 }
                            | SymExpr::ZeroExt { expr: e, bits: b2 }
                            | SymExpr::SignExt { expr: e, bits: b2 }
                                if *b2 >= *bits =>
                            {
                                e.as_ref()
                            }
                            other => other,
                        };
                        let ia = self.compile_sym(peeled)?;
                        let ha = int_from_i128(self.ctx, half)?;
                        let ma = int_from_i128(self.ctx, modulus)?;
                        let shifted = Int::add(self.ctx, &[&ia, &ha]);
                        let q = self.fresh_int("sext_q");
                        let r = self.fresh_int("sext_r");
                        let mq = Int::mul(self.ctx, &[&ma, &q]);
                        let rhs = Int::add(self.ctx, &[&mq, &r]);
                        self.aux_assertions.push(shifted._eq(&rhs));
                        self.aux_assertions.push(r.ge(&Int::from_i64(self.ctx, 0)));
                        self.aux_assertions.push(r.lt(&ma));
                        Int::sub(self.ctx, &[&r, &ha])
                    }
                }
            }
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
                self.collect_mul_factors(expr, &mut scale, &mut factors)?;
                let mut factor_asts: Vec<(SymExpr, Int<'ctx>)> = Vec::with_capacity(factors.len());
                factors.sort();
                factors.sort_by_cached_key(|factor| {
                    let span = self
                        .env
                        .infer_bounds(factor)
                        .map(|(lo, hi)| hi.abs_diff(lo));
                    let axis = match factor {
                        SymExpr::Var(name) => {
                            self.env.contract.dim_order.iter().position(|d| d == name)
                        }
                        _ => None,
                    };
                    std::cmp::Reverse((span, axis))
                });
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
            SymExpr::SignedDiv(n, d) | SymExpr::SignedRem(n, d) => {
                let rem = matches!(expr, SymExpr::SignedRem(..));
                let zero = Int::from_i64(self.ctx, 0);
                let num = self.compile_sym(n)?;
                let den = self.compile_sym(d)?;
                if self.env.infer_bounds(d).is_some_and(|(l, _)| l > 0) {
                    let (q, r) = self.decompose_euclid_sym(n, d)?;
                    if self.env.infer_bounds(n).is_some_and(|(l, _)| l >= 0) {
                        if rem {
                            r
                        } else {
                            q
                        }
                    } else {
                        let adjust = Bool::and(self.ctx, &[&num.lt(&zero), &r.gt(&zero)]);
                        if rem {
                            adjust.ite(&Int::sub(self.ctx, &[&r, &den]), &r)
                        } else {
                            adjust.ite(&Int::add(self.ctx, &[&q, &Int::from_i64(self.ctx, 1)]), &q)
                        }
                    }
                } else {
                    let abs = |a: &Int<'ctx>| a.lt(&zero).ite(&a.unary_minus(), a);
                    let x = abs(&num);
                    let y = abs(&den);
                    let (neg, v) = if rem {
                        (num.lt(&zero), x.modulo(&y))
                    } else {
                        (num.lt(&zero).xor(&den.lt(&zero)), x.div(&y))
                    };
                    neg.ite(&v.unary_minus(), &v)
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
                if let SymExpr::Const(m) = &**r {
                    if let Some(res) = self.try_compile_const_bitand(l, &la, *m)? {
                        return Ok(res);
                    }
                }
                if let SymExpr::Const(m) = &**l {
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
            SymExpr::UninterpretedLoad {
                tensor,
                index,
                bits,
                signed,
            } => {
                let key = (tensor.clone(), (**index).clone(), *bits, *signed);
                let address = self.compile_sym(index)?;
                let sym = self.fresh_int(&format!("load_{}", tensor));
                let (lo, hi) = load_bounds(*bits, *signed).ok_or("Invalid indirect load width")?;
                self.aux_assertions
                    .push(sym.ge(&int_from_i128(self.ctx, lo)?));
                self.aux_assertions
                    .push(sym.le(&int_from_i128(self.ctx, hi)?));
                for ((other, _, width, sign), (addr, value)) in &self.uninterp_map {
                    if other != tensor {
                        continue;
                    }
                    if width != bits {
                        return Err(format!("Mixed-width reads of {tensor}"));
                    }
                    let same = if sign == signed {
                        sym._eq(value)
                    } else {
                        let modulus = int_from_i128(self.ctx, 1i128 << *bits)?;
                        sym.modulo(&modulus)._eq(&value.modulo(&modulus))
                    };
                    self.aux_assertions.push(address._eq(addr).implies(&same));
                }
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
                }
                self.uninterp_map.insert(key, (address, sym.clone()));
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
            BoolExpr::FpCmp {
                op: CmpOp::Lt | CmpOp::Gt | CmpOp::Ne,
                unordered_true: false,
                lhs,
                rhs,
            } if lhs == rhs => Bool::from_bool(self.ctx, false),
            BoolExpr::FpCmp {
                op: CmpOp::Eq | CmpOp::Ge | CmpOp::Le,
                unordered_true: true,
                lhs,
                rhs,
            } if lhs == rhs => Bool::from_bool(self.ctx, true),
            BoolExpr::FpCmp { .. } => {
                return Err("Floating predicate requires IEEE-754 reachability".into())
            }
            BoolExpr::Var(v) | BoolExpr::UnknownPred(v) => {
                return Err(format!("Unresolved predicate '{}' in SMT context", v));
            }
        };
        self.bool_memo.insert(bexpr.clone(), built.clone());
        Ok(built)
    }
}
