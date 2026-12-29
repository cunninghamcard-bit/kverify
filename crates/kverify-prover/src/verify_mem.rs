use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiIntType, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{LifecycleKind, MemKind};
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, collect_sym_vars, parse_contract_expr,
    split_affine_base_and_const, subst_bool, subst_sym, BoolExpr, CmpOp, SymExpr, ValueExpr,
};
use kverify_middle::model::{AnalyzedKernel, LoweredCastObligation, LoweredMemOp};

use crate::smt::{BatchObligation, BatchOutcome, RangeOutcome, SatOutcome, SmtContext, Z3Process};

struct CoalescedMemFamily<'a> {
    rep: &'a LoweredMemOp,
    base_lo: SymExpr,
    start_offset: i64,
    stride: i64,
    count: i64,
    span_bytes: i64,
    is_parametric_span: bool,
}

impl<'a> CoalescedMemFamily<'a> {
    fn instantiate(&self, ctx: &mut SmtContext<'_>, tag: &str) -> (SymExpr, SymExpr) {
        if self.is_parametric_span {
            return (self.rep.physical_lo.clone(), self.rep.physical_hi.clone());
        }
        if self.count <= 1 {
            let lo = SymExpr::add(self.base_lo.clone(), SymExpr::Const(self.start_offset));
            let hi = SymExpr::add(lo.clone(), SymExpr::Const(self.span_bytes));
            return (lo, hi);
        }
        let uk = ctx.fresh_bounded_var(&format!("uk_{}", tag), 0, self.count - 1);
        let lo = SymExpr::add(
            SymExpr::add(self.base_lo.clone(), SymExpr::Const(self.start_offset)),
            SymExpr::mul(SymExpr::Const(self.stride), SymExpr::Var(uk)),
        );
        let hi = SymExpr::add(lo.clone(), SymExpr::Const(self.span_bytes));
        (lo, hi)
    }
}

fn coalesce_mem_ops_for_bounds(mem_ops: &[LoweredMemOp]) -> Vec<CoalescedMemFamily<'_>> {
    let mut out = Vec::new();
    let mut buckets: BTreeMap<
        (
            String,
            String,
            String,
            String,
            Vec<usize>,
            BoolExpr,
            i64,
            bool,
            SymExpr,
            i64,
        ),
        Vec<(i64, &LoweredMemOp)>,
    > = BTreeMap::new();

    for mop in mem_ops {
        let span_e = cancel_affine_difference(&mop.physical_hi, &mop.physical_lo);
        let SymExpr::Const(span_b) = span_e else {
            out.push(CoalescedMemFamily {
                rep: mop,
                base_lo: mop.physical_lo.clone(),
                start_offset: 0,
                stride: 0,
                count: 1,
                span_bytes: 0,
                is_parametric_span: true,
            });
            continue;
        };
        if span_b <= 0 {
            out.push(CoalescedMemFamily {
                rep: mop,
                base_lo: mop.physical_lo.clone(),
                start_offset: 0,
                stride: 0,
                count: 1,
                span_bytes: 0,
                is_parametric_span: true,
            });
            continue;
        }
        let is_idem_const = matches!(&mop.value_expr, Some(ValueExpr::Const(_)))
            && mop.physical_lo == mop.logical_lo
            && mop.physical_hi == mop.logical_hi;
        let (base_lo, c_off) = split_affine_base_and_const(&mop.physical_lo);
        let key = (
            mop.unit.clone(),
            mop.space.clone(),
            mop.buffer.clone(),
            mop.kind.as_str().to_string(),
            mop.active_loops.clone(),
            mop.guard.clone(),
            mop.alignment_req,
            is_idem_const,
            base_lo,
            span_b,
        );
        buckets.entry(key).or_default().push((c_off, mop));
    }

    for ((_, _, _, _, _, _, _, _, base_lo, span_b), mut items) in buckets {
        items.sort_by_key(|(off, m)| (*off, m.op_id));
        let mut unique: Vec<(i64, &LoweredMemOp)> = Vec::with_capacity(items.len());
        for (off, m) in items {
            if unique.last().is_some_and(|(po, _)| *po == off) {
                continue;
            }
            unique.push((off, m));
        }
        let mut idx = 0usize;
        while idx < unique.len() {
            let (start_off, rep) = unique[idx];
            if idx + 1 >= unique.len() {
                out.push(CoalescedMemFamily {
                    rep,
                    base_lo: base_lo.clone(),
                    start_offset: start_off,
                    stride: 0,
                    count: 1,
                    span_bytes: span_b,
                    is_parametric_span: false,
                });
                break;
            }
            let stride = unique[idx + 1].0.saturating_sub(start_off);
            if stride <= 0 {
                out.push(CoalescedMemFamily {
                    rep,
                    base_lo: base_lo.clone(),
                    start_offset: start_off,
                    stride: 0,
                    count: 1,
                    span_bytes: span_b,
                    is_parametric_span: false,
                });
                idx += 1;
                continue;
            }
            let mut end = idx + 2;
            while end < unique.len() && unique[end].0.saturating_sub(unique[end - 1].0) == stride {
                end += 1;
            }
            let count = (end - idx) as i64;
            out.push(CoalescedMemFamily {
                rep,
                base_lo: base_lo.clone(),
                start_offset: start_off,
                stride,
                count,
                span_bytes: span_b,
                is_parametric_span: false,
            });
            idx = end;
        }
    }
    out.sort_by_key(|f| f.rep.op_id);
    out
}

fn extract_dim_only_conjuncts(
    bexpr: &BoolExpr,
    allowed_syms: &BTreeSet<String>,
    out: &mut Vec<BoolExpr>,
) {
    match bexpr {
        BoolExpr::And(l, r) => {
            extract_dim_only_conjuncts(l, allowed_syms, out);
            extract_dim_only_conjuncts(r, allowed_syms, out);
        }
        other => {
            let mut fvars = BTreeSet::new();
            collect_bool_vars(other, &mut fvars);
            if other.first_unknown().is_none()
                && !matches!(other, BoolExpr::Var(_))
                && fvars.iter().all(|v| allowed_syms.contains(v))
            {
                out.push(other.clone());
            }
        }
    }
}

fn build_op_can_fire_bool(
    ctx: &SmtContext<'_>,
    kernel: &AnalyzedKernel,
    active_loops: &[usize],
    guard: &BoolExpr,
) -> BoolExpr {
    let mut acc = BoolExpr::Lit(true);
    for &lp_idx in active_loops {
        if let Some(lp) = kernel.loops.get(lp_idx) {
            let mut lp_vars = BTreeSet::new();
            collect_sym_vars(&lp.trip_count, &mut lp_vars);
            if lp.trip_count.first_unknown().is_none()
                && lp_vars.iter().all(|v| ctx.allowed_symbols.contains(v))
            {
                acc = BoolExpr::and(
                    acc,
                    BoolExpr::cmp(CmpOp::Ge, lp.trip_count.clone(), SymExpr::Const(1)),
                );
            }
        }
    }
    let mut dim_conjs = Vec::new();
    extract_dim_only_conjuncts(guard, &ctx.allowed_symbols, &mut dim_conjs);
    for dc in dim_conjs {
        acc = BoolExpr::and(acc, dc);
    }
    acc
}

fn build_grid_positive_exprs(contract: &KernelContract) -> Result<(BoolExpr, SymExpr), String> {
    if let Some(lg) = &contract.launch_grid {
        let mut prod_e = parse_contract_expr(&lg.x.expr)?;
        let mut pos_b = BoolExpr::cmp(CmpOp::Ge, prod_e.clone(), SymExpr::Const(1));
        if let Some(ref y_ax) = lg.y {
            let gy_e = parse_contract_expr(&y_ax.expr)?;
            pos_b = BoolExpr::and(
                pos_b,
                BoolExpr::cmp(CmpOp::Ge, gy_e.clone(), SymExpr::Const(1)),
            );
            prod_e = SymExpr::mul(prod_e, gy_e);
        }
        if let Some(ref z_ax) = lg.z {
            let gz_e = parse_contract_expr(&z_ax.expr)?;
            pos_b = BoolExpr::and(
                pos_b,
                BoolExpr::cmp(CmpOp::Ge, gz_e.clone(), SymExpr::Const(1)),
            );
            prod_e = SymExpr::mul(prod_e, gz_e);
        }
        Ok((pos_b, prod_e))
    } else {
        let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
        let pos_b = BoolExpr::cmp(CmpOp::Ge, bdim_e.clone(), SymExpr::Const(1));
        Ok((pos_b, bdim_e))
    }
}

fn subst_block_instance_sym(expr: &SymExpr, inst_idx: usize, has_nd_grid: bool) -> SymExpr {
    let tid_var = SymExpr::Var(format!("tid{}", inst_idx));
    let dma_var = SymExpr::Var(format!("__dma_row_{}", inst_idx));
    let base = subst_sym(&subst_sym(expr, "tid", &tid_var), "__dma_row", &dma_var);
    if has_nd_grid {
        let cx = SymExpr::Var(format!("ctaid_x_{}", inst_idx));
        let cy = SymExpr::Var(format!("ctaid_y_{}", inst_idx));
        let cz = SymExpr::Var(format!("ctaid_z_{}", inst_idx));
        subst_sym(
            &subst_sym(
                &subst_sym(
                    &subst_sym(&base, "block_idx", &SymExpr::Const(0)),
                    "ctaid_x",
                    &cx,
                ),
                "ctaid_y",
                &cy,
            ),
            "ctaid_z",
            &cz,
        )
    } else {
        subst_sym(&base, "block_idx", &SymExpr::Var(format!("b{}", inst_idx)))
    }
}

fn subst_block_instance_bool(bexpr: &BoolExpr, inst_idx: usize, has_nd_grid: bool) -> BoolExpr {
    let tid_var = SymExpr::Var(format!("tid{}", inst_idx));
    let dma_var = SymExpr::Var(format!("__dma_row_{}", inst_idx));
    let base = subst_bool(&subst_bool(bexpr, "tid", &tid_var), "__dma_row", &dma_var);
    if has_nd_grid {
        let cx = SymExpr::Var(format!("ctaid_x_{}", inst_idx));
        let cy = SymExpr::Var(format!("ctaid_y_{}", inst_idx));
        let cz = SymExpr::Var(format!("ctaid_z_{}", inst_idx));
        subst_bool(
            &subst_bool(
                &subst_bool(
                    &subst_bool(&base, "block_idx", &SymExpr::Const(0)),
                    "ctaid_x",
                    &cx,
                ),
                "ctaid_y",
                &cy,
            ),
            "ctaid_z",
            &cz,
        )
    } else {
        subst_bool(&base, "block_idx", &SymExpr::Var(format!("b{}", inst_idx)))
    }
}

fn active_witness_vec(active_loops: &[usize], has_nd_grid: bool) -> Vec<String> {
    let mut v = vec![
        "block_idx".to_string(),
        "tid".to_string(),
        "sub_block_idx".to_string(),
    ];
    if has_nd_grid {
        v.push("ctaid_x".to_string());
        v.push("ctaid_y".to_string());
        v.push("ctaid_z".to_string());
    }
    if !active_loops.is_empty() {
        v.push("step".to_string());
    }
    if active_loops.len() >= 2 {
        v.push("step_1".to_string());
    }
    if active_loops.len() >= 3 {
        v.push("step_2".to_string());
    }
    v
}

pub fn verify_memory_safety(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings: Vec<Finding> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();
    let has_nd_grid = contract.has_nd_grid();

    if let Some(lg) = &contract.launch_grid {
        if let Some(cc) = lg.cluster_ctas {
            if cc > arch.max_cluster_ctas {
                let mut witness = BTreeMap::new();
                witness.insert("cluster_ctas".to_string(), cc);
                findings.push(Finding {
                    category: "abi".to_string(),
                    rule_id: "LAUNCH_ABI_OVERFLOW".to_string(),
                    message: format!(
                        "Cluster CTA count {} exceeds silicon max_cluster_ctas ({})",
                        cc, arch.max_cluster_ctas
                    ),
                    witness,
                });
            }
        }
        let launch_axes = [
            ("x", Some(&lg.x)),
            ("y", lg.y.as_ref()),
            ("z", lg.z.as_ref()),
        ];
        for (axis_name, axis_opt) in launch_axes {
            if let Some(axis_spec) = axis_opt {
                let run_zero: Result<(), String> = (|| {
                    let ctx = SmtContext::new(contract)?;
                    let axis_e = parse_contract_expr(&axis_spec.expr)?;
                    let ob = BatchObligation {
                        guard: BoolExpr::Lit(true),
                        violation: BoolExpr::cmp(CmpOp::Lt, axis_e.clone(), SymExpr::Const(1)),
                        witness_vars: Vec::new(),
                        probe_exprs: vec![("__launch_zero_probe".to_string(), axis_e)],
                        meta: (),
                    };
                    match ctx.check_batch(z3, vec![ob])? {
                        BatchOutcome::AllUnsat => {}
                        BatchOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive launch zero-dimension check on launch_grid.{}: {}",
                                axis_name, r
                            ));
                        }
                        BatchOutcome::Hit {
                            mut witness,
                            probes,
                            ..
                        } => {
                            let probed =
                                probes.get("__launch_zero_probe").copied().map_or(0, |v| v);
                            witness.insert(format!("launch_grid_{}", axis_name), probed);
                            findings.push(Finding {
                                category: "abi".to_string(),
                                rule_id: "LAUNCH_ABI_ZERO_DIMENSION".to_string(),
                                message: format!(
                                    "Launch grid axis {} ('{}') admits non-positive CTA count {} <= 0",
                                    axis_name, axis_spec.expr, probed
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = run_zero {
                    unknowns.push(e);
                }

                if let Some(abi_ty) = axis_spec.abi_type {
                    let run_launch: Result<(), String> = (|| {
                        let ctx = SmtContext::new(contract)?;
                        let axis_e = parse_contract_expr(&axis_spec.expr)?;
                        let min_v = 1i128.max(abi_ty.min_i128());
                        let max_v = abi_ty.max_i128();
                        let guard = BoolExpr::cmp(CmpOp::Ge, axis_e.clone(), SymExpr::Const(1));
                        match ctx.check_range_violation(
                            z3,
                            &guard,
                            &axis_e,
                            &axis_e,
                            min_v,
                            max_v,
                            &[],
                            Some(&axis_e),
                        )? {
                            RangeOutcome::Unsat => {}
                            RangeOutcome::Unknown(r) => {
                                unknowns.push(format!(
                                    "Inconclusive launch ABI obligation on launch_grid.{}: {}",
                                    axis_name, r
                                ));
                            }
                            RangeOutcome::Sat {
                                mut witness,
                                probed,
                            } => {
                                witness.insert(format!("launch_grid_{}", axis_name), probed);
                                findings.push(Finding {
                                    category: "abi".to_string(),
                                    rule_id: "LAUNCH_ABI_OVERFLOW".to_string(),
                                    message: format!(
                                        "Launch grid axis {} ('{}') violates {} {}-bit launch descriptor range [{}, {}]",
                                        axis_name,
                                        axis_spec.expr,
                                        if abi_ty.signed { "signed" } else { "unsigned" },
                                        abi_ty.bits,
                                        min_v,
                                        max_v
                                    ),
                                    witness,
                                });
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = run_launch {
                        unknowns.push(e);
                    }
                }
            }
        }
    } else {
        let run_bdim_zero: Result<(), String> = (|| {
            let ctx = SmtContext::new(contract)?;
            let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
            let ob = BatchObligation {
                guard: BoolExpr::Lit(true),
                violation: BoolExpr::cmp(CmpOp::Lt, bdim_e.clone(), SymExpr::Const(1)),
                witness_vars: Vec::new(),
                probe_exprs: vec![("__launch_bdim_probe".to_string(), bdim_e)],
                meta: (),
            };
            match ctx.check_batch(z3, vec![ob])? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive launch zero-dimension check on block_dim_expr: {}",
                        r
                    ));
                }
                BatchOutcome::Hit {
                    mut witness,
                    probes,
                    ..
                } => {
                    let probed = probes.get("__launch_bdim_probe").copied().map_or(0, |v| v);
                    witness.insert("block_dim".to_string(), probed);
                    findings.push(Finding {
                        category: "abi".to_string(),
                        rule_id: "LAUNCH_ABI_ZERO_DIMENSION".to_string(),
                        message: format!(
                            "Launch block_dim_expr ('{}') admits non-positive CTA count {} <= 0",
                            contract.block_dim_expr, probed
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_bdim_zero {
            unknowns.push(e);
        }
    }

    for s_name in &contract.scalar_order {
        if let Some(sb) = contract.scalar_bindings.get(s_name) {
            if let Some(abi_ty) = sb.abi_type {
                let run_scalar_abi: Result<(), String> = (|| {
                    let ctx = SmtContext::new(contract)?;
                    let s_expr = parse_contract_expr(&sb.expr)?;
                    let min_v = abi_ty.min_i128();
                    let max_v = abi_ty.max_i128();
                    match ctx.check_range_violation(
                        z3,
                        &BoolExpr::Lit(true),
                        &s_expr,
                        &s_expr,
                        min_v,
                        max_v,
                        &[],
                        Some(&s_expr),
                    )? {
                        RangeOutcome::Unsat => {}
                        RangeOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive scalar ABI obligation on {}: {}",
                                s_name, r
                            ));
                        }
                        RangeOutcome::Sat {
                            mut witness,
                            probed,
                        } => {
                            if witness.is_empty() {
                                witness.insert(s_name.clone(), probed);
                            }
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "NARROW_INTEGER_OVERFLOW".to_string(),
                                message: format!(
                                    "Host-to-device ABI scalar '{}' ('{}') overflows {} {}-bit range [{}, {}]",
                                    s_name,
                                    sb.expr,
                                    if abi_ty.signed { "signed" } else { "unsigned" },
                                    abi_ty.bits,
                                    min_v,
                                    max_v
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = run_scalar_abi {
                    unknowns.push(e);
                }
            }
        }
    }

    struct CoalescedCast<'a> {
        rep: &'a LoweredCastObligation,
        base_expr: SymExpr,
        min_offset: i64,
        max_offset: i64,
    }
    let mut cast_groups: BTreeMap<(u32, bool, Vec<usize>, BoolExpr, SymExpr), CoalescedCast<'_>> =
        BTreeMap::new();
    for cob in &kernel.cast_obligations {
        if cob.bits == 0 {
            let key = (
                0,
                cob.signed,
                cob.active_loops.clone(),
                cob.guard.clone(),
                cob.expr.clone(),
            );
            cast_groups.entry(key).or_insert(CoalescedCast {
                rep: cob,
                base_expr: cob.expr.clone(),
                min_offset: 0,
                max_offset: 0,
            });
        } else {
            let (base_e, c_off) = split_affine_base_and_const(&cob.expr);
            let key = (
                cob.bits,
                cob.signed,
                cob.active_loops.clone(),
                cob.guard.clone(),
                base_e.clone(),
            );
            match cast_groups.get_mut(&key) {
                Some(g) => {
                    if c_off < g.min_offset {
                        g.min_offset = c_off;
                    }
                    if c_off > g.max_offset {
                        g.max_offset = c_off;
                        g.rep = cob;
                    }
                }
                None => {
                    cast_groups.insert(
                        key,
                        CoalescedCast {
                            rep: cob,
                            base_expr: base_e,
                            min_offset: c_off,
                            max_offset: c_off,
                        },
                    );
                }
            }
        }
    }

    let mut div_by_loops: BTreeMap<Vec<usize>, Vec<&LoweredCastObligation>> = BTreeMap::new();
    let mut narrow_by_loops: BTreeMap<Vec<usize>, Vec<CoalescedCast<'_>>> = BTreeMap::new();
    let mut wide_u64_casts: Vec<CoalescedCast<'_>> = Vec::new();

    for (_, cg) in cast_groups {
        if cg.rep.bits == 0 {
            div_by_loops
                .entry(cg.rep.active_loops.clone())
                .or_default()
                .push(cg.rep);
        } else {
            let abi_ty = AbiIntType {
                bits: cg.rep.bits.min(64),
                signed: cg.rep.signed,
            };
            if abi_ty.min_i128() >= i128::from(i64::MIN)
                && abi_ty.max_i128() <= i128::from(i64::MAX)
            {
                narrow_by_loops
                    .entry(cg.rep.active_loops.clone())
                    .or_default()
                    .push(cg);
            } else {
                wide_u64_casts.push(cg);
            }
        }
    }

    let mut found_div_zero = false;
    for (active_loops, div_cobs) in div_by_loops {
        if found_div_zero {
            break;
        }
        let run_div: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for cob in div_cobs {
                if !z3.record_transcript {
                    if let Some((lo, hi)) = ctx.infer_bounds(&cob.expr) {
                        if lo > 0 || hi < 0 {
                            continue;
                        }
                    }
                }
                batch.push(BatchObligation {
                    guard: cob.guard.clone(),
                    violation: BoolExpr::cmp(CmpOp::Eq, cob.expr.clone(), SymExpr::Const(0)),
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: cob,
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive divisor obligation: {}", r));
                }
                BatchOutcome::Hit { meta, witness, .. } => {
                    found_div_zero = true;
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "INTEGER_DIVIDE_BY_ZERO".to_string(),
                        message: format!(
                            "Integer division/remainder at {} admits zero divisor",
                            meta.site
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_div {
            unknowns.push(e);
        }
    }

    let mut found_narrow_cast = false;
    for (active_loops, cgs) in narrow_by_loops {
        if found_narrow_cast {
            break;
        }
        let run_narrow: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for cg in cgs {
                let cob = cg.rep;
                let abi_ty = AbiIntType {
                    bits: cob.bits.min(64),
                    signed: cob.signed,
                };
                let min_v = abi_ty.min_i128();
                let max_v = abi_ty.max_i128();
                let lo_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.min_offset));
                let hi_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.max_offset));
                if !z3.record_transcript {
                    if let (Some((lo_b, _)), Some((_, hi_b))) =
                        (ctx.infer_bounds(&lo_expr), ctx.infer_bounds(&hi_expr))
                    {
                        if lo_b >= min_v && hi_b <= max_v {
                            continue;
                        }
                    }
                }
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, lo_expr, SymExpr::Const(min_v as i64)),
                    BoolExpr::cmp(CmpOp::Gt, hi_expr, SymExpr::Const(max_v as i64)),
                );
                batch.push(BatchObligation {
                    guard: cob.guard.clone(),
                    violation: viol,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (cob, min_v, max_v),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive cast obligation: {}", r));
                }
                BatchOutcome::Hit {
                    meta: (cob, min_v, max_v),
                    witness,
                    ..
                } => {
                    found_narrow_cast = true;
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "NARROW_INTEGER_OVERFLOW".to_string(),
                        message: format!(
                            "Expression at {} overflows {} {}-bit range [{}, {}]",
                            cob.site,
                            if cob.signed { "signed" } else { "unsigned" },
                            cob.bits,
                            min_v,
                            max_v
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_narrow {
            unknowns.push(e);
        }
    }

    for cg in wide_u64_casts {
        if found_narrow_cast {
            break;
        }
        let cob = cg.rep;
        let run_wide: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &cob.active_loops)?;
            let abi_ty = AbiIntType {
                bits: cob.bits.min(64),
                signed: cob.signed,
            };
            let min_v = abi_ty.min_i128();
            let max_v = abi_ty.max_i128();
            let lo_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.min_offset));
            let hi_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.max_offset));
            let wvars = active_witness_vec(&cob.active_loops, has_nd_grid);
            let wrefs: Vec<&str> = wvars.iter().map(|s| s.as_str()).collect();
            match ctx.check_range_violation(
                z3, &cob.guard, &lo_expr, &hi_expr, min_v, max_v, &wrefs, None,
            )? {
                RangeOutcome::Unsat => {}
                RangeOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive cast obligation at {}: {}",
                        cob.site, r
                    ));
                }
                RangeOutcome::Sat { witness, .. } => {
                    found_narrow_cast = true;
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "NARROW_INTEGER_OVERFLOW".to_string(),
                        message: format!(
                            "Expression at {} overflows {} {}-bit range [{}, {}]",
                            cob.site,
                            if cob.signed { "signed" } else { "unsigned" },
                            cob.bits,
                            min_v,
                            max_v
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_wide {
            unknowns.push(e);
        }
    }

    let coalesced_mops = coalesce_mem_ops_for_bounds(&kernel.mem_ops);

    let mut sram_groups: BTreeMap<(String, String, Vec<usize>), Vec<&CoalescedMemFamily<'_>>> =
        BTreeMap::new();
    let mut gm_ro_groups: BTreeMap<(String, Vec<usize>), Vec<&LoweredMemOp>> = BTreeMap::new();
    let mut gm_oob_groups: BTreeMap<(String, Vec<usize>), Vec<&CoalescedMemFamily<'_>>> =
        BTreeMap::new();
    let mut gm_align_groups: BTreeMap<(String, Vec<usize>), Vec<&CoalescedMemFamily<'_>>> =
        BTreeMap::new();
    let mut gm_race_groups: BTreeMap<(String, Vec<usize>), Vec<&CoalescedMemFamily<'_>>> =
        BTreeMap::new();

    for fam in &coalesced_mops {
        let mop = fam.rep;
        if arch.sram_pools.contains_key(&mop.space) {
            sram_groups
                .entry((
                    mop.space.clone(),
                    mop.buffer.clone(),
                    mop.active_loops.clone(),
                ))
                .or_default()
                .push(fam);
        }
        if mop.space == "gm" {
            if let Some(t_spec) = contract.tensors.get(&mop.buffer) {
                if (mop.kind == MemKind::Write || mop.kind == MemKind::AtomicRmw)
                    && t_spec.access == "read_only"
                {
                    gm_ro_groups
                        .entry((mop.buffer.clone(), mop.active_loops.clone()))
                        .or_default()
                        .push(mop);
                }
                gm_oob_groups
                    .entry((mop.buffer.clone(), mop.active_loops.clone()))
                    .or_default()
                    .push(fam);
                if mop.alignment_req > t_spec.elem_bytes.max(1) {
                    gm_align_groups
                        .entry((mop.buffer.clone(), mop.active_loops.clone()))
                        .or_default()
                        .push(fam);
                }
                let is_idempotent_const_init = matches!(&mop.value_expr, Some(ValueExpr::Const(_)))
                    && mop.physical_lo == mop.logical_lo
                    && mop.physical_hi == mop.logical_hi;
                if mop.kind == MemKind::Write && !is_idempotent_const_init {
                    gm_race_groups
                        .entry((mop.buffer.clone(), mop.active_loops.clone()))
                        .or_default()
                        .push(fam);
                }
            }
        }
    }

    let mut seen_sram_viol: BTreeSet<(String, String)> = BTreeSet::new();
    for ((space, buffer, active_loops), fams) in sram_groups {
        if seen_sram_viol.contains(&(space.clone(), buffer.clone())) {
            continue;
        }
        let Some(pool) = arch.sram_pools.get(&space) else {
            continue;
        };
        let run_sram: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for fam in fams {
                let mop = fam.rep;
                let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "sram");
                let req_align = mop.alignment_req.max(1);
                let align_viol = if req_align <= 1 {
                    BoolExpr::Lit(false)
                } else {
                    BoolExpr::cmp(
                        CmpOp::Ne,
                        SymExpr::Mod(Box::new(fam_lo.clone()), req_align),
                        SymExpr::Const(0),
                    )
                };
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, fam_lo, SymExpr::Const(0)),
                    BoolExpr::or(
                        BoolExpr::cmp(
                            CmpOp::Gt,
                            fam_hi.clone(),
                            SymExpr::Const(pool.user_allocatable_bytes),
                        ),
                        align_viol,
                    ),
                );
                batch.push(BatchObligation {
                    guard: mop.guard.clone(),
                    violation: viol,
                    witness_vars: wvars.clone(),
                    probe_exprs: vec![("__sram_hi_probe".to_string(), fam_hi)],
                    meta: (mop, req_align),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive SRAM bounds check on {}:{}: {}",
                        space, buffer, r
                    ));
                }
                BatchOutcome::Hit {
                    meta: (mop, req_align),
                    witness,
                    probes,
                } => {
                    let hi_eval = probes.get("__sram_hi_probe").copied().map_or(0, |v| v);
                    let reserved_hit =
                        hi_eval > pool.user_allocatable_bytes && hi_eval <= pool.physical_bytes;
                    let detail = if reserved_hit {
                        format!(
                            "intrudes into system-reserved top region [{}, {})",
                            pool.user_allocatable_bytes, pool.physical_bytes
                        )
                    } else {
                        format!(
                            "violates [0, {}) or {}B alignment",
                            pool.user_allocatable_bytes, req_align
                        )
                    };
                    seen_sram_viol.insert((space.clone(), buffer.clone()));
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION".to_string(),
                        message: format!(
                            "On-chip {} on {}:{} {}",
                            mop.kind.as_str(),
                            space,
                            buffer,
                            detail
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_sram {
            unknowns.push(e);
        }
    }

    let mut seen_ro_mut: BTreeSet<String> = BTreeSet::new();
    for ((buffer, active_loops), mops) in gm_ro_groups {
        if seen_ro_mut.contains(&buffer) {
            continue;
        }
        let run_ro: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for mop in mops {
                batch.push(BatchObligation {
                    guard: BoolExpr::Lit(true),
                    violation: mop.guard.clone(),
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (),
                });
            }
            if let BatchOutcome::Hit { witness, .. } = ctx.check_batch(z3, batch)? {
                seen_ro_mut.insert(buffer.clone());
                findings.push(Finding {
                    category: "memory".to_string(),
                    rule_id: "READ_ONLY_INPUT_MUTATION".to_string(),
                    message: format!("Kernel mutates read_only contract tensor '{}'", buffer),
                    witness,
                });
            }
            Ok(())
        })();
        if let Err(e) = run_ro {
            unknowns.push(e);
        }
    }

    let mut seen_gm_oob: BTreeSet<String> = BTreeSet::new();
    for ((buffer, active_loops), fams) in gm_oob_groups {
        if seen_gm_oob.contains(&buffer) {
            continue;
        }
        let Some(t_spec) = contract.tensors.get(&buffer) else {
            continue;
        };
        let run_gm: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let alloc_e = SymExpr::mul(
                parse_contract_expr(&t_spec.total_elements_expr)?,
                SymExpr::Const(t_spec.elem_bytes),
            );
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for fam in fams {
                let mop = fam.rep;
                let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "gm");
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, fam_lo, SymExpr::Const(0)),
                    BoolExpr::cmp(CmpOp::Gt, fam_hi, alloc_e.clone()),
                );
                batch.push(BatchObligation {
                    guard: mop.guard.clone(),
                    violation: viol,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: mop,
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive GM bounds check on {}: {}", buffer, r));
                }
                BatchOutcome::Hit {
                    meta: mop, witness, ..
                } => {
                    seen_gm_oob.insert(buffer.clone());
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "GM_OUT_OF_BOUNDS".to_string(),
                        message: format!(
                            "Physical {} footprint on gm:{} exceeds allocated [0, {} * {})",
                            mop.kind.as_str(),
                            buffer,
                            t_spec.total_elements_expr,
                            t_spec.elem_bytes
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_gm {
            unknowns.push(e);
        }
    }

    let mut seen_gm_align: BTreeSet<String> = BTreeSet::new();
    for ((buffer, active_loops), fams) in gm_align_groups {
        if seen_gm_align.contains(&buffer) {
            continue;
        }
        let run_align: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            let wvars = active_witness_vec(&active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for fam in fams {
                let mop = fam.rep;
                let (fam_lo, _) = fam.instantiate(&mut ctx, "gma");
                let viol = BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Mod(Box::new(fam_lo), mop.alignment_req),
                    SymExpr::Const(0),
                );
                batch.push(BatchObligation {
                    guard: mop.guard.clone(),
                    violation: viol,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: mop,
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive GM vector alignment check on {}: {}",
                        buffer, r
                    ));
                }
                BatchOutcome::Hit {
                    meta: mop, witness, ..
                } => {
                    seen_gm_align.insert(buffer.clone());
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "GM_ALIGNMENT_VIOLATION".to_string(),
                        message: format!(
                            "Vectorized {} on gm:{} violates required {}B alignment",
                            mop.kind.as_str(),
                            buffer,
                            mop.alignment_req
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_align {
            unknowns.push(e);
        }
    }

    let mut seen_gm_race: BTreeSet<String> = BTreeSet::new();
    for ((buffer, active_loops), fams) in gm_race_groups {
        if seen_gm_race.contains(&buffer) {
            continue;
        }
        let run_race: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            let mut race_wvars: Vec<String> = Vec::new();
            if has_nd_grid {
                let axes = [
                    ("ctaid_x", Some(contract.grid_x_expr())),
                    ("ctaid_y", contract.grid_y_expr()),
                    ("ctaid_z", contract.grid_z_expr()),
                ];
                let mut neq_disj = BoolExpr::Lit(false);
                for (base_var, gopt) in axes {
                    let ge = match gopt {
                        Some(gs) => parse_contract_expr(gs)?,
                        None => SymExpr::Const(1),
                    };
                    let g_bounds = ctx.infer_bounds(&ge);
                    let c1_name = format!("{}_1", base_var);
                    let c2_name = format!("{}_2", base_var);
                    ctx.declare_var(&c1_name);
                    ctx.declare_var(&c2_name);
                    if let Some((_, hi)) = g_bounds {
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
                    ctx.add_constraint(BoolExpr::cmp(CmpOp::Lt, SymExpr::Var(c2_name.clone()), ge));
                    neq_disj = BoolExpr::or(
                        neq_disj,
                        BoolExpr::cmp(
                            CmpOp::Ne,
                            SymExpr::Var(c1_name.clone()),
                            SymExpr::Var(c2_name.clone()),
                        ),
                    );
                    race_wvars.push(c1_name);
                    race_wvars.push(c2_name);
                }
                ctx.add_constraint(neq_disj);
            } else {
                let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
                let b_bounds = ctx.infer_bounds(&bdim_e);
                ctx.declare_var("b1");
                ctx.declare_var("b2");
                if let Some((_, hi)) = b_bounds {
                    ctx.set_var_bounds_i128("b1", 0, (hi - 1).max(0));
                    ctx.set_var_bounds_i128("b2", 0, (hi - 1).max(0));
                }
                ctx.add_constraint(BoolExpr::cmp(CmpOp::Ge, bdim_e.clone(), SymExpr::Const(2)));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var("b1".to_string()),
                    SymExpr::Const(0),
                ));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Lt,
                    SymExpr::Var("b1".to_string()),
                    bdim_e.clone(),
                ));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var("b2".to_string()),
                    SymExpr::Const(0),
                ));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Lt,
                    SymExpr::Var("b2".to_string()),
                    bdim_e,
                ));
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Var("b1".to_string()),
                    SymExpr::Var("b2".to_string()),
                ));
                race_wvars.push("b1".to_string());
                race_wvars.push("b2".to_string());
            }

            let max_tid = (contract.threads_per_block - 1).max(0);
            ctx.declare_bounded_var("tid1", 0, max_tid);
            ctx.declare_bounded_var("tid2", 0, max_tid);
            let sub_cap = arch.sub_cores_per_core.max(1);
            ctx.declare_bounded_var("sub_block_idx", 0, (sub_cap - 1).max(0));
            race_wvars.push("tid1".to_string());
            race_wvars.push("tid2".to_string());

            for &lp_idx in &active_loops {
                if let Some(lp) = kernel.loops.get(lp_idx) {
                    let iv1_name = format!("{}_b1", lp.iv_name);
                    let iv2_name = format!("{}_b2", lp.iv_name);
                    ctx.declare_var(&iv1_name);
                    ctx.declare_var(&iv2_name);
                }
            }

            for &lp_idx in &active_loops {
                if let Some(lp) = kernel.loops.get(lp_idx) {
                    let mut tc1 = subst_block_instance_sym(&lp.trip_count, 1, has_nd_grid);
                    let mut tc2 = subst_block_instance_sym(&lp.trip_count, 2, has_nd_grid);
                    for &other_idx in &active_loops {
                        if other_idx != lp_idx {
                            if let Some(olp) = kernel.loops.get(other_idx) {
                                tc1 = subst_sym(
                                    &tc1,
                                    &olp.iv_name,
                                    &SymExpr::Var(format!("{}_b1", olp.iv_name)),
                                );
                                tc2 = subst_sym(
                                    &tc2,
                                    &olp.iv_name,
                                    &SymExpr::Var(format!("{}_b2", olp.iv_name)),
                                );
                            }
                        }
                    }
                    let b_t1 = ctx.infer_bounds(&tc1);
                    let b_t2 = ctx.infer_bounds(&tc2);
                    let iv1_name = format!("{}_b1", lp.iv_name);
                    let iv2_name = format!("{}_b2", lp.iv_name);
                    if let Some((_, hi)) = b_t1 {
                        ctx.set_var_bounds_i128(&iv1_name, 0, (hi - 1).max(0));
                    }
                    if let Some((_, hi)) = b_t2 {
                        ctx.set_var_bounds_i128(&iv2_name, 0, (hi - 1).max(0));
                    }
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var(iv1_name.clone()),
                        SymExpr::Const(0),
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Lt,
                        SymExpr::Var(iv1_name.clone()),
                        tc1,
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var(iv2_name.clone()),
                        SymExpr::Const(0),
                    ));
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Lt,
                        SymExpr::Var(iv2_name.clone()),
                        tc2,
                    ));
                    race_wvars.push(iv1_name);
                    race_wvars.push(iv2_name);
                }
            }

            let mut batch = Vec::new();
            for fam in fams {
                let mop = fam.rep;
                let (fam_lo1, fam_hi1) = fam.instantiate(&mut ctx, "gmr1");
                let (fam_lo2, fam_hi2) = fam.instantiate(&mut ctx, "gmr2");
                let mut g1 = subst_block_instance_bool(&mop.guard, 1, has_nd_grid);
                let mut g2 = subst_block_instance_bool(&mop.guard, 2, has_nd_grid);
                let mut lo1 = subst_block_instance_sym(&fam_lo1, 1, has_nd_grid);
                let mut hi1 = subst_block_instance_sym(&fam_hi1, 1, has_nd_grid);
                let mut lo2 = subst_block_instance_sym(&fam_lo2, 2, has_nd_grid);
                let mut hi2 = subst_block_instance_sym(&fam_hi2, 2, has_nd_grid);
                for &lp_idx in &active_loops {
                    if let Some(lp) = kernel.loops.get(lp_idx) {
                        let iv1_v = SymExpr::Var(format!("{}_b1", lp.iv_name));
                        let iv2_v = SymExpr::Var(format!("{}_b2", lp.iv_name));
                        g1 = subst_bool(&g1, &lp.iv_name, &iv1_v);
                        lo1 = subst_sym(&lo1, &lp.iv_name, &iv1_v);
                        hi1 = subst_sym(&hi1, &lp.iv_name, &iv1_v);
                        g2 = subst_bool(&g2, &lp.iv_name, &iv2_v);
                        lo2 = subst_sym(&lo2, &lp.iv_name, &iv2_v);
                        hi2 = subst_sym(&hi2, &lp.iv_name, &iv2_v);
                    }
                }
                if !z3.record_transcript && ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2)
                {
                    continue;
                }
                let guard = BoolExpr::and(g1, g2);
                let overlap = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lo1, hi2),
                    BoolExpr::cmp(CmpOp::Lt, lo2, hi1),
                );
                batch.push(BatchObligation {
                    guard,
                    violation: overlap,
                    witness_vars: race_wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (),
                });
            }

            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive inter-block write race check on {}: {}",
                        buffer, r
                    ));
                }
                BatchOutcome::Hit { witness, .. } => {
                    seen_gm_race.insert(buffer.clone());
                    findings.push(Finding {
                        category: "memory".to_string(),
                        rule_id: "INTER_BLOCK_PHYSICAL_WRITE_RACE".to_string(),
                        message: format!(
                            "Concurrent blocks overwrite overlapping physical bytes on gm:{} (including coarse DMA/tail granularity)",
                            buffer
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = run_race {
            unknowns.push(e);
        }
    }

    for lop in &kernel.lifecycle_ops {
        if lop.space == "gm"
            && lop.kind == LifecycleKind::TmaTensorWrite
            && !seen_ro_mut.contains(&lop.target)
        {
            if let Some(t_spec) = contract.tensors.get(&lop.target) {
                if t_spec.access == "read_only" {
                    let run_tma_ro: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, kernel, &lop.active_loops)?;
                        let wvars = active_witness_vec(&lop.active_loops, has_nd_grid);
                        let wrefs: Vec<&str> = wvars.iter().map(|s| s.as_str()).collect();
                        if let SatOutcome::Sat(witness) =
                            ctx.check_single(z3, &BoolExpr::Lit(true), &lop.guard, &wrefs)?
                        {
                            seen_ro_mut.insert(lop.target.clone());
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "READ_ONLY_INPUT_MUTATION".to_string(),
                                message: format!(
                                    "TMA store mutates read_only contract tensor '{}'",
                                    lop.target
                                ),
                                witness,
                            });
                        }
                        Ok(())
                    })();
                    if let Err(e) = run_tma_ro {
                        unknowns.push(e);
                    }
                }
            }
        }
    }

    for t_name in &contract.tensor_order {
        if let Some(t_spec) = contract.tensors.get(t_name) {
            if t_spec.must_read == Some(true) {
                let run_dead_in: Result<(), String> = (|| {
                    let ctx = SmtContext::new(contract)?;
                    let tot_e = parse_contract_expr(&t_spec.total_elements_expr)?;
                    let (grid_pos_b, _) = build_grid_positive_exprs(contract)?;
                    let mut any_fire = BoolExpr::Lit(false);
                    for mop in &kernel.mem_ops {
                        if mop.space == "gm"
                            && mop.buffer == *t_name
                            && (mop.kind == MemKind::Read || mop.kind == MemKind::AtomicRmw)
                        {
                            any_fire = BoolExpr::or(
                                any_fire,
                                build_op_can_fire_bool(&ctx, kernel, &mop.active_loops, &mop.guard),
                            );
                        }
                    }
                    for lop in &kernel.lifecycle_ops {
                        if lop.space == "gm"
                            && lop.target == *t_name
                            && lop.kind == LifecycleKind::TmaTensorRead
                        {
                            any_fire = BoolExpr::or(
                                any_fire,
                                build_op_can_fire_bool(&ctx, kernel, &lop.active_loops, &lop.guard),
                            );
                        }
                    }
                    let guard = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Ge, tot_e, SymExpr::Const(1)),
                        grid_pos_b,
                    );
                    let no_reads = BoolExpr::not(any_fire);
                    match ctx.check_single(z3, &guard, &no_reads, &[])? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive input consumption check on {}: {}",
                                t_name, r
                            ));
                        }
                        SatOutcome::Sat(witness) => {
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "DEAD_CONTRACT_INPUT".to_string(),
                                message: format!(
                                    "Mandatory contract input tensor '{}' is unread across all active kernel paths",
                                    t_name
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = run_dead_in {
                    unknowns.push(e);
                }
            }

            if t_spec.access == "write_only" || t_spec.updated_slice_bytes_expr.is_some() {
                let run_cov: Result<(), String> = (|| {
                    let ctx = SmtContext::new(contract)?;
                    let req_bytes_e = match &t_spec.updated_slice_bytes_expr {
                        Some(ue) => parse_contract_expr(ue)?,
                        None => SymExpr::mul(
                            parse_contract_expr(&t_spec.total_elements_expr)?,
                            SymExpr::Const(t_spec.elem_bytes),
                        ),
                    };
                    let (grid_pos_b, grid_total_e) = build_grid_positive_exprs(contract)?;
                    let mut any_fire = BoolExpr::Lit(false);
                    let mut has_tma_write = false;
                    let mut per_cta_byte_terms: Vec<SymExpr> = Vec::new();
                    let mut capacity_exact = true;

                    for mop in &kernel.mem_ops {
                        if mop.space == "gm"
                            && mop.buffer == *t_name
                            && (mop.kind == MemKind::Write || mop.kind == MemKind::AtomicRmw)
                        {
                            any_fire = BoolExpr::or(
                                any_fire,
                                build_op_can_fire_bool(&ctx, kernel, &mop.active_loops, &mop.guard),
                            );
                            let span_e =
                                SymExpr::sub(mop.logical_hi.clone(), mop.logical_lo.clone());
                            let mut term_e = SymExpr::mul(
                                span_e,
                                SymExpr::Const(contract.threads_per_block.max(1)),
                            );
                            for &lp_idx in &mop.active_loops {
                                if let Some(lp) = kernel.loops.get(lp_idx) {
                                    let clamped_trip = SymExpr::Ite {
                                        cond: Box::new(BoolExpr::cmp(
                                            CmpOp::Gt,
                                            lp.trip_count.clone(),
                                            SymExpr::Const(0),
                                        )),
                                        then_val: Box::new(lp.trip_count.clone()),
                                        else_val: Box::new(SymExpr::Const(0)),
                                    };
                                    term_e = SymExpr::mul(term_e, clamped_trip);
                                } else {
                                    capacity_exact = false;
                                }
                            }
                            let mut tvars = BTreeSet::new();
                            collect_sym_vars(&term_e, &mut tvars);
                            if term_e.first_unknown().is_none()
                                && tvars.iter().all(|v| ctx.allowed_symbols.contains(v))
                            {
                                per_cta_byte_terms.push(term_e);
                            } else {
                                capacity_exact = false;
                            }
                        }
                    }
                    for lop in &kernel.lifecycle_ops {
                        if lop.space == "gm"
                            && lop.target == *t_name
                            && lop.kind == LifecycleKind::TmaTensorWrite
                        {
                            has_tma_write = true;
                            any_fire = BoolExpr::or(
                                any_fire,
                                build_op_can_fire_bool(&ctx, kernel, &lop.active_loops, &lop.guard),
                            );
                        }
                    }

                    let guard = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Ge, req_bytes_e.clone(), SymExpr::Const(1)),
                        grid_pos_b,
                    );
                    let no_writes = BoolExpr::not(any_fire);
                    match ctx.check_single(z3, &guard, &no_writes, &[])? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive output write reachability check on {}: {}",
                                t_name, r
                            ));
                            return Ok(());
                        }
                        SatOutcome::Sat(witness) => {
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "OUTPUT_COVERAGE_GAP".to_string(),
                                message: format!(
                                    "Output tensor '{}' admits non-empty required slice with zero executed global writes",
                                    t_name
                                ),
                                witness,
                            });
                            return Ok(());
                        }
                    }

                    if !has_tma_write && capacity_exact && !per_cta_byte_terms.is_empty() {
                        let mut sum_per_cta = per_cta_byte_terms[0].clone();
                        for extra in per_cta_byte_terms.iter().skip(1) {
                            sum_per_cta = SymExpr::add(sum_per_cta, extra.clone());
                        }
                        let total_cap_e = SymExpr::mul(grid_total_e, sum_per_cta);
                        let cap_viol = BoolExpr::cmp(CmpOp::Lt, total_cap_e, req_bytes_e);
                        if let Ok(SatOutcome::Sat(witness)) =
                            ctx.check_single(z3, &guard, &cap_viol, &[])
                        {
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "OUTPUT_COVERAGE_GAP".to_string(),
                                message: format!(
                                    "Maximum written byte volume across all launched blocks and loop trips falls short of required slice on '{}'",
                                    t_name
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = run_cov {
                    unknowns.push(e);
                }
            }
        }
    }

    (findings, unknowns)
}
