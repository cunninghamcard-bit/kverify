use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiIntType, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{LifecycleKind, MemKind};
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, parse_contract_expr, split_affine_base_and_const,
    subst_bool, subst_sym, BoolExpr, SymExpr, ValueExpr,
};
use kverify_middle::model::{AnalyzedKernel, LoweredMemOp};

use crate::smt::{smt_i128, smt_int, SatOutcome, SmtContext, Z3Process};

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
        let uk = ctx.fresh_var(&format!("uk_{}", tag));
        ctx.set_var_bounds(&uk, 0, self.count - 1);
        ctx.assertions.push(format!("(>= {} 0)", uk));
        ctx.assertions
            .push(format!("(< {} {})", uk, smt_int(self.count)));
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
            String,
            i64,
            bool,
            String,
            i64,
        ),
        (SymExpr, Vec<(i64, &LoweredMemOp)>),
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
            format!("{:?}", mop.guard),
            mop.alignment_req,
            is_idem_const,
            format!("{:?}", base_lo),
            span_b,
        );
        let entry = buckets.entry(key).or_insert_with(|| (base_lo, Vec::new()));
        entry.1.push((c_off, mop));
    }

    for ((_, _, _, _, _, _, _, _, _, span_b), (base_lo, mut items)) in buckets {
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
            while end < unique.len()
                && unique[end].0.saturating_sub(unique[end - 1].0) == stride
            {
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
            if fvars.iter().all(|v| allowed_syms.contains(v)) {
                out.push(other.clone());
            }
        }
    }
}

fn build_op_can_fire_smt(
    ctx: &mut SmtContext<'_>,
    kernel: &AnalyzedKernel,
    active_loops: &[usize],
    guard: &BoolExpr,
) -> Result<String, String> {
    let mut parts: Vec<String> = Vec::new();
    for &lp_idx in active_loops {
        if let Some(lp) = kernel.loops.get(lp_idx) {
            let ts = ctx.lower_sym(&lp.trip_count)?;
            parts.push(format!("(>= {} 1)", ts));
        }
    }
    let allowed_snapshot = ctx.allowed_symbols.clone();
    let mut dim_conjs = Vec::new();
    extract_dim_only_conjuncts(guard, &allowed_snapshot, &mut dim_conjs);
    for dc in &dim_conjs {
        if let Ok(ds) = ctx.lower_bool(dc) {
            parts.push(ds);
        }
    }
    if parts.is_empty() {
        Ok("true".to_string())
    } else if parts.len() == 1 {
        Ok(parts.remove(0))
    } else {
        Ok(format!("(and {})", parts.join(" ")))
    }
}

fn build_grid_positive_smt(
    ctx: &mut SmtContext<'_>,
    contract: &KernelContract,
) -> Result<(String, String), String> {
    if let Some(lg) = &contract.launch_grid {
        let mut pos_parts = Vec::new();
        let mut prod_e = parse_contract_expr(&lg.x.expr)?;
        let gx_s = ctx.lower_sym(&prod_e)?;
        pos_parts.push(format!("(>= {} 1)", gx_s));
        if let Some(ref y_ax) = lg.y {
            let gy_e = parse_contract_expr(&y_ax.expr)?;
            let gy_s = ctx.lower_sym(&gy_e)?;
            pos_parts.push(format!("(>= {} 1)", gy_s));
            prod_e = SymExpr::mul(prod_e, gy_e);
        }
        if let Some(ref z_ax) = lg.z {
            let gz_e = parse_contract_expr(&z_ax.expr)?;
            let gz_s = ctx.lower_sym(&gz_e)?;
            pos_parts.push(format!("(>= {} 1)", gz_s));
            prod_e = SymExpr::mul(prod_e, gz_e);
        }
        let prod_s = ctx.lower_sym(&prod_e)?;
        let pos_s = if pos_parts.len() == 1 {
            pos_parts.remove(0)
        } else {
            format!("(and {})", pos_parts.join(" "))
        };
        Ok((pos_s, prod_s))
    } else {
        let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
        let bdim_s = ctx.lower_sym(&bdim_e)?;
        Ok((format!("(>= {} 1)", bdim_s), bdim_s))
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
                &subst_sym(&subst_sym(&base, "block_idx", &SymExpr::Const(0)), "ctaid_x", &cx),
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
                &subst_bool(&subst_bool(&base, "block_idx", &SymExpr::Const(0)), "ctaid_x", &cx),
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

fn active_witness_slice(active_loops: &[usize], has_nd_grid: bool) -> Vec<&'static str> {
    let mut v = vec!["block_idx", "tid", "sub_block_idx"];
    if has_nd_grid {
        v.push("ctaid_x");
        v.push("ctaid_y");
        v.push("ctaid_z");
    }
    if !active_loops.is_empty() {
        v.push("step");
    }
    if active_loops.len() >= 2 {
        v.push("step_1");
    }
    if active_loops.len() >= 3 {
        v.push("step_2");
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
                let mut witness = std::collections::BTreeMap::new();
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
                    let mut ctx = SmtContext::new(contract)?;
                    let axis_e = parse_contract_expr(&axis_spec.expr)?;
                    let val_s = ctx.lower_sym(&axis_e)?;
                    let axis_probe = ctx.declare_var("__launch_zero_probe");
                    ctx.assertions.push(format!("(= {} {})", axis_probe, val_s));
                    let viol = format!("(< {} 1)", val_s);
                    match ctx.check_sat(z3, &[viol], &["__launch_zero_probe"])? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive launch zero-dimension check on launch_grid.{}: {}",
                                axis_name, r
                            ));
                        }
                        SatOutcome::Sat(mut witness) => {
                            let probed = witness.remove("__launch_zero_probe").map_or(0, |v| v);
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
                        let mut ctx = SmtContext::new(contract)?;
                        let axis_e = parse_contract_expr(&axis_spec.expr)?;
                        let val_s = ctx.lower_sym(&axis_e)?;
                        let axis_probe = ctx.declare_var("__launch_axis_probe");
                        ctx.assertions.push(format!("(= {} {})", axis_probe, val_s));
                        let min_v = 1i128.max(abi_ty.min_i128());
                        let max_v = abi_ty.max_i128();
                        let viol = format!(
                            "(and (>= {} 1) (or (< {} {}) (> {} {})))",
                            val_s,
                            val_s,
                            smt_i128(min_v),
                            val_s,
                            smt_i128(max_v)
                        );
                        match ctx.check_sat(z3, &[viol], &["__launch_axis_probe"])? {
                            SatOutcome::Unsat => {}
                            SatOutcome::Unknown(r) => {
                                unknowns.push(format!(
                                    "Inconclusive launch ABI obligation on launch_grid.{}: {}",
                                    axis_name, r
                                ));
                            }
                            SatOutcome::Sat(mut witness) => {
                                let probed = witness.remove("__launch_axis_probe").map_or(0, |v| v);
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
            let mut ctx = SmtContext::new(contract)?;
            let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
            let val_s = ctx.lower_sym(&bdim_e)?;
            let bdim_probe = ctx.declare_var("__launch_bdim_probe");
            ctx.assertions.push(format!("(= {} {})", bdim_probe, val_s));
            let viol = format!("(< {} 1)", val_s);
            match ctx.check_sat(z3, &[viol], &["__launch_bdim_probe"])? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive launch zero-dimension check on block_dim_expr: {}",
                        r
                    ));
                }
                SatOutcome::Sat(mut witness) => {
                    let probed = witness.remove("__launch_bdim_probe").map_or(0, |v| v);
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
                    let mut ctx = SmtContext::new(contract)?;
                    let s_expr = parse_contract_expr(&sb.expr)?;
                    let val_s = ctx.lower_sym(&s_expr)?;
                    let s_probe = ctx.declare_var("__abi_scalar_probe");
                    ctx.assertions.push(format!("(= {} {})", s_probe, val_s));
                    let min_v = abi_ty.min_i128();
                    let max_v = abi_ty.max_i128();
                    let viol = format!(
                        "(or (< {} {}) (> {} {}))",
                        val_s,
                        smt_i128(min_v),
                        val_s,
                        smt_i128(max_v)
                    );
                    match ctx.check_sat(z3, &[viol], &["__abi_scalar_probe"])? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive scalar ABI obligation on {}: {}",
                                s_name, r
                            ));
                        }
                        SatOutcome::Sat(mut witness) => {
                            let probed = witness.remove("__abi_scalar_probe").map_or(0, |v| v);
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
        rep: &'a kverify_middle::model::LoweredCastObligation,
        base_expr: SymExpr,
        min_offset: i64,
        max_offset: i64,
    }
    let mut cast_groups: BTreeMap<
        (u32, bool, Vec<usize>, String, String),
        CoalescedCast<'_>,
    > = BTreeMap::new();
    for cob in &kernel.cast_obligations {
        if cob.bits == 0 {
            let key = (
                0,
                cob.signed,
                cob.active_loops.clone(),
                format!("{:?}", cob.guard),
                format!("{:?}", cob.expr),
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
                format!("{:?}", cob.guard),
                format!("{:?}", base_e),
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

    let mut cast_inconclusive_strikes = 0usize;
    for (_, cg) in cast_groups {
        if !findings.is_empty() {
            z3.has_refutation = true;
        }
        let strike_cap = if findings.is_empty() { 2 } else { 1 };
        if cast_inconclusive_strikes >= strike_cap {
            break;
        }
        let cob = cg.rep;
        let run_res: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &cob.active_loops)?;
            if cob.bits == 0 {
                if let Some((lo, hi)) = ctx.infer_bounds(&cob.expr) {
                    if lo > 0 || hi < 0 {
                        return Ok(());
                    }
                }
                let val_s = ctx.lower_sym(&cob.expr)?;
                let guard_s = ctx.lower_bool(&cob.guard)?;
                let wvars = active_witness_slice(&cob.active_loops, has_nd_grid);
                let viol = format!("(= {} 0)", val_s);
                match ctx.check_sat(z3, &[guard_s, viol], &wvars)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        cast_inconclusive_strikes += 1;
                        unknowns.push(format!(
                            "Inconclusive divisor obligation at {}: {}",
                            cob.site, r
                        ));
                    }
                    SatOutcome::Sat(witness) => {
                        findings.push(Finding {
                            category: "memory".to_string(),
                            rule_id: "INTEGER_DIVIDE_BY_ZERO".to_string(),
                            message: format!(
                                "Integer division/remainder at {} admits zero divisor",
                                cob.site
                            ),
                            witness,
                        });
                    }
                }
                return Ok(());
            }
            let abi_ty = AbiIntType {
                bits: cob.bits.min(64),
                signed: cob.signed,
            };
            let min_v = abi_ty.min_i128();
            let max_v = abi_ty.max_i128();
            let lo_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.min_offset));
            let hi_expr = SymExpr::add(cg.base_expr.clone(), SymExpr::Const(cg.max_offset));
            if let (Some((lo_b, _)), Some((_, hi_b))) =
                (ctx.infer_bounds(&lo_expr), ctx.infer_bounds(&hi_expr))
            {
                if lo_b >= min_v && hi_b <= max_v {
                    return Ok(());
                }
            }
            let lo_val_s = ctx.lower_sym(&lo_expr)?;
            let hi_val_s = if cg.min_offset == cg.max_offset {
                lo_val_s.clone()
            } else {
                ctx.lower_sym(&hi_expr)?
            };
            let guard_s = ctx.lower_bool(&cob.guard)?;
            let wvars = active_witness_slice(&cob.active_loops, has_nd_grid);
            let viol = format!(
                "(or (< {} {}) (> {} {}))",
                lo_val_s,
                smt_i128(min_v),
                hi_val_s,
                smt_i128(max_v)
            );
            match ctx.check_sat(z3, &[guard_s, viol], &wvars)? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    cast_inconclusive_strikes += 1;
                    unknowns.push(format!("Inconclusive cast obligation at {}: {}", cob.site, r));
                }
                SatOutcome::Sat(witness) => {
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
        if let Err(e) = run_res {
            unknowns.push(e);
        }
    }

    let mut seen_sram_viol: BTreeSet<(String, String)> = BTreeSet::new();
    let mut seen_gm_oob: BTreeSet<String> = BTreeSet::new();
    let mut seen_gm_align: BTreeSet<String> = BTreeSet::new();
    let mut seen_gm_race: BTreeSet<String> = BTreeSet::new();
    let mut inconclusive_strikes: BTreeMap<(&'static str, String), usize> = BTreeMap::new();

    let coalesced_mops = coalesce_mem_ops_for_bounds(&kernel.mem_ops);
    for fam in &coalesced_mops {
        if !findings.is_empty() {
            z3.has_refutation = true;
        }
        let mop = fam.rep;
        let strike_cap = if findings.is_empty() { 2 } else { 1 };
        if let Some(pool) = arch.sram_pools.get(&mop.space) {
            let sram_strike_key = ("sram", format!("{}:{}", mop.space, mop.buffer));
            if seen_sram_viol.contains(&(mop.space.clone(), mop.buffer.clone()))
                || inconclusive_strikes
                    .get(&sram_strike_key)
                    .copied()
                    .map_or(0, |c| c)
                    >= strike_cap
            {
                continue;
            }
            let run_sram: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "sram");
                let lo_s = ctx.lower_sym(&fam_lo)?;
                let hi_s = ctx.lower_sym(&fam_hi)?;
                let g_s = ctx.lower_bool(&mop.guard)?;
                let req_align = mop.alignment_req.max(1);
                let (_, align_rem) =
                    ctx.decompose_euclid(&lo_s, &format!("sram_align_{}", mop.op_id), req_align)?;
                let hi_probe = ctx.declare_var("__sram_hi_probe");
                ctx.assertions.push(format!("(= {} {})", hi_probe, hi_s));
                let viol = format!(
                    "(or (< {} 0) (> {} {}) (not (= {} 0)))",
                    lo_s,
                    hi_s,
                    smt_int(pool.user_allocatable_bytes),
                    align_rem
                );
                let mut wvars = active_witness_slice(&mop.active_loops, has_nd_grid);
                wvars.push("__sram_hi_probe");
                match ctx.check_sat(z3, &[g_s, viol], &wvars)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        *inconclusive_strikes.entry(sram_strike_key).or_insert(0) += 1;
                        unknowns.push(format!(
                            "Inconclusive SRAM bounds check on {}:{}: {}",
                            mop.space, mop.buffer, r
                        ));
                    }
                    SatOutcome::Sat(mut witness) => {
                        let hi_eval = witness.remove("__sram_hi_probe").map_or(0, |v| v);
                        let reserved_hit = hi_eval > pool.user_allocatable_bytes
                            && hi_eval <= pool.physical_bytes;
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
                        seen_sram_viol.insert((mop.space.clone(), mop.buffer.clone()));
                        findings.push(Finding {
                            category: "memory".to_string(),
                            rule_id: "SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION".to_string(),
                            message: format!(
                                "On-chip {} on {}:{} {}",
                                mop.kind.as_str(),
                                mop.space,
                                mop.buffer,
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

        if mop.space == "gm" {
            if let Some(t_spec) = contract.tensors.get(&mop.buffer) {
                if (mop.kind == MemKind::Write || mop.kind == MemKind::AtomicRmw)
                    && t_spec.access == "read_only"
                {
                    let run_ro: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                        let gs = ctx.lower_bool(&mop.guard)?;
                        let wvars = active_witness_slice(&mop.active_loops, has_nd_grid);
                        if let SatOutcome::Sat(witness) = ctx.check_sat(z3, &[gs], &wvars)? {
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "READ_ONLY_INPUT_MUTATION".to_string(),
                                message: format!(
                                    "Kernel mutates read_only contract tensor '{}'",
                                    mop.buffer
                                ),
                                witness,
                            });
                        }
                        Ok(())
                    })();
                    if let Err(e) = run_ro {
                        unknowns.push(e);
                    }
                }

                let strike_cap = if findings.is_empty() { 2 } else { 1 };
                let oob_strike_key = ("gm_oob", mop.buffer.clone());
                let run_gm: Result<(), String> = (|| {
                    if seen_gm_oob.contains(&mop.buffer)
                        || inconclusive_strikes
                            .get(&oob_strike_key)
                            .copied()
                            .map_or(0, |c| c)
                            >= strike_cap
                    {
                        return Ok(());
                    }
                    let mut ctx = SmtContext::new(contract)?;
                    ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                    let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "gm");
                    let alloc_e = SymExpr::mul(
                        parse_contract_expr(&t_spec.total_elements_expr)?,
                        SymExpr::Const(t_spec.elem_bytes),
                    );
                    let alloc_s = ctx.lower_sym(&alloc_e)?;
                    let gs = ctx.lower_bool(&mop.guard)?;
                    let plo_s = ctx.lower_sym(&fam_lo)?;
                    let phi_s = ctx.lower_sym(&fam_hi)?;
                    let viol = format!("(or (< {} 0) (> {} {}))", plo_s, phi_s, alloc_s);
                    let wvars = active_witness_slice(&mop.active_loops, has_nd_grid);
                    match ctx.check_sat(z3, &[gs, viol], &wvars)? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            *inconclusive_strikes
                                .entry(("gm_oob", mop.buffer.clone()))
                                .or_insert(0) += 1;
                            unknowns.push(format!(
                                "Inconclusive GM bounds check on {}: {}",
                                mop.buffer, r
                            ));
                        }
                        SatOutcome::Sat(witness) => {
                            seen_gm_oob.insert(mop.buffer.clone());
                            findings.push(Finding {
                                category: "memory".to_string(),
                                rule_id: "GM_OUT_OF_BOUNDS".to_string(),
                                message: format!(
                                    "Physical {} footprint on gm:{} exceeds allocated [0, {} * {})",
                                    mop.kind.as_str(),
                                    mop.buffer,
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

                let strike_cap = if findings.is_empty() { 2 } else { 1 };
                let align_strike_key = ("gm_align", mop.buffer.clone());
                if mop.alignment_req > t_spec.elem_bytes.max(1)
                    && !seen_gm_align.contains(&mop.buffer)
                    && inconclusive_strikes
                        .get(&align_strike_key)
                        .copied()
                        .map_or(0, |c| c)
                        < strike_cap
                {
                    let run_align: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                        let (fam_lo, _) = fam.instantiate(&mut ctx, "gma");
                        let gs = ctx.lower_bool(&mop.guard)?;
                        let plo_s = ctx.lower_sym(&fam_lo)?;
                        let (_, rem_s) = ctx.decompose_euclid(
                            &plo_s,
                            &format!("gm_align_{}", mop.op_id),
                            mop.alignment_req,
                        )?;
                        let viol = format!("(not (= {} 0))", rem_s);
                        let wvars = active_witness_slice(&mop.active_loops, has_nd_grid);
                        match ctx.check_sat(z3, &[gs, viol], &wvars)? {
                            SatOutcome::Unsat => {}
                            SatOutcome::Unknown(r) => {
                                *inconclusive_strikes.entry(align_strike_key).or_insert(0) += 1;
                                unknowns.push(format!(
                                    "Inconclusive GM vector alignment check on {}: {}",
                                    mop.buffer, r
                                ));
                            }
                            SatOutcome::Sat(witness) => {
                                seen_gm_align.insert(mop.buffer.clone());
                                findings.push(Finding {
                                    category: "memory".to_string(),
                                    rule_id: "GM_ALIGNMENT_VIOLATION".to_string(),
                                    message: format!(
                                        "Vectorized {} on gm:{} violates required {}B alignment",
                                        mop.kind.as_str(),
                                        mop.buffer,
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

                let is_idempotent_const_init = matches!(
                    &mop.value_expr,
                    Some(ValueExpr::Const(_))
                ) && mop.physical_lo == mop.logical_lo
                    && mop.physical_hi == mop.logical_hi;
                let strike_cap = if findings.is_empty() { 2 } else { 1 };
                let race_strike_key = ("gm_race", mop.buffer.clone());
                if mop.kind == MemKind::Write
                    && !is_idempotent_const_init
                    && !seen_gm_race.contains(&mop.buffer)
                    && inconclusive_strikes
                        .get(&race_strike_key)
                        .copied()
                        .map_or(0, |c| c)
                        < strike_cap
                {
                    let run_race: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "gmr");
                        let mut race_wvars: Vec<String> = Vec::new();
                        if has_nd_grid {
                            let axes = [
                                ("ctaid_x", Some(contract.grid_x_expr())),
                                ("ctaid_y", contract.grid_y_expr()),
                                ("ctaid_z", contract.grid_z_expr()),
                            ];
                            let mut neq_terms: Vec<String> = Vec::new();
                            for (base_var, gopt) in axes {
                                let ge = match gopt {
                                    Some(gs) => parse_contract_expr(gs)?,
                                    None => SymExpr::Const(1),
                                };
                                let g_bounds = ctx.infer_bounds(&ge);
                                let gs = ctx.lower_sym(&ge)?;
                                let c1_name = format!("{}_1", base_var);
                                let c2_name = format!("{}_2", base_var);
                                let c1 = ctx.declare_var(&c1_name);
                                let c2 = ctx.declare_var(&c2_name);
                                if let Some((_, hi)) = g_bounds {
                                    ctx.set_var_bounds_i128(&c1_name, 0, (hi - 1).max(0));
                                    ctx.set_var_bounds_i128(&c2_name, 0, (hi - 1).max(0));
                                }
                                ctx.assertions.push(format!("(>= {} 1)", gs));
                                ctx.assertions.push(format!("(>= {} 0)", c1));
                                ctx.assertions.push(format!("(< {} {})", c1, gs));
                                ctx.assertions.push(format!("(>= {} 0)", c2));
                                ctx.assertions.push(format!("(< {} {})", c2, gs));
                                neq_terms.push(format!("(not (= {} {}))", c1, c2));
                                race_wvars.push(c1_name);
                                race_wvars.push(c2_name);
                            }
                            ctx.assertions
                                .push(format!("(or {})", neq_terms.join(" ")));
                        } else {
                            let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
                            let b_bounds = ctx.infer_bounds(&bdim_e);
                            let bdim_s = ctx.lower_sym(&bdim_e)?;
                            let b1 = ctx.declare_var("b1");
                            let b2 = ctx.declare_var("b2");
                            if let Some((_, hi)) = b_bounds {
                                ctx.set_var_bounds_i128("b1", 0, (hi - 1).max(0));
                                ctx.set_var_bounds_i128("b2", 0, (hi - 1).max(0));
                            }
                            ctx.assertions.push(format!("(>= {} 2)", bdim_s));
                            ctx.assertions.push(format!("(>= {} 0)", b1));
                            ctx.assertions.push(format!("(< {} {})", b1, bdim_s));
                            ctx.assertions.push(format!("(>= {} 0)", b2));
                            ctx.assertions.push(format!("(< {} {})", b2, bdim_s));
                            ctx.assertions.push(format!("(not (= {} {}))", b1, b2));
                            race_wvars.push("b1".to_string());
                            race_wvars.push("b2".to_string());
                        }

                        let tid1 = ctx.declare_var("tid1");
                        let tid2 = ctx.declare_var("tid2");
                        let max_tid = (contract.threads_per_block - 1).max(0);
                        ctx.set_var_bounds("tid1", 0, max_tid);
                        ctx.set_var_bounds("tid2", 0, max_tid);
                        let sub_id = ctx.declare_var("sub_block_idx");
                        ctx.set_var_bounds(
                            "sub_block_idx",
                            0,
                            (arch.sub_cores_per_core - 1).max(0),
                        );
                        race_wvars.push("tid1".to_string());
                        race_wvars.push("tid2".to_string());

                        ctx.assertions.push(format!("(>= {} 0)", tid1));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid1,
                            smt_int(contract.threads_per_block)
                        ));
                        ctx.assertions.push(format!("(>= {} 0)", tid2));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid2,
                            smt_int(contract.threads_per_block)
                        ));
                        ctx.assertions.push(format!("(>= {} 0)", sub_id));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            sub_id,
                            smt_int(arch.sub_cores_per_core.max(1))
                        ));

                        let mut g1 = subst_block_instance_bool(&mop.guard, 1, has_nd_grid);
                        let mut g2 = subst_block_instance_bool(&mop.guard, 2, has_nd_grid);
                        let mut lo1 = subst_block_instance_sym(&fam_lo, 1, has_nd_grid);
                        let mut hi1 = subst_block_instance_sym(&fam_hi, 1, has_nd_grid);
                        let mut lo2 = subst_block_instance_sym(&fam_lo, 2, has_nd_grid);
                        let mut hi2 = subst_block_instance_sym(&fam_hi, 2, has_nd_grid);

                        for &lp_idx in &mop.active_loops {
                            if let Some(lp) = kernel.loops.get(lp_idx) {
                                let tc1 =
                                    subst_block_instance_sym(&lp.trip_count, 1, has_nd_grid);
                                let tc2 =
                                    subst_block_instance_sym(&lp.trip_count, 2, has_nd_grid);
                                let b_t1 = ctx.infer_bounds(&tc1);
                                let b_t2 = ctx.infer_bounds(&tc2);
                                let iv1_name = format!("{}_b1", lp.iv_name);
                                let iv2_name = format!("{}_b2", lp.iv_name);
                                let iv1 = ctx.declare_var(&iv1_name);
                                let iv2 = ctx.declare_var(&iv2_name);
                                if let Some((_, hi)) = b_t1 {
                                    ctx.set_var_bounds_i128(&iv1_name, 0, (hi - 1).max(0));
                                }
                                if let Some((_, hi)) = b_t2 {
                                    ctx.set_var_bounds_i128(&iv2_name, 0, (hi - 1).max(0));
                                }
                                let ts1 = ctx.lower_sym(&tc1)?;
                                let ts2 = ctx.lower_sym(&tc2)?;
                                ctx.assertions.push(format!("(>= {} 0)", iv1));
                                ctx.assertions.push(format!("(< {} {})", iv1, ts1));
                                ctx.assertions.push(format!("(>= {} 0)", iv2));
                                ctx.assertions.push(format!("(< {} {})", iv2, ts2));
                                g1 = subst_bool(&g1, &lp.iv_name, &SymExpr::Var(iv1_name.clone()));
                                lo1 = subst_sym(&lo1, &lp.iv_name, &SymExpr::Var(iv1_name.clone()));
                                hi1 = subst_sym(&hi1, &lp.iv_name, &SymExpr::Var(iv1_name.clone()));
                                g2 = subst_bool(&g2, &lp.iv_name, &SymExpr::Var(iv2_name.clone()));
                                lo2 = subst_sym(&lo2, &lp.iv_name, &SymExpr::Var(iv2_name.clone()));
                                hi2 = subst_sym(&hi2, &lp.iv_name, &SymExpr::Var(iv2_name.clone()));
                                race_wvars.push(iv1_name);
                                race_wvars.push(iv2_name);
                            }
                        }

                        let g1_s = ctx.lower_bool(&g1)?;
                        let g2_s = ctx.lower_bool(&g2)?;
                        let lo1_s = ctx.lower_sym(&lo1)?;
                        let hi1_s = ctx.lower_sym(&hi1)?;
                        let lo2_s = ctx.lower_sym(&lo2)?;
                        let hi2_s = ctx.lower_sym(&hi2)?;

                        let ov1 = format!("(< {} {})", lo1_s, hi2_s);
                        let ov2 = format!("(< {} {})", lo2_s, hi1_s);
                        let w_refs: Vec<&str> = race_wvars.iter().map(|s| s.as_str()).collect();

                        match ctx.check_sat(z3, &[g1_s, g2_s, ov1, ov2], &w_refs)? {
                            SatOutcome::Unsat => {}
                            SatOutcome::Unknown(r) => {
                                *inconclusive_strikes.entry(race_strike_key).or_insert(0) += 1;
                                unknowns.push(format!(
                                    "Inconclusive inter-block write race check on {}: {}",
                                    mop.buffer, r
                                ));
                            }
                            SatOutcome::Sat(witness) => {
                                seen_gm_race.insert(mop.buffer.clone());
                                findings.push(Finding {
                                    category: "memory".to_string(),
                                    rule_id: "INTER_BLOCK_PHYSICAL_WRITE_RACE".to_string(),
                                    message: format!(
                                        "Concurrent blocks overwrite overlapping physical bytes on gm:{} (including coarse DMA/tail granularity)",
                                        mop.buffer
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
            }
        }
    }

    for lop in &kernel.lifecycle_ops {
        if lop.space == "gm" && lop.kind == LifecycleKind::TmaTensorWrite {
            if let Some(t_spec) = contract.tensors.get(&lop.target) {
                if t_spec.access == "read_only" {
                    let run_tma_ro: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, kernel, &lop.active_loops)?;
                        let gs = ctx.lower_bool(&lop.guard)?;
                        let wvars = active_witness_slice(&lop.active_loops, has_nd_grid);
                        if let SatOutcome::Sat(witness) = ctx.check_sat(z3, &[gs], &wvars)? {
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
        if !findings.is_empty() {
            z3.has_refutation = true;
        }
        if let Some(t_spec) = contract.tensors.get(t_name) {
            if t_spec.must_read == Some(true) {
                let run_dead_in: Result<(), String> = (|| {
                    let mut ctx = SmtContext::new(contract)?;
                    let tot_e = parse_contract_expr(&t_spec.total_elements_expr)?;
                    let tot_s = ctx.lower_sym(&tot_e)?;
                    let (grid_pos_s, _) = build_grid_positive_smt(&mut ctx, contract)?;
                    let mut fire_disj: Vec<String> = Vec::new();
                    for mop in &kernel.mem_ops {
                        if mop.space == "gm"
                            && mop.buffer == *t_name
                            && (mop.kind == MemKind::Read || mop.kind == MemKind::AtomicRmw)
                        {
                            fire_disj.push(build_op_can_fire_smt(
                                &mut ctx,
                                kernel,
                                &mop.active_loops,
                                &mop.guard,
                            )?);
                        }
                    }
                    for lop in &kernel.lifecycle_ops {
                        if lop.space == "gm"
                            && lop.target == *t_name
                            && lop.kind == LifecycleKind::TmaTensorRead
                        {
                            fire_disj.push(build_op_can_fire_smt(
                                &mut ctx,
                                kernel,
                                &lop.active_loops,
                                &lop.guard,
                            )?);
                        }
                    }
                    let no_reads = if fire_disj.is_empty() {
                        "true".to_string()
                    } else if fire_disj.len() == 1 {
                        format!("(not {})", fire_disj[0])
                    } else {
                        format!("(not (or {}))", fire_disj.join(" "))
                    };
                    let non_empty_in = format!("(>= {} 1)", tot_s);
                    match ctx.check_sat(z3, &[non_empty_in, grid_pos_s, no_reads], &[])? {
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
                    let mut ctx = SmtContext::new(contract)?;
                    let req_bytes_e = match &t_spec.updated_slice_bytes_expr {
                        Some(ue) => parse_contract_expr(ue)?,
                        None => SymExpr::mul(
                            parse_contract_expr(&t_spec.total_elements_expr)?,
                            SymExpr::Const(t_spec.elem_bytes),
                        ),
                    };
                    let req_bytes_s = ctx.lower_sym(&req_bytes_e)?;
                    let (grid_pos_s, grid_total_s) = build_grid_positive_smt(&mut ctx, contract)?;
                    let mut fire_disj: Vec<String> = Vec::new();
                    let mut has_tma_write = false;
                    let mut per_cta_byte_terms: Vec<SymExpr> = Vec::new();
                    let mut capacity_exact = true;

                    for mop in &kernel.mem_ops {
                        if mop.space == "gm"
                            && mop.buffer == *t_name
                            && (mop.kind == MemKind::Write || mop.kind == MemKind::AtomicRmw)
                        {
                            fire_disj.push(build_op_can_fire_smt(
                                &mut ctx,
                                kernel,
                                &mop.active_loops,
                                &mop.guard,
                            )?);
                            let span_e =
                                SymExpr::sub(mop.logical_hi.clone(), mop.logical_lo.clone());
                            let mut term_e = SymExpr::mul(
                                span_e,
                                SymExpr::Const(contract.threads_per_block.max(1)),
                            );
                            for &lp_idx in &mop.active_loops {
                                if let Some(lp) = kernel.loops.get(lp_idx) {
                                    let clamped_trip = SymExpr::Ite {
                                        cond: Box::new(kverify_ir::expr::BoolExpr::Cmp {
                                            op: kverify_ir::expr::CmpOp::Gt,
                                            lhs: Box::new(lp.trip_count.clone()),
                                            rhs: Box::new(SymExpr::Const(0)),
                                        }),
                                        then_val: Box::new(lp.trip_count.clone()),
                                        else_val: Box::new(SymExpr::Const(0)),
                                    };
                                    term_e = SymExpr::mul(term_e, clamped_trip);
                                } else {
                                    capacity_exact = false;
                                }
                            }
                            let mut tvars = BTreeSet::new();
                            kverify_ir::expr::collect_sym_vars(&term_e, &mut tvars);
                            if tvars.iter().all(|v| ctx.allowed_symbols.contains(v)) {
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
                            fire_disj.push(build_op_can_fire_smt(
                                &mut ctx,
                                kernel,
                                &lop.active_loops,
                                &lop.guard,
                            )?);
                        }
                    }

                    let no_writes = if fire_disj.is_empty() {
                        "true".to_string()
                    } else if fire_disj.len() == 1 {
                        format!("(not {})", fire_disj[0])
                    } else {
                        format!("(not (or {}))", fire_disj.join(" "))
                    };
                    let req_pos = format!("(>= {} 1)", req_bytes_s);
                    match ctx.check_sat(
                        z3,
                        &[req_pos.clone(), grid_pos_s.clone(), no_writes],
                        &[],
                    )? {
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
                        if let Ok(mut ctx_cap) = SmtContext::new(contract) {
                            let req_s2 = ctx_cap.lower_sym(&req_bytes_e)?;
                            let (gpos2, gtot2) = build_grid_positive_smt(&mut ctx_cap, contract)?;
                            if let Ok(per_cta_s) = ctx_cap.lower_sym(&sum_per_cta) {
                                let grid_e = if let Some(lg) = &contract.launch_grid {
                                    let mut pe = parse_contract_expr(&lg.x.expr)?;
                                    if let Some(ref ya) = lg.y {
                                        pe = SymExpr::mul(pe, parse_contract_expr(&ya.expr)?);
                                    }
                                    if let Some(ref za) = lg.z {
                                        pe = SymExpr::mul(pe, parse_contract_expr(&za.expr)?);
                                    }
                                    pe
                                } else {
                                    parse_contract_expr(&contract.block_dim_expr)?
                                };
                                let total_cap_e = SymExpr::mul(grid_e, sum_per_cta);
                                let _ = (gtot2, per_cta_s);
                                if let Ok(total_cap_s) = ctx_cap.lower_sym(&total_cap_e) {
                                    let cap_viol = format!("(< {} {})", total_cap_s, req_s2);
                                    let rpos2 = format!("(>= {} 1)", req_s2);
                                    if let Ok(SatOutcome::Sat(witness)) =
                                        ctx_cap.check_sat(z3, &[rpos2, gpos2, cap_viol], &[])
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
                            }
                        }
                    }
                    let _ = grid_total_s;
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
