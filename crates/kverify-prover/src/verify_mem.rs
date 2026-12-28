use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiIntType, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::MemKind;
use kverify_ir::expr::{parse_contract_expr, subst_bool, subst_sym, BoolExpr, SymExpr};
use kverify_middle::model::AnalyzedKernel;

use crate::smt::{smt_i128, smt_int, SatOutcome, SmtContext, Z3Process};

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
        let launch_axes = [
            ("x", Some(&lg.x)),
            ("y", lg.y.as_ref()),
            ("z", lg.z.as_ref()),
        ];
        for (axis_name, axis_opt) in launch_axes {
            if let Some(axis_spec) = axis_opt {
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
                            "(or (< {} {}) (> {} {}))",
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

    for cob in &kernel.cast_obligations {
        let run_res: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &cob.active_loops)?;
            let val_s = ctx.lower_sym(&cob.expr)?;
            let guard_s = ctx.lower_bool(&cob.guard)?;
            let wvars = active_witness_slice(&cob.active_loops, has_nd_grid);
            if cob.bits == 0 {
                let viol = format!("(= {} 0)", val_s);
                match ctx.check_sat(z3, &[guard_s, viol], &wvars)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!("Inconclusive divisor obligation at {}: {}", cob.site, r));
                    }
                    SatOutcome::Sat(witness) => {
                        findings.push(Finding {
                            category: "memory".to_string(),
                            rule_id: "INTEGER_DIVIDE_BY_ZERO".to_string(),
                            message: format!("Integer division/remainder at {} admits zero divisor", cob.site),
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
            let viol = format!(
                "(or (< {} {}) (> {} {}))",
                val_s,
                smt_i128(min_v),
                val_s,
                smt_i128(max_v)
            );
            match ctx.check_sat(z3, &[guard_s, viol], &wvars)? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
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

    let mut seen_sram_viol: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();
    let mut seen_gm_oob: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut seen_gm_race: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    for mop in &kernel.mem_ops {
        if let Some(pool) = arch.sram_pools.get(&mop.space) {
            if seen_sram_viol.contains(&(mop.space.clone(), mop.buffer.clone())) {
                continue;
            }
            let run_sram: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                let lo_s = ctx.lower_sym(&mop.physical_lo)?;
                let hi_s = ctx.lower_sym(&mop.physical_hi)?;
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

                let run_gm: Result<(), String> = (|| {
                    if seen_gm_oob.contains(&mop.buffer) {
                        return Ok(());
                    }
                    let mut ctx = SmtContext::new(contract)?;
                    ctx.bind_exec_domain(arch, kernel, &mop.active_loops)?;
                    let alloc_e = SymExpr::mul(
                        parse_contract_expr(&t_spec.total_elements_expr)?,
                        SymExpr::Const(t_spec.elem_bytes),
                    );
                    let alloc_s = ctx.lower_sym(&alloc_e)?;
                    let gs = ctx.lower_bool(&mop.guard)?;
                    let plo_s = ctx.lower_sym(&mop.physical_lo)?;
                    let phi_s = ctx.lower_sym(&mop.physical_hi)?;
                    let viol = format!("(or (< {} 0) (> {} {}))", plo_s, phi_s, alloc_s);
                    let wvars = active_witness_slice(&mop.active_loops, has_nd_grid);
                    match ctx.check_sat(z3, &[gs, viol], &wvars)? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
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

                let is_idempotent_const_init = matches!(
                    &mop.value_expr,
                    Some(kverify_ir::expr::ValueExpr::Const(_))
                ) && mop.physical_lo == mop.logical_lo
                    && mop.physical_hi == mop.logical_hi;
                if mop.kind == MemKind::Write
                    && !is_idempotent_const_init
                    && !seen_gm_race.contains(&mop.buffer)
                {
                    let run_race: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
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
                        let mut lo1 = subst_block_instance_sym(&mop.physical_lo, 1, has_nd_grid);
                        let mut hi1 = subst_block_instance_sym(&mop.physical_hi, 1, has_nd_grid);
                        let mut lo2 = subst_block_instance_sym(&mop.physical_lo, 2, has_nd_grid);
                        let mut hi2 = subst_block_instance_sym(&mop.physical_hi, 2, has_nd_grid);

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

    (findings, unknowns)
}
