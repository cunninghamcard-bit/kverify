use std::collections::BTreeSet;

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::CriticalShape;
use kverify_ir::expr::{
    collect_bool_divisors, collect_sym_divisors, parse_contract_expr, BoolExpr, CmpOp, SymExpr,
};
use kverify_middle::model::AnalyzedKernel;

use crate::smt::{SmtContext, Z3Process};

fn try_add_shape(
    bucket: &str,
    rationale: &str,
    ctx: &SmtContext<'_>,
    preds: &[BoolExpr],
    i128_eq: Option<(&SymExpr, i128)>,
    z3: &mut Z3Process,
    seen: &mut BTreeSet<Vec<(String, i64)>>,
    out: &mut Vec<CriticalShape>,
) {
    if let Ok(Some(sol)) = ctx.minimize_dims_exprs(z3, preds, i128_eq) {
        let sig: Vec<(String, i64)> = sol.iter().map(|(k, v)| (k.clone(), *v)).collect();
        if seen.insert(sig) {
            out.push(CriticalShape {
                bucket: bucket.to_string(),
                rationale: rationale.to_string(),
                dims: sol,
            });
        }
    }
}

pub fn synthesize_critical_shapes(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> Vec<CriticalShape> {
    let mut shapes = Vec::new();
    let mut seen: BTreeSet<Vec<(String, i64)>> = BTreeSet::new();

    let mut divisors = BTreeSet::new();
    for mop in &kernel.mem_ops {
        collect_sym_divisors(&mop.logical_lo, &mut divisors);
        collect_sym_divisors(&mop.logical_hi, &mut divisors);
        collect_sym_divisors(&mop.physical_lo, &mut divisors);
        collect_sym_divisors(&mop.physical_hi, &mut divisors);
        collect_bool_divisors(&mop.guard, &mut divisors);
    }
    if arch.dma_min_granularity_bytes > 1 {
        for t in contract.tensors.values() {
            let elems_per_dma = (arch.dma_min_granularity_bytes / t.elem_bytes.max(1)).max(1);
            if elems_per_dma > 1 {
                divisors.insert(elems_per_dma);
            }
        }
    }

    let total_tiles_expr = match kernel.loops.first() {
        Some(lp) => {
            if kernel.prologue_peel_depth > 0 {
                Some(SymExpr::add(
                    lp.trip_count.clone(),
                    SymExpr::Const(kernel.prologue_peel_depth),
                ))
            } else {
                Some(lp.trip_count.clone())
            }
        }
        None => None,
    };

    if let Ok(ctx_base) = SmtContext::new(contract) {
        for d_name in &contract.dim_order {
            if let Some(d_bound) = contract.dims.get(d_name) {
                if d_bound.min_val == 0 {
                    try_add_shape(
                        &format!("zero_extent_boundary_{}", d_name),
                        &format!(
                            "Degenerate zero-extent boundary {} = 0 exercising zero-trip bypasses",
                            d_name
                        ),
                        &ctx_base,
                        &[BoolExpr::cmp(
                            CmpOp::Eq,
                            SymExpr::Var(d_name.clone()),
                            SymExpr::Const(0),
                        )],
                        None,
                        z3,
                        &mut seen,
                        &mut shapes,
                    );
                }
                if d_bound.min_val <= 1 && d_bound.max_val >= 2 && d_bound.divisible_by == 1 {
                    try_add_shape(
                        &format!("unit_boundary_{}", d_name),
                        &format!(
                            "Unit-extent singular boundary {} = 1 exercising single-split/single-row paths",
                            d_name
                        ),
                        &ctx_base,
                        &[BoolExpr::cmp(
                            CmpOp::Eq,
                            SymExpr::Var(d_name.clone()),
                            SymExpr::Const(1),
                        )],
                        None,
                        z3,
                        &mut seen,
                        &mut shapes,
                    );
                }
            }
        }
        let preds = match &total_tiles_expr {
            Some(te) => {
                let target = if kernel.prologue_peel_depth == 0 {
                    1
                } else {
                    (kernel.prologue_peel_depth + 1).max(1)
                };
                vec![BoolExpr::cmp(CmpOp::Eq, te.clone(), SymExpr::Const(target))]
            }
            None => Vec::new(),
        };
        try_add_shape(
            "prologue_single_tile",
            "Minimal legal shape exercising single-step prologue/epilogue without loop wrap",
            &ctx_base,
            &preds,
            None,
            z3,
            &mut seen,
            &mut shapes,
        );

        if let Some(lp0) = kernel.loops.first() {
            let stage_s = lp0.stage_modulus;
            let trip_e = match &total_tiles_expr {
                Some(te) => te.clone(),
                None => lp0.trip_count.clone(),
            };
            if stage_s >= 3 {
                try_add_shape(
                    "partial_pipeline_fill",
                    &format!(
                        "Loop trip count strictly between 1 and pipeline depth S={}",
                        stage_s
                    ),
                    &ctx_base,
                    &[
                        BoolExpr::cmp(CmpOp::Gt, trip_e.clone(), SymExpr::Const(1)),
                        BoolExpr::cmp(CmpOp::Lt, trip_e.clone(), SymExpr::Const(stage_s)),
                    ],
                    None,
                    z3,
                    &mut seen,
                    &mut shapes,
                );
            }
            if stage_s >= 2 {
                try_add_shape(
                    "first_pipeline_wrap",
                    &format!(
                        "First on-chip ring buffer slot reuse at trip count S+1={}",
                        stage_s + 1
                    ),
                    &ctx_base,
                    &[BoolExpr::cmp(
                        CmpOp::Eq,
                        trip_e.clone(),
                        SymExpr::Const(stage_s + 1),
                    )],
                    None,
                    z3,
                    &mut seen,
                    &mut shapes,
                );
                try_add_shape(
                    "second_parity_wrap",
                    &format!(
                        "Full parity cycle flip and second buffer wrap at 2S+1={}",
                        2 * stage_s + 1
                    ),
                    &ctx_base,
                    &[BoolExpr::cmp(
                        CmpOp::Eq,
                        trip_e,
                        SymExpr::Const(2 * stage_s + 1),
                    )],
                    None,
                    z3,
                    &mut seen,
                    &mut shapes,
                );
            }
        }

        if kernel.loops.len() >= 2 {
            try_add_shape(
                "nested_causal_multi_step",
                "Multi-step outer and inner nested loop interaction",
                &ctx_base,
                &[BoolExpr::cmp(
                    CmpOp::Ge,
                    kernel.loops[0].trip_count.clone(),
                    SymExpr::Const(3),
                )],
                None,
                z3,
                &mut seen,
                &mut shapes,
            );
        }

        if !divisors.is_empty() {
            let mut rem_preds = Vec::new();
            for d_name in &contract.dim_order {
                if let Some(d_bound) = contract.dims.get(d_name) {
                    for &div in &divisors {
                        if div > 1 && d_bound.divisible_by % div != 0 && d_bound.max_val > div {
                            rem_preds.push(BoolExpr::cmp(
                                CmpOp::Ne,
                                SymExpr::Mod(Box::new(SymExpr::Var(d_name.clone())), div),
                                SymExpr::Const(0),
                            ));
                            rem_preds.push(BoolExpr::cmp(
                                CmpOp::Gt,
                                SymExpr::Var(d_name.clone()),
                                SymExpr::Const(div),
                            ));
                            break;
                        }
                    }
                }
            }
            if !rem_preds.is_empty() {
                let divs_vec: Vec<i64> = divisors.iter().copied().collect();
                try_add_shape(
                    "unaligned_tail_remainder",
                    &format!(
                        "Non-zero Euclidean remainders modulo tile/DMA divisors {:?}",
                        divs_vec
                    ),
                    &ctx_base,
                    &rem_preds,
                    None,
                    z3,
                    &mut seen,
                    &mut shapes,
                );
            }
        }

        if let Ok(bdim_e) = parse_contract_expr(&contract.block_dim_expr) {
            try_add_shape(
                "multi_wave_residency",
                &format!(
                    "Launched blocks exceed single-wave physical_cores ({})",
                    arch.physical_cores
                ),
                &ctx_base,
                &[BoolExpr::cmp(
                    CmpOp::Gt,
                    bdim_e,
                    SymExpr::Const(arch.physical_cores),
                )],
                None,
                z3,
                &mut seen,
                &mut shapes,
            );
        }

        if arch.max_repeat_times > 0 {
            for d_name in &contract.dim_order {
                if let Some(d_bound) = contract.dims.get(d_name) {
                    let cliff = (arch.max_repeat_times + 1) * (arch.vector_repeat_bytes / 2);
                    if d_bound.max_val >= cliff {
                        try_add_shape(
                            "vector_repeat_uint8_cliff",
                            &format!(
                                "Dimension exceeds single-call uint8 repeatTimes ceiling ({})",
                                arch.max_repeat_times
                            ),
                            &ctx_base,
                            &[BoolExpr::cmp(
                                CmpOp::Ge,
                                SymExpr::Var(d_name.clone()),
                                SymExpr::Const(cliff),
                            )],
                            None,
                            z3,
                            &mut seen,
                            &mut shapes,
                        );
                        break;
                    }
                }
            }
        }

        for t_name in &contract.tensor_order {
            if let Some(t_spec) = contract.tensors.get(t_name) {
                if let Ok(tot_e) = parse_contract_expr(&t_spec.total_elements_expr) {
                    let bytes_e = SymExpr::mul(tot_e, SymExpr::Const(t_spec.elem_bytes));
                    try_add_shape(
                        &format!("int32_byte_cliff_{}", t_spec.name),
                        &format!(
                            "Tensor '{}' byte span crosses 2 GiB signed 32-bit index ceiling",
                            t_spec.name
                        ),
                        &ctx_base,
                        &[BoolExpr::cmp(
                            CmpOp::Gt,
                            bytes_e,
                            SymExpr::Const(i64::from(i32::MAX)),
                        )],
                        None,
                        z3,
                        &mut seen,
                        &mut shapes,
                    );
                    break;
                }
            }
        }

        if let Some(lg) = &contract.launch_grid {
            let launch_axes = [
                ("x", Some(&lg.x)),
                ("y", lg.y.as_ref()),
                ("z", lg.z.as_ref()),
            ];
            for (axis_name, axis_opt) in launch_axes {
                if let Some(axis_spec) = axis_opt {
                    if let Some(abi_ty) = axis_spec.abi_type {
                        if let Ok(ax_e) = parse_contract_expr(&axis_spec.expr) {
                            let max_v = abi_ty.max_i128();
                            try_add_shape(
                                &format!("launch_abi_saturation_{}", axis_name),
                                &format!(
                                    "Launch grid axis {} reaches {}-bit descriptor ceiling ({})",
                                    axis_name, abi_ty.bits, max_v
                                ),
                                &ctx_base,
                                &[],
                                Some((&ax_e, max_v)),
                                z3,
                                &mut seen,
                                &mut shapes,
                            );
                        }
                    }
                }
            }
        }
    }

    shapes
}
