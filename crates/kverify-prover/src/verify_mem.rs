use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiIntType, KernelContract, RacePolicy};
use kverify_core::report::{Finding, IrOpLocation};
use kverify_ir::cfg::{CoreRole, LifecycleKind, MemKind};
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, collect_sym_vars, parse_contract_expr,
    split_affine_base_and_const, subst_bool, subst_sym, BoolExpr, CmpOp, SymExpr, ValueExpr,
};
use kverify_middle::model::{AnalyzedKernel, LoweredCastObligation, LoweredMemOp};

use crate::smt::{BatchObligation, BatchOutcome, RangeOutcome, SatOutcome, SmtContext, Z3Process};

fn mem_op_loc(kernel: &AnalyzedKernel, op_id: usize, role: &str) -> Vec<IrOpLocation> {
    match kernel.locations.op_sites.get(&op_id) {
        Some(sr) => vec![sr.into_location(role)],
        None => Vec::new(),
    }
}

fn mem_cast_loc(kernel: &AnalyzedKernel, site: &str) -> Vec<IrOpLocation> {
    match kernel.locations.cast_sites.get(site) {
        Some(sr) => vec![sr.into_location("primary")],
        None => Vec::new(),
    }
}

fn mem_pair_locs(kernel: &AnalyzedKernel, op_a: usize, op_b: usize) -> Vec<IrOpLocation> {
    if op_a == op_b {
        return mem_op_loc(kernel, op_a, "primary");
    }
    let mut out = Vec::new();
    if let Some(sa) = kernel.locations.op_sites.get(&op_a) {
        out.push(sa.into_location("conflicting"));
    }
    if let Some(sb) = kernel.locations.op_sites.get(&op_b) {
        out.push(sb.into_location("conflicting"));
    }
    out
}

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
            Option<String>,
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
        let const_val_key = match &mop.value_expr {
            Some(c @ (ValueExpr::F32(_) | ValueExpr::Bits { .. }))
                if mop.physical_lo == mop.logical_lo && mop.physical_hi == mop.logical_hi =>
            {
                Some(format!("{c:?}"))
            }
            _ => None,
        };
        let (base_lo, c_off) = split_affine_base_and_const(&mop.physical_lo);
        let key = (
            mop.unit.clone(),
            mop.space.clone(),
            mop.buffer.clone(),
            atomic_tag(mop)
                .map_or(mop.kind.as_str(), |tag| tag)
                .to_string(),
            mop.active_loops.clone(),
            mop.guard.clone(),
            mop.alignment_req,
            const_val_key,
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

fn instantiate_skolem_access(
    contract: &KernelContract,
    arch: &HardwareSpec,
    kernel: &AnalyzedKernel,
    loops: &[usize],
    predicate: &BoolExpr,
    coords: &BTreeMap<String, SymExpr>,
) -> Result<BoolExpr, String> {
    let has_nd_grid = contract.has_nd_grid();
    let bdim_e = if has_nd_grid {
        SymExpr::Const(1)
    } else {
        parse_contract_expr(&contract.block_dim_expr)?
    };
    let sub_cap = arch.sub_cores_per_core.max(1);
    let mut valid = BoolExpr::Lit(true);
    let mut enabled = predicate.clone();

    let mut bind_axis = |name: &str, hi_opt: Option<SymExpr>| {
        let val_e = coords
            .get(name)
            .cloned()
            .map_or_else(|| SymExpr::Const(0), |e| e);
        valid = BoolExpr::and(
            valid.clone(),
            BoolExpr::cmp(CmpOp::Ge, val_e.clone(), SymExpr::Const(0)),
        );
        if let Some(hi_e) = hi_opt {
            valid = BoolExpr::and(
                valid.clone(),
                BoolExpr::cmp(CmpOp::Ge, hi_e.clone(), SymExpr::Const(1)),
            );
            valid = BoolExpr::and(valid.clone(), BoolExpr::cmp(CmpOp::Lt, val_e.clone(), hi_e));
        }
        enabled = subst_bool(&enabled, name, &val_e);
    };

    bind_axis("tid", Some(SymExpr::Const(contract.threads_per_block)));
    bind_axis("block_idx", Some(bdim_e));
    bind_axis("sub_block_idx", Some(SymExpr::Const(sub_cap)));
    if has_nd_grid {
        for (cvar, gopt) in [
            ("ctaid_x", Some(contract.grid_x_expr())),
            ("ctaid_y", contract.grid_y_expr()),
            ("ctaid_z", contract.grid_z_expr()),
        ] {
            let ge = match gopt {
                Some(gs) => parse_contract_expr(gs)?,
                None => SymExpr::Const(1),
            };
            bind_axis(cvar, Some(ge));
        }
    } else {
        for cvar in ["ctaid_x", "ctaid_y", "ctaid_z"] {
            bind_axis(cvar, None);
        }
    }
    bind_axis("__dma_row", None);
    for &id in loops {
        let lp = &kernel.loops[id];
        bind_axis(&lp.iv_name, Some(lp.trip_count.clone()));
    }
    Ok(BoolExpr::and(valid, enabled))
}

fn check_missing_access(
    ctx: &SmtContext<'_>,
    kernel: &AnalyzedKernel,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
    required: &BoolExpr,
    accesses: &[(&[usize], &BoolExpr)],
) -> Result<SatOutcome, String> {
    let has_nd_grid = ctx.contract.has_nd_grid();
    let bdim_e = if has_nd_grid {
        SymExpr::Const(1)
    } else {
        parse_contract_expr(&ctx.contract.block_dim_expr)?
    };
    let max_tid = (ctx.contract.threads_per_block - 1).max(0);
    let max_sb = (arch.sub_cores_per_core.max(1) - 1).max(0);

    let mut covered = BoolExpr::Lit(false);
    let zero_coords: BTreeMap<String, SymExpr> = BTreeMap::new();
    for &(loops, predicate) in accesses {
        let zero_inst =
            instantiate_skolem_access(ctx.contract, arch, kernel, loops, predicate, &zero_coords)?;
        covered = BoolExpr::or(covered, zero_inst);

        let mut hi_coords: BTreeMap<String, SymExpr> = BTreeMap::new();
        hi_coords.insert("tid".to_string(), SymExpr::Const(max_tid));
        hi_coords.insert(
            "block_idx".to_string(),
            SymExpr::sub(bdim_e.clone(), SymExpr::Const(1)),
        );
        hi_coords.insert("sub_block_idx".to_string(), SymExpr::Const(max_sb));
        if has_nd_grid {
            for (cvar, gopt) in [
                ("ctaid_x", Some(ctx.contract.grid_x_expr())),
                ("ctaid_y", ctx.contract.grid_y_expr()),
                ("ctaid_z", ctx.contract.grid_z_expr()),
            ] {
                let ge = match gopt {
                    Some(gs) => parse_contract_expr(gs)?,
                    None => SymExpr::Const(1),
                };
                hi_coords.insert(cvar.to_string(), SymExpr::sub(ge, SymExpr::Const(1)));
            }
        }
        for &id in loops {
            let lp = &kernel.loops[id];
            hi_coords.insert(
                lp.iv_name.clone(),
                SymExpr::sub(lp.trip_count.clone(), SymExpr::Const(1)),
            );
        }
        let hi_inst =
            instantiate_skolem_access(ctx.contract, arch, kernel, loops, predicate, &hi_coords)?;
        covered = BoolExpr::or(covered, hi_inst);
    }

    let mut seen_witnesses: BTreeSet<Vec<(String, i64)>> = BTreeSet::new();
    for _round in 0..8 {
        let shape = match z3
            .probe(|z| ctx.check_single(z, required, &BoolExpr::not(covered.clone()), &[]))?
        {
            SatOutcome::Sat(w) => w,
            result => return Ok(result),
        };
        let mut refined = false;
        for &(loops, predicate) in accesses {
            let mut domain = SmtContext::new(ctx.contract)?;
            domain.bind_exec_domain(arch, kernel, loops)?;
            let mut pred_vars = BTreeSet::new();
            kverify_ir::expr::collect_bool_vars(predicate, &mut pred_vars);
            if pred_vars.contains("__dma_row") {
                domain.declare_var("__dma_row");
                domain.add_constraint(BoolExpr::cmp(
                    CmpOp::Ge,
                    SymExpr::Var("__dma_row".to_string()),
                    SymExpr::Const(0),
                ));
            }
            for name in &ctx.contract.dim_order {
                domain.add_constraint(BoolExpr::cmp(
                    CmpOp::Eq,
                    SymExpr::Var(name.clone()),
                    SymExpr::Const(*shape.get(name).ok_or("Missing shape coordinate")?),
                ));
            }
            let mut wvars = vec![
                "tid",
                "block_idx",
                "sub_block_idx",
                "ctaid_x",
                "ctaid_y",
                "ctaid_z",
                "__dma_row",
            ];
            for &id in loops {
                wvars.push(kernel.loops[id].iv_name.as_str());
            }
            match z3.probe(|z| domain.check_single(z, required, predicate, &wvars))? {
                SatOutcome::Unsat => (),
                SatOutcome::Sat(coord_w) => {
                    let mut c_map: BTreeMap<String, SymExpr> = BTreeMap::new();
                    let mut sig: Vec<(String, i64)> = Vec::new();
                    for &vn in &wvars {
                        if let Some(&cv) = coord_w.get(vn) {
                            c_map.insert(vn.to_string(), SymExpr::Const(cv));
                            sig.push((vn.to_string(), cv));
                        }
                    }
                    if !seen_witnesses.insert(sig) {
                        return Ok(SatOutcome::Unknown(
                            "No finite piecewise execution coordinate schedule proved for all shapes"
                                .into(),
                        ));
                    }
                    let inst = instantiate_skolem_access(
                        ctx.contract,
                        arch,
                        kernel,
                        loops,
                        predicate,
                        &c_map,
                    )?;
                    covered = BoolExpr::or(covered, inst);
                    refined = true;
                    break;
                }
                result => return Ok(result),
            }
        }
        if !refined {
            for &(loops, predicate) in accesses {
                let mut domain = SmtContext::new(ctx.contract)?;
                domain.bind_exec_domain(arch, kernel, loops)?;
                let mut pred_vars = BTreeSet::new();
                kverify_ir::expr::collect_bool_vars(predicate, &mut pred_vars);
                if pred_vars.contains("__dma_row") {
                    domain.declare_var("__dma_row");
                    domain.add_constraint(BoolExpr::cmp(
                        CmpOp::Ge,
                        SymExpr::Var("__dma_row".to_string()),
                        SymExpr::Const(0),
                    ));
                }
                for name in &ctx.contract.dim_order {
                    domain.add_constraint(BoolExpr::cmp(
                        CmpOp::Eq,
                        SymExpr::Var(name.clone()),
                        SymExpr::Const(*shape.get(name).ok_or("Missing shape coordinate")?),
                    ));
                }
                let _ = domain.check_single(z3, required, predicate, &[])?;
            }
            return ctx.check_single(z3, required, &BoolExpr::not(covered), &[]);
        }
    }
    Ok(SatOutcome::Unknown(
        "No finite piecewise execution coordinate schedule proved for all shapes".into(),
    ))
}

fn atomic_tag(mop: &LoweredMemOp) -> Option<&str> {
    if mop.kind != MemKind::AtomicRmw {
        return None;
    }
    match &mop.value_expr {
        Some(ValueExpr::Unary { op, .. } | ValueExpr::Binary { op, .. })
            if op.starts_with("atomic_") =>
        {
            Some(op)
        }
        _ => None,
    }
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
    let tid_var = SymExpr::Var(format!("__kv_tid{}", inst_idx));
    let sb_var = SymExpr::Var(format!("__kv_sb{}", inst_idx));
    let dma_var = SymExpr::Var(format!("__dma_row_{}", inst_idx));
    let base = subst_sym(
        &subst_sym(&subst_sym(expr, "tid", &tid_var), "sub_block_idx", &sb_var),
        "__dma_row",
        &dma_var,
    );
    let out = if has_nd_grid {
        let cx = SymExpr::Var(format!("__kv_ctaid_x_{}", inst_idx));
        let cy = SymExpr::Var(format!("__kv_ctaid_y_{}", inst_idx));
        let cz = SymExpr::Var(format!("__kv_ctaid_z_{}", inst_idx));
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
        subst_sym(
            &base,
            "block_idx",
            &SymExpr::Var(format!("__kv_b{}", inst_idx)),
        )
    };
    crate::smt::suffix_opaque_vars_sym(&out, &format!("@blk_{inst_idx}"))
}

fn subst_block_instance_bool(bexpr: &BoolExpr, inst_idx: usize, has_nd_grid: bool) -> BoolExpr {
    let tid_var = SymExpr::Var(format!("__kv_tid{}", inst_idx));
    let sb_var = SymExpr::Var(format!("__kv_sb{}", inst_idx));
    let dma_var = SymExpr::Var(format!("__dma_row_{}", inst_idx));
    let base = subst_bool(
        &subst_bool(
            &subst_bool(bexpr, "tid", &tid_var),
            "sub_block_idx",
            &sb_var,
        ),
        "__dma_row",
        &dma_var,
    );
    let out = if has_nd_grid {
        let cx = SymExpr::Var(format!("__kv_ctaid_x_{}", inst_idx));
        let cy = SymExpr::Var(format!("__kv_ctaid_y_{}", inst_idx));
        let cz = SymExpr::Var(format!("__kv_ctaid_z_{}", inst_idx));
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
        subst_bool(
            &base,
            "block_idx",
            &SymExpr::Var(format!("__kv_b{}", inst_idx)),
        )
    };
    crate::smt::suffix_opaque_vars_bool(&out, &format!("@blk_{inst_idx}"))
}

fn active_witness_vec(
    kernel: &AnalyzedKernel,
    active_loops: &[usize],
    has_nd_grid: bool,
) -> Vec<String> {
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
    v.extend(
        active_loops
            .iter()
            .map(|&i| kernel.loops[i].iv_name.clone()),
    );
    v
}

pub fn build_causal_prefix_guard(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    ctx: &SmtContext<'_>,
    seq_order: usize,
    active_loops: &[usize],
) -> BoolExpr {
    let mut prefix = BoolExpr::Lit(true);
    for cob in &kernel.cast_obligations {
        if cob.bits == 0
            && cob.seq_order < seq_order
            && cob.active_loops == active_loops
            && ctx.can_compile_sym(&cob.expr)
            && ctx.can_compile_bool(&cob.guard)
        {
            let ok = BoolExpr::or(
                BoolExpr::not(cob.guard.clone()),
                BoolExpr::cmp(CmpOp::Ne, cob.expr.clone(), SymExpr::Const(0)),
            );
            prefix = BoolExpr::and(prefix, ok);
        }
    }
    for mop in &kernel.mem_ops {
        if mop.space == "gm"
            && mop.seq_order < seq_order
            && mop.active_loops == active_loops
            && !bool_mentions_dma_row(&mop.guard)
            && ctx.can_compile_sym(&mop.physical_lo)
            && ctx.can_compile_sym(&mop.physical_hi)
            && ctx.can_compile_bool(&mop.guard)
        {
            if let Some(ts) = contract.tensors.get(&mop.buffer) {
                if let Ok(te) = parse_contract_expr(&ts.total_elements_expr) {
                    let alloc_e = SymExpr::mul(te, SymExpr::Const(ts.elem_bytes));
                    let in_b = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Ge, mop.physical_lo.clone(), SymExpr::Const(0)),
                        BoolExpr::cmp(CmpOp::Le, mop.physical_hi.clone(), alloc_e),
                    );
                    prefix =
                        BoolExpr::and(prefix, BoolExpr::or(BoolExpr::not(mop.guard.clone()), in_b));
                }
            }
        }
    }
    if let Some(&lp0_idx) = active_loops.first() {
        if let Some(lp0) = kernel.loops.get(lp0_idx) {
            let iv_v = SymExpr::Var(lp0.iv_name.clone());
            let step_gt0 = BoolExpr::cmp(CmpOp::Gt, iv_v.clone(), SymExpr::Const(0));
            let prev_iv = SymExpr::sub(iv_v, SymExpr::Const(1));
            for mop in &kernel.mem_ops {
                if mop.space == "gm"
                    && mop.active_loops == active_loops
                    && !bool_mentions_dma_row(&mop.guard)
                    && ctx.can_compile_sym(&mop.physical_lo)
                    && ctx.can_compile_sym(&mop.physical_hi)
                    && mop.guard.first_unknown().is_none()
                {
                    if let Some(ts) = contract.tensors.get(&mop.buffer) {
                        if let Ok(te) = parse_contract_expr(&ts.total_elements_expr) {
                            let alloc_e = SymExpr::mul(te, SymExpr::Const(ts.elem_bytes));
                            for sub_e in [SymExpr::Const(0), prev_iv.clone()] {
                                let g0 = subst_bool(&mop.guard, &lp0.iv_name, &sub_e);
                                let lo0 = subst_sym(&mop.physical_lo, &lp0.iv_name, &sub_e);
                                let hi0 = subst_sym(&mop.physical_hi, &lp0.iv_name, &sub_e);
                                let ok0 = BoolExpr::or(
                                    BoolExpr::not(g0),
                                    BoolExpr::and(
                                        BoolExpr::cmp(CmpOp::Ge, lo0, SymExpr::Const(0)),
                                        BoolExpr::cmp(CmpOp::Le, hi0, alloc_e.clone()),
                                    ),
                                );
                                prefix = BoolExpr::and(
                                    prefix,
                                    BoolExpr::or(BoolExpr::not(step_gt0.clone()), ok0),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    prefix
}

fn bool_mentions_dma_row(bexpr: &BoolExpr) -> bool {
    let mut vars = BTreeSet::new();
    collect_bool_vars(bexpr, &mut vars);
    vars.iter().any(|v| v.starts_with("__dma_row"))
}

pub fn verify_memory_safety(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    f2i_nonzero_bounds: &BTreeMap<String, (i128, i128)>,
    z3: &mut Z3Process,
    division_witness: Option<&BTreeMap<String, i64>>,
) -> (Vec<Finding>, Vec<String>) {
    verify_memory_safety_paired(
        kernel,
        None,
        contract,
        arch,
        f2i_nonzero_bounds,
        z3,
        division_witness,
    )
}

pub fn verify_memory_safety_paired(
    kernel: &AnalyzedKernel,
    peer_kernel_for_io: Option<&AnalyzedKernel>,
    contract: &KernelContract,
    arch: &HardwareSpec,
    f2i_nonzero_bounds: &BTreeMap<String, (i128, i128)>,
    z3: &mut Z3Process,
    division_witness: Option<&BTreeMap<String, i64>>,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings: Vec<Finding> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();
    let has_nd_grid = contract.has_nd_grid();

    let default_witness: BTreeMap<String, i64> = match SmtContext::new(contract) {
        Ok(c) => c.default_dim_point(),
        Err(e) => {
            unknowns.push(e);
            return (findings, unknowns);
        }
    };

    verify_tma_descriptors_and_transfers(
        kernel,
        contract,
        arch,
        has_nd_grid,
        &default_witness,
        &mut findings,
        &mut unknowns,
        z3,
    );

    if let Some((rx, ry, rz)) = kernel.launch_reqs.req_ntid {
        match rx.checked_mul(ry).and_then(|p| p.checked_mul(rz)) {
            None => {
                let mut w = default_witness.clone();
                w.insert("threads_per_block".to_string(), contract.threads_per_block);
                findings.push(
                    Finding::violation(
                        "abi",
                        "LAUNCH_ABI_INVALID_THREADS",
                        format!(
                            "Kernel .reqntid ({}, {}, {}) product overflows 64-bit integer",
                            rx, ry, rz
                        ),
                        w,
                    )
                    .with_contract_fields(vec!["threads_per_block".to_string()]),
                );
            }
            Some(req_prod) if contract.threads_per_block != req_prod => {
                let mut w = default_witness.clone();
                w.insert("threads_per_block".to_string(), contract.threads_per_block);
                w.insert("reqntid_product".to_string(), req_prod);
                findings.push(
                    Finding::violation(
                        "abi",
                        "LAUNCH_ABI_INVALID_THREADS",
                        format!(
                            "Contract threads_per_block ({}) violates kernel .reqntid product ({})",
                            contract.threads_per_block, req_prod
                        ),
                        w,
                    )
                    .with_contract_fields(vec!["threads_per_block".to_string()]),
                );
            }
            Some(_) => {
                if let Some(lg) = &contract.launch_grid {
                    for (axis_lbl, decl_opt, req_v) in [
                        ("ntid_x", lg.ntid_x, rx),
                        ("ntid_y", lg.ntid_y, ry),
                        ("ntid_z", lg.ntid_z, rz),
                    ] {
                        if let Some(dv) = decl_opt {
                            if dv != req_v {
                                let mut w = default_witness.clone();
                                w.insert(axis_lbl.to_string(), dv);
                                findings.push(
                                    Finding::violation(
                                        "abi",
                                        "LAUNCH_ABI_INVALID_THREADS",
                                        format!(
                                            "Contract launch_grid {} ({}) violates kernel .reqntid ({}, {}, {})",
                                            axis_lbl, dv, rx, ry, rz
                                        ),
                                        w,
                                    )
                                    .with_contract_fields(vec![format!("launch_grid.{axis_lbl}")]),
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some((mx, my, mz)) = kernel.launch_reqs.max_ntid {
        match mx.checked_mul(my).and_then(|p| p.checked_mul(mz)) {
            None => {
                unknowns.push(format!(
                    "Kernel .maxntid ({}, {}, {}) product overflows 64-bit integer",
                    mx, my, mz
                ));
            }
            Some(max_prod) if contract.threads_per_block > max_prod => {
                let mut w = default_witness.clone();
                w.insert("threads_per_block".to_string(), contract.threads_per_block);
                w.insert("maxntid_product".to_string(), max_prod);
                findings.push(
                    Finding::violation(
                        "abi",
                        "LAUNCH_ABI_INVALID_THREADS",
                        format!(
                            "Contract threads_per_block ({}) exceeds kernel .maxntid ceiling ({})",
                            contract.threads_per_block, max_prod
                        ),
                        w,
                    )
                    .with_contract_fields(vec!["threads_per_block".to_string()]),
                );
            }
            Some(_) => {
                if let Some(lg) = &contract.launch_grid {
                    for (axis_lbl, decl_opt, lim_v) in [
                        ("ntid_x", lg.ntid_x, mx),
                        ("ntid_y", lg.ntid_y, my),
                        ("ntid_z", lg.ntid_z, mz),
                    ] {
                        if let Some(dv) = decl_opt {
                            if dv > lim_v {
                                let mut w = default_witness.clone();
                                w.insert(axis_lbl.to_string(), dv);
                                findings.push(
                                    Finding::violation(
                                        "abi",
                                        "LAUNCH_ABI_INVALID_THREADS",
                                        format!(
                                            "Contract launch_grid {} ({}) exceeds kernel .maxntid ({}, {}, {})",
                                            axis_lbl, dv, mx, my, mz
                                        ),
                                        w,
                                    )
                                    .with_contract_fields(vec![format!("launch_grid.{axis_lbl}")]),
                                );
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(ref dyn_smem_str) = contract.dynamic_shared_mem_bytes_expr {
        let run_dsmem: Result<(), String> = (|| {
            let Some(smem_pool) = arch
                .sram_pools
                .get("smem")
                .or_else(|| arch.sram_pools.get("shared"))
            else {
                unknowns.push(
                    "Target architecture defines no shared SRAM pool for dynamic_shared_mem_bytes_expr"
                        .to_string(),
                );
                return Ok(());
            };
            let max_smem = smem_pool.user_allocatable_bytes;
            let ctx = SmtContext::new(contract)?;
            let dyn_e = parse_contract_expr(dyn_smem_str)?;
            let total_e = SymExpr::add(
                SymExpr::Const(kernel.launch_reqs.static_smem_bytes),
                dyn_e.clone(),
            );
            let viol = BoolExpr::or(
                BoolExpr::cmp(CmpOp::Lt, dyn_e, SymExpr::Const(0)),
                BoolExpr::cmp(CmpOp::Gt, total_e.clone(), SymExpr::Const(max_smem)),
            );
            let ob = BatchObligation {
                guard: BoolExpr::Lit(true),
                violation: viol,
                witness_vars: Vec::new(),
                probe_exprs: vec![("__dsmem_total_probe".to_string(), total_e)],
                meta: (),
            };
            match ctx.check_batch(z3, vec![ob])? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => unknowns.push(r),
                BatchOutcome::Hit {
                    mut witness,
                    probes,
                    ..
                } => {
                    let probed = probes
                        .get("__dsmem_total_probe")
                        .copied()
                        .ok_or("Missing memory model probe")?;
                    witness.insert("shared_mem_bytes".to_string(), probed);
                    findings.push(
                        Finding::violation(
                            "memory",
                            "SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION",
                            format!(
                                "Static ({}) + dynamic ('{}') shared memory violates [0, {}]",
                                kernel.launch_reqs.static_smem_bytes, dyn_smem_str, max_smem
                            ),
                            witness,
                        )
                        .with_contract_fields(vec!["dynamic_shared_mem_bytes_expr".to_string()]),
                    );
                }
            }
            Ok(())
        })();
        if let Err(e) = run_dsmem {
            unknowns.push(e);
        }
    }

    if let Some(lg) = &contract.launch_grid {
        if let Some(cc) = lg.cluster_ctas {
            if cc > arch.max_cluster_ctas {
                let mut witness = BTreeMap::new();
                witness.insert("cluster_ctas".to_string(), cc);
                findings.push(
                    Finding::violation(
                        "abi",
                        "LAUNCH_ABI_OVERFLOW",
                        format!(
                            "Cluster CTA count {} exceeds silicon max_cluster_ctas ({})",
                            cc, arch.max_cluster_ctas
                        ),
                        witness,
                    )
                    .with_contract_fields(vec!["launch_grid.cluster_ctas".to_string()]),
                );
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
                            let probed = probes
                                .get("__launch_zero_probe")
                                .copied()
                                .ok_or("Missing memory model probe")?;
                            witness.insert(format!("launch_grid_{}", axis_name), probed);
                            findings.push(
                                Finding::violation(
                                    "abi",
                                    "LAUNCH_ABI_ZERO_DIMENSION",
                                    format!(
                                        "Launch grid axis {} ('{}') admits non-positive CTA count {} <= 0",
                                        axis_name, axis_spec.expr, probed
                                    ),
                                    witness,
                                )
                                .with_contract_fields(vec![format!("launch_grid.{axis_name}")]),
                            );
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
                                findings.push(
                                    Finding::violation(
                                        "abi",
                                        "LAUNCH_ABI_OVERFLOW",
                                        format!(
                                            "Launch grid axis {} ('{}') violates {} {}-bit launch descriptor range [{}, {}]",
                                            axis_name,
                                            axis_spec.expr,
                                            if abi_ty.signed { "signed" } else { "unsigned" },
                                            abi_ty.bits,
                                            min_v,
                                            max_v
                                        ),
                                        witness,
                                    )
                                    .with_contract_fields(vec![
                                        format!("launch_grid.{axis_name}.expr"),
                                        format!("launch_grid.{axis_name}.abi_type"),
                                    ]),
                                );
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
                    let probed = probes
                        .get("__launch_bdim_probe")
                        .copied()
                        .ok_or("Missing memory model probe")?;
                    witness.insert("block_dim".to_string(), probed);
                    findings.push(
                        Finding::violation(
                            "abi",
                            "LAUNCH_ABI_ZERO_DIMENSION",
                            format!(
                                "Launch block_dim_expr ('{}') admits non-positive CTA count {} <= 0",
                                contract.block_dim_expr, probed
                            ),
                            witness,
                        )
                        .with_contract_fields(vec!["block_dim_expr".to_string()]),
                    );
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
                            findings.push(
                                Finding::violation(
                                    "memory",
                                    "NARROW_INTEGER_OVERFLOW",
                                    format!(
                                        "Host-to-device ABI scalar '{}' ('{}') overflows {} {}-bit range [{}, {}]",
                                        s_name,
                                        sb.expr,
                                        if abi_ty.signed { "signed" } else { "unsigned" },
                                        abi_ty.bits,
                                        min_v,
                                        max_v
                                    ),
                                    witness,
                                )
                                .with_contract_fields(vec![
                                    format!("scalar_bindings.{s_name}.expr"),
                                    format!("scalar_bindings.{s_name}.abi_type"),
                                ]),
                            );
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
        if kernel.has_unresolved_peer_sync && cob.pre_peer_wait_guard == BoolExpr::Lit(false) {
            continue;
        }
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
    if let Some(witness) = division_witness {
        for (active_loops, div_cobs) in &div_by_loops {
            if found_div_zero {
                break;
            }
            let verify_w: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, active_loops)?;
                for (f2i_k, &(flo, fhi)) in f2i_nonzero_bounds {
                    ctx.set_var_bounds_i128(f2i_k, flo, fhi);
                }
                let mut obs = Vec::with_capacity(div_cobs.len());
                for cob in div_cobs {
                    let prefix_g = build_causal_prefix_guard(
                        kernel,
                        contract,
                        &ctx,
                        cob.seq_order,
                        active_loops,
                    );
                    let guard = BoolExpr::and(
                        if kernel.has_unresolved_peer_sync {
                            BoolExpr::and(cob.guard.clone(), cob.pre_peer_wait_guard.clone())
                        } else {
                            cob.guard.clone()
                        },
                        prefix_g,
                    );
                    obs.push((guard, cob.expr.clone()));
                }
                match ctx.verify_concrete_division_obligation(z3, &obs, witness)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive concrete division witness discharge: {}",
                            r
                        ));
                    }
                    SatOutcome::Sat(verified_witness) => {
                        found_div_zero = true;
                        let locs = match div_cobs.first() {
                            Some(first_cob) => mem_cast_loc(kernel, &first_cob.site),
                            None => Vec::new(),
                        };
                        findings.push(
                            Finding::violation(
                                "memory",
                                "INTEGER_DIVIDE_BY_ZERO",
                                "Integer division by zero reached during concrete single-warp execution",
                                verified_witness,
                            )
                            .with_locations(locs),
                        );
                    }
                }
                Ok(())
            })();
            if let Err(e) = verify_w {
                unknowns.push(e);
            }
        }
        if !found_div_zero && div_by_loops.is_empty() {
            unknowns.push(
                "Concrete division witness produced without lowered divisor obligation".to_string(),
            );
        }
    }
    for (active_loops, div_cobs) in div_by_loops {
        if found_div_zero {
            break;
        }
        let run_div: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &active_loops)?;
            for (f2i_k, &(flo, fhi)) in f2i_nonzero_bounds {
                ctx.set_var_bounds_i128(f2i_k, flo, fhi);
            }
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for cob in div_cobs {
                if let Some((lo, hi)) = ctx.infer_bounds(&cob.expr) {
                    if lo > 0 || hi < 0 {
                        continue;
                    }
                }
                let prefix_g =
                    build_causal_prefix_guard(kernel, contract, &ctx, cob.seq_order, &active_loops);
                batch.push(BatchObligation {
                    guard: BoolExpr::and(
                        if kernel.has_unresolved_peer_sync {
                            BoolExpr::and(cob.guard.clone(), cob.pre_peer_wait_guard.clone())
                        } else {
                            cob.guard.clone()
                        },
                        prefix_g,
                    ),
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "INTEGER_DIVIDE_BY_ZERO",
                            format!(
                                "Integer division/remainder at {} admits zero divisor",
                                meta.site
                            ),
                            witness,
                        )
                        .with_locations(mem_cast_loc(kernel, &meta.site))
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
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
                if let (Some((lo_b, _)), Some((_, hi_b))) =
                    (ctx.infer_bounds(&lo_expr), ctx.infer_bounds(&hi_expr))
                {
                    if lo_b >= min_v && hi_b <= max_v {
                        continue;
                    }
                }
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, lo_expr, SymExpr::Const(min_v as i64)),
                    BoolExpr::cmp(CmpOp::Gt, hi_expr, SymExpr::Const(max_v as i64)),
                );
                let prefix_g =
                    build_causal_prefix_guard(kernel, contract, &ctx, cob.seq_order, &active_loops);
                batch.push(BatchObligation {
                    guard: BoolExpr::and(
                        if kernel.has_unresolved_peer_sync {
                            BoolExpr::and(cob.guard.clone(), cob.pre_peer_wait_guard.clone())
                        } else {
                            cob.guard.clone()
                        },
                        prefix_g,
                    ),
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "NARROW_INTEGER_OVERFLOW",
                            format!(
                                "Expression at {} overflows {} {}-bit range [{}, {}]",
                                cob.site,
                                if cob.signed { "signed" } else { "unsigned" },
                                cob.bits,
                                min_v,
                                max_v
                            ),
                            witness,
                        )
                        .with_locations(mem_cast_loc(kernel, &cob.site))
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
            let wvars = active_witness_vec(kernel, &cob.active_loops, has_nd_grid);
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "NARROW_INTEGER_OVERFLOW",
                            format!(
                                "Expression at {} overflows {} {}-bit range [{}, {}]",
                                cob.site,
                                if cob.signed { "signed" } else { "unsigned" },
                                cob.bits,
                                min_v,
                                max_v
                            ),
                            witness,
                        )
                        .with_locations(mem_cast_loc(kernel, &cob.site))
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
    let mut gm_race_groups: BTreeMap<String, Vec<&CoalescedMemFamily<'_>>> = BTreeMap::new();
    let mut ws_oob_groups: BTreeMap<Vec<usize>, Vec<&CoalescedMemFamily<'_>>> = BTreeMap::new();
    let mut ws_race_fams: Vec<&CoalescedMemFamily<'_>> = Vec::new();

    for fam in &coalesced_mops {
        let mop = fam.rep;
        if kernel.has_unresolved_peer_sync && mop.pre_peer_wait_guard == BoolExpr::Lit(false) {
            continue;
        }
        if arch.sram_pools.contains_key(&mop.space) {
            sram_groups
                .entry((
                    mop.space.clone(),
                    mop.buffer.clone(),
                    mop.active_loops.clone(),
                ))
                .or_default()
                .push(fam);
        } else if mop.space == "gm" {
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
                if mop.alignment_req > t_spec.elem_bytes {
                    gm_align_groups
                        .entry((mop.buffer.clone(), mop.active_loops.clone()))
                        .or_default()
                        .push(fam);
                }
                gm_race_groups
                    .entry(mop.buffer.clone())
                    .or_default()
                    .push(fam);
            } else if mop.buffer == "__hacc_workspace"
                && contract.workspace_bytes_per_block_expr.is_some()
            {
                ws_oob_groups
                    .entry(mop.active_loops.clone())
                    .or_default()
                    .push(fam);
                ws_race_fams.push(fam);
            } else {
                unknowns.push(format!(
                    "Unbound external global memory access on '{}' at op #{}",
                    mop.buffer, mop.op_id
                ));
            }
        } else {
            unknowns.push(format!(
                "Unmodeled memory space '{}' on '{}' at op #{}",
                mop.space, mop.buffer, mop.op_id
            ));
        }
    }

    if let Some(ref ws_expr_str) = contract.workspace_bytes_per_block_expr {
        let mut found_ws_oob = false;
        for (active_loops, fams) in ws_oob_groups {
            if found_ws_oob {
                break;
            }
            let run_ws: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &active_loops)?;
                for (f2i_k, &(flo, fhi)) in f2i_nonzero_bounds {
                    ctx.set_var_bounds_i128(f2i_k, flo, fhi);
                }
                let ws_cap = parse_contract_expr(ws_expr_str)?;
                let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
                let mut batch = Vec::new();
                for fam in fams {
                    let mop = fam.rep;
                    let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "ws");
                    let viol = BoolExpr::or(
                        BoolExpr::cmp(CmpOp::Lt, fam_lo, SymExpr::Const(0)),
                        BoolExpr::cmp(CmpOp::Gt, fam_hi, ws_cap.clone()),
                    );
                    let prefix_g = build_causal_prefix_guard(
                        kernel,
                        contract,
                        &ctx,
                        mop.seq_order,
                        &active_loops,
                    );
                    batch.push(BatchObligation {
                        guard: BoolExpr::and(mop.guard.clone(), prefix_g),
                        violation: viol,
                        witness_vars: wvars.clone(),
                        probe_exprs: Vec::new(),
                        meta: mop,
                    });
                }
                match ctx.check_batch(z3, batch)? {
                    BatchOutcome::AllUnsat => {}
                    BatchOutcome::Unknown(r) => {
                        unknowns.push(format!("Inconclusive workspace bounds check: {}", r));
                    }
                    BatchOutcome::Hit {
                        meta: mop, witness, ..
                    } => {
                        found_ws_oob = true;
                        findings.push(
                            Finding::violation(
                                "memory",
                                "GM_OUT_OF_BOUNDS",
                                format!(
                                    "Workspace {} footprint on gm:__hacc_workspace exceeds per-block [0, {})",
                                    mop.kind.as_str(),
                                    ws_expr_str
                                ),
                                witness,
                            )
                            .with_locations(mem_op_loc(kernel, mop.op_id, "primary"))
                            .with_contract_fields(vec![
                                "workspace_bytes_per_block_expr".to_string(),
                            ])
                            .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                        );
                    }
                }
                Ok(())
            })();
            if let Err(e) = run_ws {
                unknowns.push(e);
            }
        }

        if arch.sub_cores_per_core > 1
            && kernel.core_role != CoreRole::MixAic
            && !ws_race_fams.is_empty()
        {
            let run_sb_ws: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &[])?;
                ctx.declare_bounded_var("__kv_sb0", 0, arch.sub_cores_per_core - 1);
                ctx.declare_bounded_var("__kv_sb1", 0, arch.sub_cores_per_core - 1);
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::v("__kv_sb0"),
                    SymExpr::v("__kv_sb1"),
                ));
                let mut batch = Vec::new();
                for i in 0..ws_race_fams.len() {
                    for j in i..ws_race_fams.len() {
                        let f1 = ws_race_fams[i];
                        let f2 = ws_race_fams[j];
                        if f1.rep.kind == MemKind::Read && f2.rep.kind == MemKind::Read {
                            continue;
                        }
                        if !f1.rep.active_loops.is_empty() || !f2.rep.active_loops.is_empty() {
                            continue;
                        }
                        let (r_lo1, r_hi1) = f1.instantiate(&mut ctx, "wsb0");
                        let (r_lo2, r_hi2) = f2.instantiate(&mut ctx, "wsb1");
                        let lo1 = subst_sym(&r_lo1, "sub_block_idx", &SymExpr::v("__kv_sb0"));
                        let hi1 = subst_sym(&r_hi1, "sub_block_idx", &SymExpr::v("__kv_sb0"));
                        let lo2 = subst_sym(&r_lo2, "sub_block_idx", &SymExpr::v("__kv_sb1"));
                        let hi2 = subst_sym(&r_hi2, "sub_block_idx", &SymExpr::v("__kv_sb1"));
                        let g1 =
                            subst_bool(&f1.rep.guard, "sub_block_idx", &SymExpr::v("__kv_sb0"));
                        let g2 =
                            subst_bool(&f2.rep.guard, "sub_block_idx", &SymExpr::v("__kv_sb1"));
                        let overlap = BoolExpr::and(
                            BoolExpr::cmp(CmpOp::Lt, lo1, hi2),
                            BoolExpr::cmp(CmpOp::Lt, lo2, hi1),
                        );
                        batch.push(BatchObligation {
                            guard: BoolExpr::and(g1, g2),
                            violation: overlap,
                            witness_vars: vec![
                                "block_idx".to_string(),
                                "__kv_sb0".to_string(),
                                "__kv_sb1".to_string(),
                            ],
                            probe_exprs: Vec::new(),
                            meta: (f1.rep, f2.rep),
                        });
                    }
                }
                match ctx.check_batch(z3, batch)? {
                    BatchOutcome::AllUnsat => {}
                    BatchOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive sub-block workspace race check: {}",
                            r
                        ));
                    }
                    BatchOutcome::Hit {
                        meta: (m1, m2),
                        witness,
                        ..
                    } => {
                        findings.push(
                            Finding::violation(
                                "sync",
                                "CROSS_CORE_WORKSPACE_RACE",
                                format!(
                                    "Distinct vector sub-blocks share overlapping workspace {}/{} bytes inside the same block",
                                    m1.kind.as_str(),
                                    m2.kind.as_str()
                                ),
                                witness,
                            )
                            .with_locations(mem_pair_locs(kernel, m1.op_id, m2.op_id))
                            .with_contract_fields(vec![
                                "workspace_bytes_per_block_expr".to_string(),
                            ]),
                        );
                    }
                }
                Ok(())
            })();
            if let Err(e) = run_sb_ws {
                unknowns.push(e);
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
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
            let dyn_alloc_ceil = if space == "smem" || space == "shared" {
                match contract.dynamic_shared_mem_bytes_expr.as_ref() {
                    Some(ds) => Some(SymExpr::add(
                        SymExpr::Const(kernel.launch_reqs.static_smem_bytes),
                        parse_contract_expr(ds)?,
                    )),
                    None => None,
                }
            } else {
                None
            };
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
                let mut upper_viol = BoolExpr::cmp(
                    CmpOp::Gt,
                    fam_hi.clone(),
                    SymExpr::Const(pool.user_allocatable_bytes),
                );
                if let Some(ref alloc_ceil) = dyn_alloc_ceil {
                    upper_viol = BoolExpr::or(
                        upper_viol,
                        BoolExpr::cmp(CmpOp::Gt, fam_hi.clone(), alloc_ceil.clone()),
                    );
                }
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, fam_lo, SymExpr::Const(0)),
                    BoolExpr::or(upper_viol, align_viol),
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
                    let hi_eval = probes
                        .get("__sram_hi_probe")
                        .copied()
                        .ok_or("Missing memory model probe")?;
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION",
                            format!(
                                "On-chip {} on {}:{} {}",
                                mop.kind.as_str(),
                                space,
                                buffer,
                                detail
                            ),
                            witness,
                        )
                        .with_locations(mem_op_loc(kernel, mop.op_id, "primary"))
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for mop in mops {
                batch.push(BatchObligation {
                    guard: BoolExpr::Lit(true),
                    violation: mop.guard.clone(),
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: mop,
                });
            }
            if let BatchOutcome::Hit {
                meta: mop, witness, ..
            } = ctx.check_batch(z3, batch)?
            {
                seen_ro_mut.insert(buffer.clone());
                findings.push(
                    Finding::violation(
                        "memory",
                        "READ_ONLY_INPUT_MUTATION",
                        format!("Kernel mutates read_only contract tensor '{}'", buffer),
                        witness,
                    )
                    .with_locations(mem_op_loc(kernel, mop.op_id, "primary"))
                    .with_contract_fields(vec![format!("tensors.{buffer}.access")]),
                );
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
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
            let mut batch = Vec::new();
            for fam in fams {
                let mop = fam.rep;
                let (fam_lo, fam_hi) = fam.instantiate(&mut ctx, "gm");
                let viol = BoolExpr::or(
                    BoolExpr::cmp(CmpOp::Lt, fam_lo, SymExpr::Const(0)),
                    BoolExpr::cmp(CmpOp::Gt, fam_hi, alloc_e.clone()),
                );
                let prefix_g =
                    build_causal_prefix_guard(kernel, contract, &ctx, mop.seq_order, &active_loops);
                batch.push(BatchObligation {
                    guard: BoolExpr::and(
                        if kernel.has_unresolved_peer_sync {
                            BoolExpr::and(mop.guard.clone(), mop.pre_peer_wait_guard.clone())
                        } else {
                            mop.guard.clone()
                        },
                        prefix_g,
                    ),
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "GM_OUT_OF_BOUNDS",
                            format!(
                                "Physical {} footprint on gm:{} exceeds allocated [0, {} * {})",
                                mop.kind.as_str(),
                                buffer,
                                t_spec.total_elements_expr,
                                t_spec.elem_bytes
                            ),
                            witness,
                        )
                        .with_locations(mem_op_loc(kernel, mop.op_id, "primary"))
                        .with_contract_fields(vec![
                            format!("tensors.{buffer}.total_elements_expr"),
                            format!("tensors.{buffer}.elem_bytes"),
                        ])
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
            let wvars = active_witness_vec(kernel, &active_loops, has_nd_grid);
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
                    findings.push(
                        Finding::violation(
                            "memory",
                            "GM_ALIGNMENT_VIOLATION",
                            format!(
                                "Vectorized {} on gm:{} violates required {}B alignment",
                                mop.kind.as_str(),
                                buffer,
                                mop.alignment_req
                            ),
                            witness,
                        )
                        .with_locations(mem_op_loc(kernel, mop.op_id, "primary"))
                        .with_contract_fields(vec![format!("tensors.{buffer}.elem_bytes")])
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
                }
            }
            Ok(())
        })();
        if let Err(e) = run_align {
            unknowns.push(e);
        }
    }

    let mut seen_gm_race: BTreeSet<String> = BTreeSet::new();
    for (buffer, fams) in gm_race_groups {
        if seen_gm_race.contains(&buffer) || !fams.iter().any(|f| f.rep.kind != MemKind::Read) {
            continue;
        }
        let run_race: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.set_f2i_sources(&kernel.f2i_sources);
            for (fname, &(flo, fhi)) in f2i_nonzero_bounds {
                ctx.set_var_bounds_i128(fname, flo, fhi);
                ctx.set_var_bounds_i128(&format!("{fname}@blk_1"), flo, fhi);
                ctx.set_var_bounds_i128(&format!("{fname}@blk_2"), flo, fhi);
            }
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
                    let c1_name = format!("__kv_{}_1", base_var);
                    let c2_name = format!("__kv_{}_2", base_var);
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
                ctx.declare_var("__kv_b1");
                ctx.declare_var("__kv_b2");
                if let Some((_, hi)) = b_bounds {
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
                race_wvars.push("__kv_b1".to_string());
                race_wvars.push("__kv_b2".to_string());
            }

            let max_tid = (contract.threads_per_block - 1).max(0);
            ctx.declare_bounded_var("__kv_tid1", 0, max_tid);
            ctx.declare_bounded_var("__kv_tid2", 0, max_tid);
            let sub_cap = arch.sub_cores_per_core.max(1);
            ctx.declare_bounded_var("__kv_sb1", 0, (sub_cap - 1).max(0));
            ctx.declare_bounded_var("__kv_sb2", 0, (sub_cap - 1).max(0));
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
            race_wvars.push("__kv_tid1".to_string());
            race_wvars.push("__kv_tid2".to_string());

            let mut batch = Vec::new();
            for i in 0..fams.len() {
                for j in i..fams.len() {
                    let fam_a = fams[i];
                    let fam_b = fams[j];
                    let mop_a = fam_a.rep;
                    let mop_b = fam_b.rep;
                    if mop_a.kind == MemKind::Read && mop_b.kind == MemKind::Read {
                        continue;
                    }
                    let mut pair_vars = race_wvars.clone();
                    let mut domain = BoolExpr::Lit(true);
                    for (side, mop) in [(1, mop_a), (2, mop_b)] {
                        for &lid in &mop.active_loops {
                            let lp = &kernel.loops[lid];
                            let name = format!("__kv_iv{}_{}", side, lp.iv_name);
                            ctx.declare_var(&name);
                            let mut trip =
                                subst_block_instance_sym(&lp.trip_count, side, has_nd_grid);
                            for &outer in &mop.active_loops {
                                let iv = &kernel.loops[outer].iv_name;
                                trip = subst_sym(
                                    &trip,
                                    iv,
                                    &SymExpr::Var(format!("__kv_iv{}_{}", side, iv)),
                                );
                            }
                            if let Some((_, hi)) = ctx.infer_bounds(&trip) {
                                ctx.set_var_bounds_i128(&name, 0, (hi - 1).max(0));
                            }
                            let iv = SymExpr::Var(name.clone());
                            domain = BoolExpr::and(
                                domain,
                                BoolExpr::and(
                                    BoolExpr::cmp(CmpOp::Ge, iv.clone(), SymExpr::Const(0)),
                                    BoolExpr::cmp(CmpOp::Lt, iv, trip),
                                ),
                            );
                            pair_vars.push(name);
                        }
                    }
                    let tag1 = format!("gmr1_{}_{}", i, j);
                    let tag2 = format!("gmr2_{}_{}", i, j);
                    let (fam_lo1, fam_hi1) = fam_a.instantiate(&mut ctx, &tag1);
                    let (fam_lo2, fam_hi2) = fam_b.instantiate(&mut ctx, &tag2);
                    let mut g1 = subst_block_instance_bool(&mop_a.guard, 1, has_nd_grid);
                    let mut g2 = subst_block_instance_bool(&mop_b.guard, 2, has_nd_grid);
                    let mut lo1 = subst_block_instance_sym(&fam_lo1, 1, has_nd_grid);
                    let mut hi1 = subst_block_instance_sym(&fam_hi1, 1, has_nd_grid);
                    let mut lo2 = subst_block_instance_sym(&fam_lo2, 2, has_nd_grid);
                    let mut hi2 = subst_block_instance_sym(&fam_hi2, 2, has_nd_grid);
                    for &lp_idx in &mop_a.active_loops {
                        if let Some(lp) = kernel.loops.get(lp_idx) {
                            let iv1_v = SymExpr::Var(format!("__kv_iv1_{}", lp.iv_name));
                            g1 = subst_bool(&g1, &lp.iv_name, &iv1_v);
                            lo1 = subst_sym(&lo1, &lp.iv_name, &iv1_v);
                            hi1 = subst_sym(&hi1, &lp.iv_name, &iv1_v);
                        }
                    }
                    for &lp_idx in &mop_b.active_loops {
                        if let Some(lp) = kernel.loops.get(lp_idx) {
                            let iv2_v = SymExpr::Var(format!("__kv_iv2_{}", lp.iv_name));
                            g2 = subst_bool(&g2, &lp.iv_name, &iv2_v);
                            lo2 = subst_sym(&lo2, &lp.iv_name, &iv2_v);
                            hi2 = subst_sym(&hi2, &lp.iv_name, &iv2_v);
                        }
                    }
                    if ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2) {
                        continue;
                    }
                    let same_idem_const = contract.race_policy
                        == Some(RacePolicy::AllowIdenticalAlignedWrites)
                        && mop_a.kind == MemKind::Write
                        && mop_b.kind == MemKind::Write
                        && matches!(
                            &mop_a.value_expr,
                            Some(ValueExpr::F32(_) | ValueExpr::Bits { .. })
                        )
                        && mop_a.value_expr == mop_b.value_expr
                        && mop_a.physical_lo == mop_a.logical_lo
                        && mop_a.physical_hi == mop_a.logical_hi
                        && mop_b.physical_lo == mop_b.logical_lo
                        && mop_b.physical_hi == mop_b.logical_hi
                        && !fam_a.is_parametric_span
                        && !fam_b.is_parametric_span
                        && fam_a.span_bytes == fam_b.span_bytes;
                    let guard = BoolExpr::and(domain, BoolExpr::and(g1, g2));
                    let compatible_atomic =
                        atomic_tag(mop_a).is_some() && atomic_tag(mop_a) == atomic_tag(mop_b);
                    let overlap = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Lt, lo1.clone(), hi2.clone()),
                        BoolExpr::cmp(CmpOp::Lt, lo2.clone(), hi1.clone()),
                    );
                    let violation = if compatible_atomic {
                        let elem = contract.tensors[&buffer].elem_bytes;
                        BoolExpr::and(
                            overlap,
                            [lo1, lo2, hi1, hi2].into_iter().fold(
                                BoolExpr::Lit(false),
                                |bad, addr| {
                                    BoolExpr::or(
                                        bad,
                                        BoolExpr::cmp(
                                            CmpOp::Ne,
                                            SymExpr::Mod(Box::new(addr), elem),
                                            SymExpr::Const(0),
                                        ),
                                    )
                                },
                            ),
                        )
                    } else if same_idem_const {
                        BoolExpr::and(
                            overlap,
                            BoolExpr::or(
                                BoolExpr::or(
                                    BoolExpr::cmp(
                                        CmpOp::Ne,
                                        SymExpr::Mod(Box::new(lo1.clone()), fam_a.span_bytes),
                                        SymExpr::Const(0),
                                    ),
                                    BoolExpr::cmp(CmpOp::Ne, lo1, lo2),
                                ),
                                BoolExpr::cmp(CmpOp::Ne, hi1, hi2),
                            ),
                        )
                    } else {
                        overlap
                    };
                    batch.push(BatchObligation {
                        guard,
                        violation,
                        witness_vars: pair_vars,
                        probe_exprs: Vec::new(),
                        meta: (mop_a.op_id, mop_b.op_id),
                    });
                }
            }

            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive inter-block write race check on {}: {}",
                        buffer, r
                    ));
                }
                BatchOutcome::Hit {
                    meta: (op_a, op_b),
                    witness,
                    ..
                } => {
                    seen_gm_race.insert(buffer.clone());
                    findings.push(
                        Finding::violation(
                            "memory",
                            "INTER_BLOCK_PHYSICAL_WRITE_RACE",
                            format!(
                                "Concurrent blocks overwrite overlapping physical bytes on gm:{} (including coarse DMA/tail granularity)",
                                buffer
                            ),
                            witness,
                        )
                        .with_locations(mem_pair_locs(kernel, op_a, op_b))
                        .with_contract_fields(vec![format!("tensors.{buffer}")])
                        .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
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
            && matches!(
                lop.kind,
                LifecycleKind::TmaTensorRead | LifecycleKind::TmaTensorWrite
            )
            && !contract.tensors.contains_key(&lop.target)
        {
            unknowns.push(format!(
                "Unbound external TMA tensor transfer on '{}' at op #{}",
                lop.target, lop.op_id
            ));
            continue;
        }
        if lop.space == "gm"
            && lop.kind == LifecycleKind::TmaTensorWrite
            && !seen_ro_mut.contains(&lop.target)
        {
            if let Some(t_spec) = contract.tensors.get(&lop.target) {
                if t_spec.access == "read_only" {
                    let run_tma_ro: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        ctx.bind_exec_domain(arch, kernel, &lop.active_loops)?;
                        let wvars = active_witness_vec(kernel, &lop.active_loops, has_nd_grid);
                        let wrefs: Vec<&str> = wvars.iter().map(|s| s.as_str()).collect();
                        match ctx.check_single(z3, &BoolExpr::Lit(true), &lop.guard, &wrefs)? {
                            SatOutcome::Unsat => {}
                            SatOutcome::Unknown(r) => {
                                unknowns.push(format!(
                                    "Inconclusive TMA read-only mutation check on {}: {}",
                                    lop.target, r
                                ));
                            }
                            SatOutcome::Sat(witness) => {
                                seen_ro_mut.insert(lop.target.clone());
                                findings.push(
                                    Finding::violation(
                                        "memory",
                                        "READ_ONLY_INPUT_MUTATION",
                                        format!(
                                            "TMA store mutates read_only contract tensor '{}'",
                                            lop.target
                                        ),
                                        witness,
                                    )
                                    .with_locations(mem_op_loc(kernel, lop.op_id, "primary"))
                                    .with_contract_fields(
                                        vec![format!("tensors.{}.access", lop.target)],
                                    ),
                                );
                            }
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

    if kernel.has_unresolved_peer_sync {
        return (findings, unknowns);
    }
    if peer_kernel_for_io.is_some() && kernel.core_role == CoreRole::MixAiv {
        return (findings, unknowns);
    }

    for t_name in &contract.tensor_order {
        if let Some(t_spec) = contract.tensors.get(t_name) {
            if t_spec.must_read == Some(true) {
                let run_dead_in: Result<(), String> = (|| {
                    let ctx = SmtContext::new(contract)?;
                    let tot_e = parse_contract_expr(&t_spec.total_elements_expr)?;
                    let (grid_pos_b, _) = build_grid_positive_exprs(contract)?;
                    let mut accesses: Vec<(&[usize], &BoolExpr)> = Vec::new();
                    for mop in &kernel.mem_ops {
                        if mop.space == "gm"
                            && mop.buffer == *t_name
                            && (mop.kind == MemKind::Read || mop.kind == MemKind::AtomicRmw)
                        {
                            accesses.push((&mop.active_loops, &mop.guard));
                        }
                    }
                    for lop in &kernel.lifecycle_ops {
                        if lop.space == "gm"
                            && lop.target == *t_name
                            && lop.kind == LifecycleKind::TmaTensorRead
                        {
                            accesses.push((&lop.active_loops, &lop.guard));
                        }
                    }
                    let guard = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Ge, tot_e, SymExpr::Const(1)),
                        grid_pos_b,
                    );
                    let prim_res = check_missing_access(&ctx, kernel, arch, z3, &guard, &accesses)?;
                    let final_res = match (prim_res, peer_kernel_for_io) {
                        (SatOutcome::Sat(_), Some(pk)) => {
                            let mut p_acc: Vec<(&[usize], &BoolExpr)> = Vec::new();
                            for mop in &pk.mem_ops {
                                if mop.space == "gm"
                                    && mop.buffer == *t_name
                                    && (mop.kind == MemKind::Read || mop.kind == MemKind::AtomicRmw)
                                {
                                    p_acc.push((&mop.active_loops, &mop.guard));
                                }
                            }
                            check_missing_access(&ctx, pk, arch, z3, &guard, &p_acc)?
                        }
                        (other, _) => other,
                    };
                    match final_res {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive input consumption check on {}: {}",
                                t_name, r
                            ));
                        }
                        SatOutcome::Sat(witness) => {
                            findings.push(
                                Finding::violation(
                                    "memory",
                                    "DEAD_CONTRACT_INPUT",
                                    format!(
                                        "Mandatory contract input tensor '{}' is unread across all active kernel paths",
                                        t_name
                                    ),
                                    witness,
                                )
                                .with_contract_fields(vec![format!("tensors.{t_name}.must_read")]),
                            );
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
                    let mut accesses: Vec<(&[usize], &BoolExpr)> = Vec::new();
                    let mut writes = Vec::new();
                    for m in &kernel.mem_ops {
                        if m.space == "gm"
                            && m.buffer == *t_name
                            && matches!(m.kind, MemKind::Write | MemKind::AtomicRmw)
                        {
                            accesses.push((&m.active_loops, &m.guard));
                            writes.push((
                                cancel_affine_difference(&m.logical_hi, &m.logical_lo),
                                contract.threads_per_block,
                            ));
                        }
                    }
                    let cov_kernel = match peer_kernel_for_io {
                        Some(pk)
                            if accesses.is_empty()
                                && pk.mem_ops.iter().any(|m| {
                                    m.space == "gm"
                                        && m.buffer == *t_name
                                        && matches!(m.kind, MemKind::Write | MemKind::AtomicRmw)
                                }) =>
                        {
                            for m in &pk.mem_ops {
                                if m.space == "gm"
                                    && m.buffer == *t_name
                                    && matches!(m.kind, MemKind::Write | MemKind::AtomicRmw)
                                {
                                    accesses.push((&m.active_loops, &m.guard));
                                    writes.push((
                                        cancel_affine_difference(&m.logical_hi, &m.logical_lo),
                                        contract.threads_per_block,
                                    ));
                                }
                            }
                            pk
                        }
                        _ => kernel,
                    };
                    for m in &cov_kernel.lifecycle_ops {
                        if m.space == "gm"
                            && m.target == *t_name
                            && m.kind == LifecycleKind::TmaTensorWrite
                            && std::ptr::eq(cov_kernel, kernel)
                        {
                            accesses.push((&m.active_loops, &m.guard));
                            let size = match &t_spec.tma_descriptor {
                                Some(td) => SymExpr::Const(td.computed_box_bytes()?),
                                None => parse_contract_expr(
                                    t_spec.tma_box_bytes_expr.as_deref().ok_or_else(|| {
                                        format!("Missing tile volume for {t_name}")
                                    })?,
                                )?,
                            };
                            if m.byte_len.as_ref() != Some(&size) {
                                return Err(format!("Inconsistent tile volume for {t_name}"));
                            }
                            writes.push((size, 1));
                        }
                    }

                    let guard = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Ge, req_bytes_e.clone(), SymExpr::Const(1)),
                        grid_pos_b,
                    );
                    match check_missing_access(&ctx, cov_kernel, arch, z3, &guard, &accesses)? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive output write reachability check on {}: {}",
                                t_name, r
                            ));
                            return Ok(());
                        }
                        SatOutcome::Sat(witness) => {
                            findings.push(
                                Finding::violation(
                                    "memory",
                                    "OUTPUT_COVERAGE_GAP",
                                    format!(
                                        "Output tensor '{}' admits non-empty required slice with zero executed global writes",
                                        t_name
                                    ),
                                    witness,
                                )
                                .with_contract_fields(vec![format!("tensors.{t_name}.access")]),
                            );
                            return Ok(());
                        }
                    }

                    if writes.is_empty() {
                        return Err(format!("Missing output volume proof for {t_name}"));
                    }
                    let mut base = SymExpr::Const(0);
                    let mut activation = Vec::new();
                    let mut exact_upper = true;
                    for ((bytes, threads), &(loops, predicate)) in writes.into_iter().zip(&accesses)
                    {
                        let mut rank = if contract.has_nd_grid() {
                            let gy = match contract.grid_y_expr() {
                                Some(s) => parse_contract_expr(s)?,
                                None => SymExpr::Const(1),
                            };
                            let row = SymExpr::add(
                                SymExpr::v("ctaid_y"),
                                SymExpr::mul(gy, SymExpr::v("ctaid_z")),
                            );
                            SymExpr::add(
                                SymExpr::v("ctaid_x"),
                                SymExpr::mul(parse_contract_expr(contract.grid_x_expr())?, row),
                            )
                        } else {
                            SymExpr::v("block_idx")
                        };
                        let mut count = grid_total_e.clone();
                        for &id in loops {
                            let lp = &cov_kernel.loops[id];
                            let trip = SymExpr::Ite {
                                cond: Box::new(BoolExpr::cmp(
                                    CmpOp::Gt,
                                    lp.trip_count.clone(),
                                    SymExpr::Const(0),
                                )),
                                then_val: Box::new(lp.trip_count.clone()),
                                else_val: Box::new(SymExpr::Const(0)),
                            };
                            count = SymExpr::mul(count, trip.clone());
                            rank = SymExpr::add(SymExpr::mul(rank, trip), SymExpr::v(&lp.iv_name));
                        }
                        let mut vars = BTreeSet::new();
                        collect_sym_vars(&count, &mut vars);
                        collect_sym_vars(&bytes, &mut vars);
                        if !vars.is_subset(&ctx.allowed_symbols)
                            || !ctx.can_compile_sym(&count)
                            || !ctx.can_compile_sym(&bytes)
                        {
                            return Err(format!("Nonuniform output volume for {t_name}"));
                        }
                        let negative = BoolExpr::cmp(CmpOp::Lt, bytes.clone(), SymExpr::Const(0));
                        if !matches!(
                            z3.probe(|z| ctx.check_single(z, &guard, &negative, &[]))?,
                            SatOutcome::Unsat
                        ) {
                            return Err(format!("Unproved nonnegative transfer size for {t_name}"));
                        }
                        let sub_mult = if cov_kernel.core_role == CoreRole::MixAic {
                            1
                        } else {
                            arch.sub_cores_per_core.max(1)
                        };
                        exact_upper &= threads == contract.threads_per_block && sub_mult == 1;
                        let lanes = SymExpr::Const(threads * sub_mult);
                        rank = SymExpr::add(SymExpr::mul(rank, lanes.clone()), SymExpr::v("tid"));
                        let ordinal = SymExpr::add(base.clone(), SymExpr::mul(rank, bytes.clone()));
                        activation.push((loops, predicate, ordinal, lanes.clone()));
                        base = SymExpr::add(base, SymExpr::mul(SymExpr::mul(count, lanes), bytes));
                    }
                    {
                        let cap_viol = BoolExpr::cmp(CmpOp::Lt, base, req_bytes_e.clone());
                        match ctx.check_single(z3, &guard, &cap_viol, &[])? {
                            SatOutcome::Unsat => {
                                for (loops, pred, ordinal, lanes) in activation {
                                    let mut domain = SmtContext::new(contract)?;
                                    domain.bind_exec_domain(arch, cov_kernel, loops)?;
                                    let needed = BoolExpr::and(
                                        BoolExpr::cmp(
                                            CmpOp::Lt,
                                            ordinal.clone(),
                                            req_bytes_e.clone(),
                                        ),
                                        BoolExpr::cmp(CmpOp::Lt, SymExpr::v("tid"), lanes),
                                    );
                                    let missing =
                                        BoolExpr::and(needed, BoolExpr::not(pred.clone()));
                                    if !matches!(
                                        z3.probe(|z| domain.check_single(
                                            z,
                                            &guard,
                                            &missing,
                                            &[]
                                        ))?,
                                        SatOutcome::Unsat
                                    ) {
                                        return Err(format!(
                                            "Unproved enabled write volume on {t_name}"
                                        ));
                                    }
                                    z3.record(&format!("write_volume tensor={t_name} ordinal={ordinal:?} enabled={pred:?}"));
                                }
                            }
                            SatOutcome::Sat(_) if !exact_upper => {
                                return Err(format!("Insufficient proved volume for {t_name}"))
                            }
                            SatOutcome::Unknown(r) => {
                                unknowns.push(format!(
                                    "Inconclusive output coverage volume check on {}: {}",
                                    t_name, r
                                ));
                            }
                            SatOutcome::Sat(witness) => {
                                let mut cfields = vec![format!("tensors.{t_name}.access")];
                                if t_spec.updated_slice_bytes_expr.is_some() {
                                    cfields
                                        .push(format!("tensors.{t_name}.updated_slice_bytes_expr"));
                                } else {
                                    cfields.push(format!("tensors.{t_name}.total_elements_expr"));
                                }
                                findings.push(
                                    Finding::violation(
                                        "memory",
                                        "OUTPUT_COVERAGE_GAP",
                                        format!(
                                            "Maximum written byte volume across all launched blocks and loop trips falls short of required slice on '{}'",
                                            t_name
                                        ),
                                        witness,
                                    )
                                    .with_contract_fields(cfields),
                                );
                            }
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

fn verify_tma_descriptors_and_transfers(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    has_nd_grid: bool,
    default_witness: &BTreeMap<String, i64>,
    findings: &mut Vec<Finding>,
    unknowns: &mut Vec<String>,
    z3: &mut Z3Process,
) {
    let mut invalid_tensors = BTreeSet::new();
    for t_name in &contract.tensor_order {
        let Some(t_spec) = contract.tensors.get(t_name) else {
            continue;
        };
        let Some(td) = &t_spec.tma_descriptor else {
            continue;
        };
        let cfield = vec![format!("tensors.{t_name}.tma_descriptor")];
        let Some(tm_hw) = &arch.tensor_map else {
            invalid_tensors.insert(t_name.clone());
            findings.push(
                Finding::violation(
                    "memory",
                    "TMA_DESCRIPTOR_VIOLATION",
                    format!(
                        "Target architecture '{}' lacks hardware tensor_map support for '{}'",
                        arch.arch_id, t_name
                    ),
                    default_witness.clone(),
                )
                .with_contract_fields(cfield),
            );
            continue;
        };
        let mut static_err: Option<String> = None;
        if td.elem_bytes != t_spec.elem_bytes || !matches!(td.elem_bytes, 1 | 2 | 4 | 8 | 16) {
            static_err = Some(format!(
                "TMA descriptor elem_bytes ({}) disagrees with tensor elem_bytes ({}) or hardware powers-of-two width on '{}'",
                td.elem_bytes, t_spec.elem_bytes, t_name
            ));
        }
        let rank = td.global_dims.len();
        if static_err.is_none() && (rank < 1 || rank > tm_hw.max_rank) {
            static_err = Some(format!(
                "TMA descriptor rank ({}) violates [1, {}] on '{}'",
                rank, tm_hw.max_rank, t_name
            ));
        }
        if static_err.is_none() {
            for d in 0..rank {
                let bd = td.box_dims[d];
                let es = td.elem_strides[d];
                if bd < 1 || bd > tm_hw.max_box_dim {
                    static_err = Some(format!(
                        "TMA box_dims[{d}] ({bd}) violates [1, {}] on '{t_name}'",
                        tm_hw.max_box_dim
                    ));
                    break;
                }
                if es < 1 || es > tm_hw.max_elem_stride {
                    static_err = Some(format!(
                        "TMA elem_strides[{d}] ({es}) violates [1, {}] on '{t_name}'",
                        tm_hw.max_elem_stride
                    ));
                    break;
                }
            }
        }
        if static_err.is_none() {
            let box0_spanned = (td.box_dims[0] - 1) / td.elem_strides[0] + 1;
            let box0_bytes = box0_spanned.saturating_mul(td.elem_bytes);
            if box0_bytes % tm_hw.global_align_bytes != 0 {
                static_err = Some(format!(
                    "TMA innermost box byte span ({box0_bytes}) is not aligned to {}B on '{t_name}'",
                    tm_hw.global_align_bytes
                ));
            } else if let Some(swz) = td.swizzle_bytes {
                let swz_a = tm_hw.global_align_bytes * 2;
                let swz_b = tm_hw.global_align_bytes * 4;
                let swz_c = tm_hw.box_align_bytes;
                let legal_swz = swz == 0 || swz == swz_a || swz == swz_b || swz == swz_c;
                if !legal_swz || (swz > 0 && box0_bytes > swz) {
                    static_err = Some(format!(
                        "TMA swizzle_bytes ({swz}) is invalid or smaller than innermost box span ({box0_bytes}) on '{t_name}'"
                    ));
                }
            }
        }
        if static_err.is_none() {
            if let Some(ref oob) = td.oob_fill {
                if !matches!(oob.as_str(), "zero" | "nan" | "none") {
                    static_err = Some(format!(
                        "Unsupported TMA oob_fill mode '{}' on '{}'",
                        oob, t_name
                    ));
                }
            }
        }
        let comp_bytes = match td.computed_box_bytes() {
            Ok(cb) => cb,
            Err(e) => {
                if static_err.is_none() {
                    static_err = Some(e);
                }
                0
            }
        };
        if let Some(msg) = static_err {
            invalid_tensors.insert(t_name.clone());
            findings.push(
                Finding::violation(
                    "memory",
                    "TMA_DESCRIPTOR_VIOLATION",
                    msg,
                    default_witness.clone(),
                )
                .with_contract_fields(cfield),
            );
            continue;
        }

        let run_sym_td: Result<(), String> = (|| {
            let ctx = SmtContext::new(contract)?;
            let mut gdims_e = Vec::with_capacity(rank);
            for gd_s in &td.global_dims {
                gdims_e.push(parse_contract_expr(gd_s)?);
            }
            let mut gstrides_e = Vec::with_capacity(td.global_strides_bytes.len());
            for gs_s in &td.global_strides_bytes {
                gstrides_e.push(parse_contract_expr(gs_s)?);
            }
            let mut viol_disj = Vec::new();
            if let Some(ref decl_box_s) = t_spec.tma_box_bytes_expr {
                let decl_e = parse_contract_expr(decl_box_s)?;
                viol_disj.push(BoolExpr::cmp(CmpOp::Ne, decl_e, SymExpr::Const(comp_bytes)));
            }
            for gd_e in &gdims_e {
                viol_disj.push(BoolExpr::cmp(CmpOp::Lt, gd_e.clone(), SymExpr::Const(1)));
            }
            for (k, gs_e) in gstrides_e.iter().enumerate() {
                viol_disj.push(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Mod(Box::new(gs_e.clone()), tm_hw.global_align_bytes),
                    SymExpr::Const(0),
                ));
                let min_plane = if k == 0 {
                    SymExpr::mul(gdims_e[0].clone(), SymExpr::Const(td.elem_bytes))
                } else {
                    SymExpr::mul(gdims_e[k].clone(), gstrides_e[k - 1].clone())
                };
                viol_disj.push(BoolExpr::cmp(CmpOp::Lt, gs_e.clone(), min_plane));
            }
            let mut req_span = SymExpr::mul(gdims_e[0].clone(), SymExpr::Const(td.elem_bytes));
            for (k, gs_e) in gstrides_e.iter().enumerate() {
                let extent_k = SymExpr::mul(
                    SymExpr::sub(gdims_e[k + 1].clone(), SymExpr::Const(1)),
                    gs_e.clone(),
                );
                req_span = SymExpr::add(req_span, extent_k);
            }
            let total_cap = SymExpr::mul(
                parse_contract_expr(&t_spec.total_elements_expr)?,
                SymExpr::Const(t_spec.elem_bytes),
            );
            viol_disj.push(BoolExpr::cmp(CmpOp::Gt, req_span, total_cap));

            let full_viol = viol_disj
                .into_iter()
                .fold(BoolExpr::Lit(false), BoolExpr::or);
            match ctx.check_single(z3, &BoolExpr::Lit(true), &full_viol, &[])? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive TMA descriptor validation on {}: {}",
                        t_name, r
                    ));
                }
                SatOutcome::Sat(witness) => {
                    invalid_tensors.insert(t_name.clone());
                    findings.push(
                        Finding::violation(
                            "memory",
                            "TMA_DESCRIPTOR_VIOLATION",
                            format!(
                                "TMA descriptor global dimensions, 16B stride alignment, or storage capacity is violated on '{t_name}'"
                            ),
                            witness,
                        )
                        .with_contract_fields(cfield.clone()),
                    );
                }
            }
            Ok(())
        })();
        if let Err(e) = run_sym_td {
            unknowns.push(e);
        }
    }

    for tr in &kernel.tma_transfers {
        if invalid_tensors.contains(&tr.tensor) {
            continue;
        }
        let Some(t_spec) = contract.tensors.get(&tr.tensor) else {
            continue;
        };
        let Some(td) = &t_spec.tma_descriptor else {
            continue;
        };
        let Some(tm_hw) = &arch.tensor_map else {
            continue;
        };
        let run_tr: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &tr.active_loops)?;
            let wvars = active_witness_vec(kernel, &tr.active_loops, has_nd_grid);
            let wrefs: Vec<&str> = wvars.iter().map(|s| s.as_str()).collect();
            let rank = td.global_dims.len();
            if tr.rank != rank || tr.coords.len() != rank {
                match ctx.check_single(z3, &BoolExpr::Lit(true), &tr.guard, &wrefs)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive TMA instruction rank check on {}: {}",
                            tr.tensor, r
                        ));
                    }
                    SatOutcome::Sat(witness) => {
                        invalid_tensors.insert(tr.tensor.clone());
                        findings.push(
                            Finding::violation(
                                "memory",
                                "TMA_DESCRIPTOR_VIOLATION",
                                format!(
                                    "PTX TMA transfer rank (.{}d, {} coords) disagrees with {}-D tma_descriptor on '{}'",
                                    tr.rank,
                                    tr.coords.len(),
                                    rank,
                                    tr.tensor
                                ),
                                witness,
                            )
                            .with_locations(mem_op_loc(kernel, tr.op_id, "primary"))
                            .with_contract_fields(vec![format!("tensors.{}.tma_descriptor", tr.tensor)]),
                        );
                    }
                }
                return Ok(());
            }
            let mut tr_viols = Vec::new();
            if let Some(ref sm_off) = tr.smem_offset {
                tr_viols.push(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Mod(Box::new(sm_off.clone()), tm_hw.box_align_bytes),
                    SymExpr::Const(0),
                ));
            }
            if td.oob_fill.as_deref() == Some("none") || tr.is_write {
                for (d, ce) in tr.coords.iter().enumerate() {
                    let gd_e = parse_contract_expr(&td.global_dims[d])?;
                    let hi_c = SymExpr::add(ce.clone(), SymExpr::Const(td.box_dims[d]));
                    tr_viols.push(BoolExpr::cmp(CmpOp::Lt, ce.clone(), SymExpr::Const(0)));
                    tr_viols.push(BoolExpr::cmp(CmpOp::Gt, hi_c, gd_e));
                }
            }
            if !tr_viols.is_empty() {
                let v_disj = tr_viols
                    .into_iter()
                    .fold(BoolExpr::Lit(false), BoolExpr::or);
                match ctx.check_single(z3, &tr.guard, &v_disj, &wrefs)? {
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive TMA transfer box check on {}: {}",
                            tr.tensor, r
                        ));
                    }
                    SatOutcome::Sat(witness) => {
                        invalid_tensors.insert(tr.tensor.clone());
                        findings.push(
                            Finding::violation(
                                "memory",
                                "TMA_DESCRIPTOR_VIOLATION",
                                format!(
                                    "TMA transfer on '{}' violates {}B shared-memory box alignment or strict in-bounds box coordinates",
                                    tr.tensor, tm_hw.box_align_bytes
                                ),
                                witness,
                            )
                            .with_locations(mem_op_loc(kernel, tr.op_id, "primary"))
                            .with_contract_fields(vec![format!("tensors.{}.tma_descriptor", tr.tensor)]),
                        );
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = run_tr {
            unknowns.push(e);
        }
    }
}
