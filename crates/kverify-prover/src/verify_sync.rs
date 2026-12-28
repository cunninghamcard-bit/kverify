use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::Finding;
use kverify_ir::cfg::{LifecycleKind, MemKind, SyncKind};
use kverify_ir::expr::{
    cancel_affine_difference, parse_contract_expr, split_affine_base_and_const, subst_bool,
    subst_sym, SymExpr,
};
use kverify_middle::model::{
    AnalyzedKernel, LoweredLifecycleOp, LoweredMemOp, LoweredSyncOp, PhaseTag,
};
use petgraph::algo::tarjan_scc;
use petgraph::graphmap::DiGraphMap;

use crate::smt::{smt_int, SatOutcome, SmtContext, Z3Process};

struct SyncMemFamily<'a> {
    rep: &'a LoweredMemOp,
    base_lo: SymExpr,
    start_offset: i64,
    stride: i64,
    count: i64,
    span_bytes: i64,
    is_parametric_span: bool,
    has_duplicate_static_op: bool,
}

impl<'a> SyncMemFamily<'a> {
    fn instantiate(&self, ctx: &mut SmtContext<'_>, tag: &str) -> (SymExpr, SymExpr, Option<String>) {
        if self.is_parametric_span {
            return (
                self.rep.physical_lo.clone(),
                self.rep.physical_hi.clone(),
                None,
            );
        }
        if self.count <= 1 {
            let lo = SymExpr::add(self.base_lo.clone(), SymExpr::Const(self.start_offset));
            let hi = SymExpr::add(lo.clone(), SymExpr::Const(self.span_bytes));
            return (lo, hi, None);
        }
        let uk = ctx.fresh_var(&format!("suk_{}", tag));
        ctx.set_var_bounds(&uk, 0, self.count - 1);
        ctx.assertions.push(format!("(>= {} 0)", uk));
        ctx.assertions
            .push(format!("(< {} {})", uk, smt_int(self.count)));
        let lo = SymExpr::add(
            SymExpr::add(self.base_lo.clone(), SymExpr::Const(self.start_offset)),
            SymExpr::mul(SymExpr::Const(self.stride), SymExpr::Var(uk.clone())),
        );
        let hi = SymExpr::add(lo.clone(), SymExpr::Const(self.span_bytes));
        (lo, hi, Some(uk))
    }

    fn sig_repr(&self) -> String {
        if self.is_parametric_span {
            format!("P:{:?}:{:?}", self.rep.physical_lo, self.rep.physical_hi)
        } else {
            format!(
                "A:{:?}:{}:{}:{}:{}:{}",
                self.base_lo,
                self.start_offset,
                self.stride,
                self.count,
                self.span_bytes,
                self.has_duplicate_static_op
            )
        }
    }
}

fn coalesce_mem_ops_by_epoch<'a>(
    mem_ops: &'a [LoweredMemOp],
    sync_op_ids: &[usize],
) -> Vec<SyncMemFamily<'a>> {
    let mut out = Vec::new();
    let mut buckets: BTreeMap<
        (
            usize,
            String,
            String,
            String,
            String,
            Vec<usize>,
            String,
            bool,
            bool,
            String,
            i64,
        ),
        (SymExpr, Vec<(i64, &'a LoweredMemOp)>),
    > = BTreeMap::new();

    for mop in mem_ops {
        let epoch = sync_op_ids.partition_point(|&sid| sid < mop.op_id);
        let span_e = cancel_affine_difference(&mop.physical_hi, &mop.physical_lo);
        let SymExpr::Const(span_b) = span_e else {
            out.push(SyncMemFamily {
                rep: mop,
                base_lo: mop.physical_lo.clone(),
                start_offset: 0,
                stride: 0,
                count: 1,
                span_bytes: 0,
                is_parametric_span: true,
                has_duplicate_static_op: false,
            });
            continue;
        };
        if span_b <= 0 {
            out.push(SyncMemFamily {
                rep: mop,
                base_lo: mop.physical_lo.clone(),
                start_offset: 0,
                stride: 0,
                count: 1,
                span_bytes: 0,
                is_parametric_span: true,
                has_duplicate_static_op: false,
            });
            continue;
        }
        let (base_lo, c_off) = split_affine_base_and_const(&mop.physical_lo);
        let key = (
            epoch,
            mop.unit.clone(),
            mop.space.clone(),
            mop.buffer.clone(),
            mop.kind.as_str().to_string(),
            mop.active_loops.clone(),
            format!("{:?}", mop.guard),
            mop.proxy_fenced,
            mop.dcci_covered,
            format!("{:?}", base_lo),
            span_b,
        );
        let entry = buckets.entry(key).or_insert_with(|| (base_lo, Vec::new()));
        entry.1.push((c_off, mop));
    }

    for ((_, _, _, _, _, _, _, _, _, _, span_b), (base_lo, mut items)) in buckets {
        items.sort_by_key(|(off, m)| (*off, m.op_id));
        let mut unique: Vec<(i64, &'a LoweredMemOp, bool)> = Vec::with_capacity(items.len());
        for (off, m) in items {
            if let Some(last) = unique.last_mut() {
                if last.0 == off {
                    last.2 = true;
                    continue;
                }
            }
            unique.push((off, m, false));
        }
        let mut idx = 0usize;
        while idx < unique.len() {
            let (start_off, rep, dup0) = unique[idx];
            if idx + 1 >= unique.len() {
                out.push(SyncMemFamily {
                    rep,
                    base_lo: base_lo.clone(),
                    start_offset: start_off,
                    stride: 0,
                    count: 1,
                    span_bytes: span_b,
                    is_parametric_span: false,
                    has_duplicate_static_op: dup0,
                });
                break;
            }
            let stride = unique[idx + 1].0.saturating_sub(start_off);
            if stride <= 0 {
                out.push(SyncMemFamily {
                    rep,
                    base_lo: base_lo.clone(),
                    start_offset: start_off,
                    stride: 0,
                    count: 1,
                    span_bytes: span_b,
                    is_parametric_span: false,
                    has_duplicate_static_op: dup0,
                });
                idx += 1;
                continue;
            }
            let mut has_dup = dup0 || unique[idx + 1].2;
            let mut end = idx + 2;
            while end < unique.len()
                && unique[end].0.saturating_sub(unique[end - 1].0) == stride
            {
                has_dup = has_dup || unique[end].2;
                end += 1;
            }
            let count = (end - idx) as i64;
            out.push(SyncMemFamily {
                rep,
                base_lo: base_lo.clone(),
                start_offset: start_off,
                stride,
                count,
                span_bytes: span_b,
                is_parametric_span: false,
                has_duplicate_static_op: has_dup,
            });
            idx = end;
        }
    }
    out.sort_by_key(|f| f.rep.op_id);
    out
}

fn merge_loop_indices(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for &x in a {
        set.insert(x);
    }
    for &y in b {
        set.insert(y);
    }
    set.into_iter().collect()
}

pub fn verify_synchronization(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings: Vec<Finding> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();

    if kernel.uses_global_barrier {
        let res_gb: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
            let bdim_s = ctx.lower_sym(&bdim_e)?;
            let viol = format!("(> {} {})", bdim_s, smt_int(arch.physical_cores));
            match ctx.check_sat(z3, &[viol], &[])? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive global barrier residency check: {}", r));
                }
                SatOutcome::Sat(witness) => {
                    findings.push(Finding {
                        category: "sync".to_string(),
                        rule_id: "GLOBAL_BARRIER_RESIDENCY_DEADLOCK".to_string(),
                        message: format!(
                            "Global barrier block_dim can exceed single-wave physical_cores ({})",
                            arch.physical_cores
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = res_gb {
            unknowns.push(e);
        }
    }

    let mut signals_by_chan: BTreeMap<String, Vec<&LoweredSyncOp>> = BTreeMap::new();
    let mut waits_by_chan: BTreeMap<String, Vec<&LoweredSyncOp>> = BTreeMap::new();

    for pool in arch.sram_pools.values() {
        if !pool.dynamic_lifecycle {
            continue;
        }
        let mut allocs: Vec<&LoweredLifecycleOp> = Vec::new();
        let mut deallocs: Vec<&LoweredLifecycleOp> = Vec::new();
        let mut async_reads: Vec<&LoweredLifecycleOp> = Vec::new();
        let mut async_writes: Vec<&LoweredLifecycleOp> = Vec::new();
        let mut wait_reads: Vec<&LoweredLifecycleOp> = Vec::new();
        let mut wait_writes: Vec<&LoweredLifecycleOp> = Vec::new();
        for lop in &kernel.lifecycle_ops {
            if lop.space != pool.name {
                continue;
            }
            match lop.kind {
                LifecycleKind::PoolAlloc => allocs.push(lop),
                LifecycleKind::PoolDealloc => deallocs.push(lop),
                LifecycleKind::PoolAsyncRead => async_reads.push(lop),
                LifecycleKind::PoolAsyncWrite => async_writes.push(lop),
                LifecycleKind::PoolWaitRead => wait_reads.push(lop),
                LifecycleKind::PoolWaitWrite => wait_writes.push(lop),
                _ => {}
            }
        }
        let has_pool_mop = kernel.mem_ops.iter().any(|m| m.space == pool.name);
        let has_pool_use = has_pool_mop || !async_reads.is_empty() || !async_writes.is_empty();
        if has_pool_use && allocs.is_empty() {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                message: format!(
                    "Dynamic on-chip pool '{}' accessed without prior allocation",
                    pool.name
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }
        if allocs.is_empty() {
            continue;
        }
        let min_alloc_id = allocs.iter().map(|a| a.op_id).min().map_or(0, |v| v);
        let pre_alloc_use = async_reads
            .iter()
            .chain(async_writes.iter())
            .any(|u| u.op_id < min_alloc_id && u.active_loops.is_empty());
        if pre_alloc_use {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                message: format!(
                    "Dynamic on-chip pool '{}' accessed before allocation completes",
                    pool.name
                ),
                witness: BTreeMap::new(),
            });
        }
        if deallocs.is_empty() {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                message: format!(
                    "Allocated dynamic on-chip pool '{}' lacks deallocation before CTA exit",
                    pool.name
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }
        if allocs.len() == 1 && deallocs.len() >= 2 {
            let mut reported_multi_dealloc = false;
            for idx_a in 0..deallocs.len() {
                if reported_multi_dealloc {
                    break;
                }
                for idx_b in (idx_a + 1)..deallocs.len() {
                    let d1 = deallocs[idx_a];
                    let d2 = deallocs[idx_b];
                    let res_md: Result<bool, String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        let union_loops = merge_loop_indices(&d1.active_loops, &d2.active_loops);
                        ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                        let tid_a = ctx.declare_var("tid_a");
                        let tid_b = ctx.declare_var("tid_b");
                        let max_tid = (contract.threads_per_block - 1).max(0);
                        ctx.set_var_bounds("tid_a", 0, max_tid);
                        ctx.set_var_bounds("tid_b", 0, max_tid);
                        ctx.assertions.push(format!("(>= {} 0)", tid_a));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid_a,
                            smt_int(contract.threads_per_block)
                        ));
                        ctx.assertions.push(format!("(>= {} 0)", tid_b));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid_b,
                            smt_int(contract.threads_per_block)
                        ));
                        let g1 = ctx.lower_bool(&subst_bool(
                            &d1.guard,
                            "tid",
                            &SymExpr::Var("tid_a".to_string()),
                        ))?;
                        let g2 = ctx.lower_bool(&subst_bool(
                            &d2.guard,
                            "tid",
                            &SymExpr::Var("tid_b".to_string()),
                        ))?;
                        let warp_w = arch.warp_threads.max(1);
                        let (qa, _) = ctx.decompose_euclid(&tid_a, "dealloc_ta", warp_w)?;
                        let (qb, _) = ctx.decompose_euclid(&tid_b, "dealloc_tb", warp_w)?;
                        let cond = if d1.block_id == d2.block_id {
                            "true".to_string()
                        } else {
                            format!("(not (= {} {}))", qa, qb)
                        };
                        match ctx.check_sat(z3, &[g1, g2, cond], &["tid_a", "tid_b"])? {
                            SatOutcome::Sat(witness) => {
                                findings.push(Finding {
                                    category: "sync".to_string(),
                                    rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                                    message: format!(
                                        "Dynamic on-chip pool '{}' deallocated multiple times",
                                        pool.name
                                    ),
                                    witness,
                                });
                                Ok(true)
                            }
                            _ => Ok(false),
                        }
                    })();
                    if let Ok(true) = res_md {
                        reported_multi_dealloc = true;
                        break;
                    }
                }
            }
        }

        let max_dealloc_id = deallocs.iter().map(|d| d.op_id).max().map_or(0, |v| v);
        let unwaited_read = async_reads.iter().any(|r| {
            !wait_reads.iter().any(|w| {
                (w.op_id > r.op_id && w.op_id < max_dealloc_id)
                    || (!r.active_loops.is_empty() && w.active_loops == r.active_loops)
            })
        });
        if unwaited_read {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                message: format!(
                    "Asynchronous read on dynamic pool '{}' lacks completion wait before deallocation",
                    pool.name
                ),
                witness: BTreeMap::new(),
            });
        }

        let unwaited_st = async_writes
            .iter()
            .filter(|w| w.target == "tcgen05_st")
            .any(|st_op| {
                !wait_writes.iter().any(|ww| {
                    (ww.op_id > st_op.op_id && ww.op_id < max_dealloc_id)
                        || (!st_op.active_loops.is_empty()
                            && ww.active_loops == st_op.active_loops)
                })
            });
        if unwaited_st {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                message: format!(
                    "Asynchronous store on dynamic pool '{}' lacks completion wait before deallocation",
                    pool.name
                ),
                witness: BTreeMap::new(),
            });
        }

        let engine_writes: Vec<&LoweredLifecycleOp> = async_writes
            .iter()
            .copied()
            .filter(|w| w.target == "tcgen05_engine")
            .collect();
        if !engine_writes.is_empty() {
            let commits: Vec<&LoweredSyncOp> = kernel
                .sync_ops
                .iter()
                .filter(|s| s.src_unit == "TCGEN05_ENGINE" && s.kind == SyncKind::Signal)
                .collect();
            if commits.is_empty() {
                findings.push(Finding {
                    category: "sync".to_string(),
                    rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                    message: format!(
                        "Asynchronous tensor engine write on '{}' lacks commit before deallocation",
                        pool.name
                    ),
                    witness: BTreeMap::new(),
                });
            } else {
                for ew in &engine_writes {
                    let after_commits: Vec<&LoweredSyncOp> = commits
                        .iter()
                        .copied()
                        .filter(|c| c.op_id > ew.op_id || !c.active_loops.is_empty())
                        .collect();
                    let all_deeper = !after_commits.is_empty()
                        && after_commits
                            .iter()
                            .all(|c| c.active_loops.len() > ew.active_loops.len());
                    if all_deeper {
                        let res_skip: Result<bool, String> = (|| {
                            let mut ctx = SmtContext::new(contract)?;
                            ctx.bind_exec_domain(arch, kernel, &ew.active_loops)?;
                            let ew_g = ctx.lower_bool(&ew.guard)?;
                            let mut skip_all = Vec::new();
                            for c in &after_commits {
                                let mut zero_trips = Vec::new();
                                for &lp_i in &c.active_loops {
                                    if !ew.active_loops.contains(&lp_i) {
                                        if let Some(lp) = kernel.loops.get(lp_i) {
                                            let ts = ctx.lower_sym(&lp.trip_count)?;
                                            zero_trips.push(format!("(<= {} 0)", ts));
                                        }
                                    }
                                }
                                if !zero_trips.is_empty() {
                                    if zero_trips.len() == 1 {
                                        skip_all.push(zero_trips.remove(0));
                                    } else {
                                        skip_all.push(format!("(or {})", zero_trips.join(" ")));
                                    }
                                }
                            }
                            if skip_all.len() != after_commits.len() {
                                return Ok(false);
                            }
                            let mut conds = vec![ew_g];
                            conds.extend(skip_all);
                            if let SatOutcome::Sat(witness) =
                                ctx.check_sat(z3, &conds, &["block_idx", "tid"])?
                            {
                                findings.push(Finding {
                                    category: "sync".to_string(),
                                    rule_id: "POOL_LIFETIME_VIOLATION".to_string(),
                                    message: format!(
                                        "Asynchronous tensor copy/MMA on '{}' remains uncommitted before deallocation on zero-trip inner loop",
                                        pool.name
                                    ),
                                    witness,
                                });
                                return Ok(true);
                            }
                            Ok(false)
                        })();
                        if let Ok(true) = res_skip {
                            break;
                        }
                    }
                }
            }
        }
    }

    if contract.threads_per_block > 1 {
        let bar_inits: Vec<&LoweredLifecycleOp> = kernel
            .lifecycle_ops
            .iter()
            .filter(|l| l.kind == LifecycleKind::BarrierInit)
            .collect();
        let mut seen_bar_init_targets: BTreeSet<String> = BTreeSet::new();
        for bi in &bar_inits {
            if seen_bar_init_targets.contains(&bi.target) {
                continue;
            }
            let res_bi: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &bi.active_loops)?;
                let tid_a = ctx.declare_var("tid_a");
                let tid_b = ctx.declare_var("tid_b");
                let max_tid = (contract.threads_per_block - 1).max(0);
                ctx.set_var_bounds("tid_a", 0, max_tid);
                ctx.set_var_bounds("tid_b", 0, max_tid);
                ctx.assertions.push(format!("(>= {} 0)", tid_a));
                ctx.assertions.push(format!(
                    "(< {} {})",
                    tid_a,
                    smt_int(contract.threads_per_block)
                ));
                ctx.assertions.push(format!("(>= {} 0)", tid_b));
                ctx.assertions.push(format!(
                    "(< {} {})",
                    tid_b,
                    smt_int(contract.threads_per_block)
                ));
                ctx.assertions.push(format!("(not (= {} {}))", tid_a, tid_b));
                let ga = ctx.lower_bool(&subst_bool(
                    &bi.guard,
                    "tid",
                    &SymExpr::Var("tid_a".to_string()),
                ))?;
                let gb = ctx.lower_bool(&subst_bool(
                    &bi.guard,
                    "tid",
                    &SymExpr::Var("tid_b".to_string()),
                ))?;
                let mut conds = vec![ga, gb];
                if let Some(ref si) = bi.slot_index {
                    let sa = ctx.lower_sym(&subst_sym(
                        si,
                        "tid",
                        &SymExpr::Var("tid_a".to_string()),
                    ))?;
                    let sb = ctx.lower_sym(&subst_sym(
                        si,
                        "tid",
                        &SymExpr::Var("tid_b".to_string()),
                    ))?;
                    conds.push(format!("(= {} {})", sa, sb));
                }
                if let SatOutcome::Sat(witness) =
                    ctx.check_sat(z3, &conds, &["tid_a", "tid_b"])?
                {
                    seen_bar_init_targets.insert(bi.target.clone());
                    findings.push(Finding {
                        category: "sync".to_string(),
                        rule_id: "BARRIER_MULTI_LANE_INIT".to_string(),
                        message: format!(
                            "Hardware barrier '{}' initialized concurrently by multiple threads",
                            bi.target
                        ),
                        witness,
                    });
                }
                Ok(())
            })();
            if let Err(e) = res_bi {
                unknowns.push(e);
            }
        }
    }

    let bar_invals: Vec<&LoweredLifecycleOp> = kernel
        .lifecycle_ops
        .iter()
        .filter(|l| l.kind == LifecycleKind::BarrierInvalidate)
        .collect();
    for inv in &bar_invals {
        let post_arrival = kernel.sync_ops.iter().any(|s| {
            s.channel == inv.target
                && s.kind == SyncKind::Signal
                && s.op_id > inv.op_id
                && s.slot_index == inv.slot_index
                && !kernel.lifecycle_ops.iter().any(|reinit| {
                    reinit.kind == LifecycleKind::BarrierInit
                        && reinit.target == inv.target
                        && reinit.slot_index == inv.slot_index
                        && reinit.op_id > inv.op_id
                        && reinit.op_id < s.op_id
                })
        });
        if post_arrival {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "BARRIER_PHASE_IMBALANCE".to_string(),
                message: format!(
                    "Barrier '{}' receives asynchronous arrival after invalidation",
                    inv.target
                ),
                witness: BTreeMap::new(),
            });
        }
    }

    let cluster_arrives: Vec<&LoweredLifecycleOp> = kernel
        .lifecycle_ops
        .iter()
        .filter(|l| l.kind == LifecycleKind::ClusterArrive)
        .collect();
    let cluster_waits: Vec<&LoweredLifecycleOp> = kernel
        .lifecycle_ops
        .iter()
        .filter(|l| l.kind == LifecycleKind::ClusterWait)
        .collect();
    if cluster_arrives.len() != cluster_waits.len() {
        findings.push(Finding {
            category: "sync".to_string(),
            rule_id: "CLUSTER_BARRIER_MISNEST".to_string(),
            message: format!(
                "Cluster barrier imbalance: {} arrives vs {} waits",
                cluster_arrives.len(),
                cluster_waits.len()
            ),
            witness: BTreeMap::new(),
        });
    } else if !cluster_arrives.is_empty() {
        if cluster_waits[0].op_id < cluster_arrives[0].op_id {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "CLUSTER_BARRIER_MISNEST".to_string(),
                message: "Cluster barrier wait precedes initial cluster barrier arrival".to_string(),
                witness: BTreeMap::new(),
            });
        }
        let mut misnested_block = false;
        for idx in 0..cluster_arrives.len().saturating_sub(1) {
            let a1 = cluster_arrives[idx];
            let a2 = cluster_arrives[idx + 1];
            if a1.block_id == a2.block_id
                && !cluster_waits
                    .iter()
                    .any(|w| w.op_id > a1.op_id && w.op_id < a2.op_id)
            {
                misnested_block = true;
                break;
            }
        }
        if misnested_block {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "CLUSTER_BARRIER_MISNEST".to_string(),
                message: "Repeated cluster barrier arrival without intervening cluster wait"
                    .to_string(),
                witness: BTreeMap::new(),
            });
        }
    }

    if contract.cluster_ctas() > 1 {
        let has_dsmem = kernel
            .lifecycle_ops
            .iter()
            .any(|l| l.kind == LifecycleKind::ClusterSharedAccess);
        let has_2cta_dealloc = kernel
            .lifecycle_ops
            .iter()
            .any(|l| l.kind == LifecycleKind::PoolDealloc && l.mode_id == 2);
        if has_dsmem && cluster_waits.is_empty() && !has_2cta_dealloc {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "CLUSTER_BARRIER_MISNEST".to_string(),
                message: "Distributed cluster shared memory accessed without cluster barrier synchronization before CTA exit".to_string(),
                witness: BTreeMap::new(),
            });
        }
    }

    for sop in &kernel.sync_ops {
        if sop.sem_class == "crosscore_flag" {
            if arch.reserved_crosscore_flags.contains(&sop.flag_id) {
                findings.push(Finding {
                    category: "sync".to_string(),
                    rule_id: "RESERVED_FLAG_CONFLICT".to_string(),
                    message: format!(
                        "Cross-core flag_id={} is reserved by hardware global sync",
                        sop.flag_id
                    ),
                    witness: BTreeMap::new(),
                });
            }
            if arch.max_crosscore_flag_id < 0 || sop.flag_id > arch.max_crosscore_flag_id {
                findings.push(Finding {
                    category: "sync".to_string(),
                    rule_id: "ILLEGAL_SEMAPHORE_ID".to_string(),
                    message: format!(
                        "Cross-core flag_id={} unsupported on {} (max={})",
                        sop.flag_id, arch.arch_id, arch.max_crosscore_flag_id
                    ),
                    witness: BTreeMap::new(),
                });
            }
        } else if let Some(sem_spec) = arch.semaphores.get(&sop.sem_class) {
            if sop.flag_id < 0 || sop.flag_id > sem_spec.max_id {
                findings.push(Finding {
                    category: "sync".to_string(),
                    rule_id: "ILLEGAL_SEMAPHORE_ID".to_string(),
                    message: format!(
                        "Semaphore id={} exceeds {} max_id={}",
                        sop.flag_id, sop.sem_class, sem_spec.max_id
                    ),
                    witness: BTreeMap::new(),
                });
            }
        }

        if sop.kind == SyncKind::Signal {
            signals_by_chan
                .entry(sop.channel.clone())
                .or_insert_with(Vec::new)
                .push(sop);
        } else if sop.kind == SyncKind::Wait {
            waits_by_chan
                .entry(sop.channel.clone())
                .or_insert_with(Vec::new)
                .push(sop);
        }
    }

    let mut all_channels: BTreeSet<String> = BTreeSet::new();
    for k in signals_by_chan.keys() {
        all_channels.insert(k.clone());
    }
    for k in waits_by_chan.keys() {
        all_channels.insert(k.clone());
    }

    let mut matched_unit_edges: Vec<(String, String, i64)> = Vec::new();
    let mut matched_event_edges: Vec<(usize, usize)> = Vec::new();

    for chan in all_channels {
        let mut sigs: Vec<&LoweredSyncOp> = match signals_by_chan.get(&chan) {
            Some(v) => v.clone(),
            None => Vec::new(),
        };
        sigs.sort_by_key(|s| s.op_id);
        let mut wts: Vec<&LoweredSyncOp> = match waits_by_chan.get(&chan) {
            Some(v) => v.clone(),
            None => Vec::new(),
        };
        wts.sort_by_key(|w| w.op_id);
        if sigs.is_empty() || wts.is_empty() {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "UNPAIRED_SEMAPHORE_OPERATION".to_string(),
                message: format!(
                    "Channel '{}' has {} signals vs {} waits",
                    chan,
                    sigs.len(),
                    wts.len()
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        let sem_cls = &sigs[0].sem_class;
        let max_cap = match arch.semaphores.get(sem_cls) {
            Some(sp) => sp.max_capacity,
            None => 1,
        };

        let s_pre = sigs.iter().filter(|s| s.phase == PhaseTag::Prologue).count();
        let s_loop = sigs
            .iter()
            .filter(|s| matches!(s.phase, PhaseTag::LoopBody(_)))
            .count();
        let s_epi = sigs.iter().filter(|s| s.phase == PhaseTag::Epilogue).count();
        let w_pre = wts.iter().filter(|w| w.phase == PhaseTag::Prologue).count();
        let w_loop = wts
            .iter()
            .filter(|w| matches!(w.phase, PhaseTag::LoopBody(_)))
            .count();
        let w_epi = wts.iter().filter(|w| w.phase == PhaseTag::Epilogue).count();

        if max_cap == 1 && sigs.len() != wts.len() {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "UNPAIRED_SEMAPHORE_OPERATION".to_string(),
                message: format!(
                    "Channel '{}' has {} signals vs {} waits",
                    chan,
                    sigs.len(),
                    wts.len()
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        if !kernel.loops.is_empty()
            && !chan.contains("empty")
            && (s_pre > 0 || w_epi > 0 || w_pre > 0 || s_epi > 0)
            && s_loop == w_loop
            && (s_pre + s_epi) != (w_pre + w_epi)
        {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "UNPAIRED_SEMAPHORE_OPERATION".to_string(),
                message: format!(
                    "Pipeline boundary imbalance on '{}': prologue+epilogue signals ({}) != waits ({})",
                    chan,
                    s_pre + s_epi,
                    w_pre + w_epi
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        if (sigs.len() as i64) > max_cap {
            if let Some(last_sig) = sigs.last() {
                if wts.iter().all(|w| w.op_id > last_sig.op_id) {
                    findings.push(Finding {
                        category: "sync".to_string(),
                        rule_id: "SEMAPHORE_CAPACITY_OVERFLOW".to_string(),
                        message: format!(
                            "Channel '{}' issues {} back-to-back signals exceeding capacity {}",
                            chan,
                            sigs.len(),
                            max_cap
                        ),
                        witness: BTreeMap::new(),
                    });
                }
            }
        }

        let same_phase_seq = sigs.len() == wts.len()
            && sigs
                .iter()
                .zip(wts.iter())
                .all(|(s_it, w_it)| s_it.phase == w_it.phase);
        let pairs: Vec<(&LoweredSyncOp, &LoweredSyncOp)> = if same_phase_seq {
            sigs.iter().copied().zip(wts.iter().copied()).collect()
        } else {
            let mut cross = Vec::new();
            for &s_item in &sigs {
                for &w_item in &wts {
                    cross.push((s_item, w_item));
                }
            }
            cross
        };

        for (s_op, w_op) in pairs {
            if arch.execution_model.requires_same_phase_guard_symmetry() && s_op.phase == w_op.phase
            {
                let mut guard_diverged = false;
                let res_g: Result<(), String> = (|| {
                    let mut ctx = SmtContext::new(contract)?;
                    let union_loops = merge_loop_indices(&s_op.active_loops, &w_op.active_loops);
                    ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                    let sg = ctx.lower_bool(&s_op.guard)?;
                    let wg = ctx.lower_bool(&w_op.guard)?;
                    let diff = format!("(not (= {} {}))", sg, wg);
                    match ctx.check_sat(
                        z3,
                        &[diff],
                        &["block_idx", "sub_block_idx", "step", "step_1"],
                    )? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive guard symmetry check on {}: {}",
                                chan, r
                            ));
                            guard_diverged = true;
                        }
                        SatOutcome::Sat(witness) => {
                            guard_diverged = true;
                            findings.push(Finding {
                                category: "sync".to_string(),
                                rule_id: "ASYMMETRIC_SIGNAL_WAIT_GUARD".to_string(),
                                message: format!(
                                    "Signal and wait guards diverge on channel '{}'",
                                    chan
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res_g {
                    unknowns.push(e);
                    continue;
                }
                if guard_diverged {
                    continue;
                }
            }

            let loop_carried_back_lag = if matches!(s_op.phase, PhaseTag::LoopBody(_))
                && s_op.phase == w_op.phase
                && s_op.op_id > w_op.op_id
                && (s_pre > 0 || sigs.len() > 1 || wts.len() > 1)
            {
                (s_pre as i64).max(1)
            } else {
                0
            };
            let cross_phase_peel_lag =
                if s_op.phase == PhaseTag::Prologue && matches!(w_op.phase, PhaseTag::LoopBody(_)) {
                    (s_pre as i64).max(1)
                } else {
                    0
                };
            let lag = s_op
                .step_lag
                .max(w_op.step_lag)
                .max(cross_phase_peel_lag)
                .max(loop_carried_back_lag);
            matched_unit_edges.push((s_op.src_unit.clone(), w_op.dst_unit.clone(), lag));
            if s_op.step_lag == 0 && w_op.step_lag == 0 && loop_carried_back_lag == 0 {
                if s_op.op_id < w_op.op_id || (s_pre == 0 && sigs.len() == 1 && wts.len() == 1) {
                    matched_event_edges.push((s_op.op_id, w_op.op_id));
                }
            }
        }
    }

    let mut events_by_unit: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for mop in &kernel.mem_ops {
        events_by_unit
            .entry(mop.unit.clone())
            .or_insert_with(Vec::new)
            .push(mop.op_id);
    }
    for sop in &kernel.sync_ops {
        match sop.kind {
            SyncKind::Signal => {
                events_by_unit
                    .entry(sop.src_unit.clone())
                    .or_insert_with(Vec::new)
                    .push(sop.op_id);
            }
            SyncKind::Wait => {
                events_by_unit
                    .entry(sop.dst_unit.clone())
                    .or_insert_with(Vec::new)
                    .push(sop.op_id);
            }
            SyncKind::Barrier => {
                events_by_unit
                    .entry(sop.src_unit.clone())
                    .or_insert_with(Vec::new)
                    .push(sop.op_id);
                events_by_unit
                    .entry(sop.dst_unit.clone())
                    .or_insert_with(Vec::new)
                    .push(sop.op_id);
                matched_unit_edges.push((sop.src_unit.clone(), sop.dst_unit.clone(), 0));
            }
            SyncKind::Dcci | SyncKind::ProxyFence => {}
        }
    }

    let mut ev_adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut all_ev_ids: BTreeSet<usize> = BTreeSet::new();
    for list in events_by_unit.values() {
        let mut ordered: Vec<usize> = list.clone();
        ordered.sort_unstable();
        ordered.dedup();
        for &eid in &ordered {
            all_ev_ids.insert(eid);
        }
        for idx in 0..ordered.len().saturating_sub(1) {
            ev_adj
                .entry(ordered[idx])
                .or_insert_with(BTreeSet::new)
                .insert(ordered[idx + 1]);
        }
    }
    for &(s_eid, w_eid) in &matched_event_edges {
        all_ev_ids.insert(s_eid);
        all_ev_ids.insert(w_eid);
        ev_adj
            .entry(s_eid)
            .or_insert_with(BTreeSet::new)
            .insert(w_eid);
    }

    let mut ev_graph = DiGraphMap::<usize, ()>::new();
    for &eid in &all_ev_ids {
        ev_graph.add_node(eid);
    }
    for (&src, dsts) in &ev_adj {
        for &dst in dsts {
            ev_graph.add_edge(src, dst, ());
        }
    }
    for scc in tarjan_scc(&ev_graph) {
        let is_cycle = scc.len() > 1 || (scc.len() == 1 && ev_graph.contains_edge(scc[0], scc[0]));
        if is_cycle {
            if let Some(&eid) = scc.iter().min() {
                findings.push(Finding {
                    category: "sync".to_string(),
                    rule_id: "SYNC_DEADLOCK_CYCLE".to_string(),
                    message: format!("Event-level happens-before cycle detected at op_id={}", eid),
                    witness: BTreeMap::new(),
                });
                break;
            }
        }
    }

    let mut ev_reach: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for &start_id in &all_ev_ids {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<usize> = match ev_adj.get(&start_id) {
            Some(s) => s.iter().copied().collect(),
            None => Vec::new(),
        };
        while let Some(cur) = stack.pop() {
            if seen.insert(cur) {
                if let Some(nexts) = ev_adj.get(&cur) {
                    for &nx in nexts {
                        if !seen.contains(&nx) {
                            stack.push(nx);
                        }
                    }
                }
            }
        }
        ev_reach.insert(start_id, seen);
    }

    let stage_mod = match kernel.loops.first() {
        Some(lp) => lp.stage_modulus.max(1),
        None => 1,
    };
    let mut active_units: Vec<String> = arch.units.clone();
    for u in &kernel.units_used {
        if !active_units.contains(u) {
            active_units.push(u.clone());
        }
    }
    for (su, du, _) in &matched_unit_edges {
        if !active_units.contains(su) {
            active_units.push(su.clone());
        }
        if !active_units.contains(du) {
            active_units.push(du.clone());
        }
    }
    let mut unit_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, u) in active_units.iter().enumerate() {
        unit_idx.insert(u.clone(), idx);
    }
    let n_units = active_units.len();
    let mut min_lag: Vec<Vec<Option<i64>>> = vec![vec![None; n_units]; n_units];
    for i in 0..n_units {
        min_lag[i][i] = Some(0);
    }
    for (su, du, lag) in &matched_unit_edges {
        if *lag >= 0 {
            if let (Some(&si), Some(&di)) = (unit_idx.get(su), unit_idx.get(du)) {
                min_lag[si][di] = Some(match min_lag[si][di] {
                    Some(cur) => cur.min(*lag),
                    None => *lag,
                });
            }
        }
    }
    for k in 0..n_units {
        for i in 0..n_units {
            if let Some(dik) = min_lag[i][k] {
                for j in 0..n_units {
                    if let Some(dkj) = min_lag[k][j] {
                        let cand = dik.saturating_add(dkj);
                        min_lag[i][j] = Some(match min_lag[i][j] {
                            Some(cur) => cur.min(cand),
                            None => cand,
                        });
                    }
                }
            }
        }
    }

    let mut coherence_lookup: BTreeMap<(String, String, String), String> = BTreeMap::new();
    for cr in &arch.coherence_rules {
        let (a, b) = if cr.unit_a <= cr.unit_b {
            (cr.unit_a.clone(), cr.unit_b.clone())
        } else {
            (cr.unit_b.clone(), cr.unit_a.clone())
        };
        coherence_lookup.insert((cr.space.clone(), a, b), cr.required_primitive.clone());
    }

    let mut barrier_ids_by_unit: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for sop in &kernel.sync_ops {
        if sop.kind == SyncKind::Barrier && sop.src_unit == sop.dst_unit {
            barrier_ids_by_unit
                .entry(sop.src_unit.clone())
                .or_insert_with(Vec::new)
                .push(sop.op_id);
        }
    }

    let mut seen_race_keys: BTreeSet<(String, String, String, String, String)> = BTreeSet::new();
    let mut checked_sync_sigs: BTreeSet<String> = BTreeSet::new();
    let footprints_provably_disjoint =
        |ctx: &SmtContext<'_>, lo1: &SymExpr, hi1: &SymExpr, lo2: &SymExpr, hi2: &SymExpr| -> bool {
            if let (Some((_, max_hi1)), Some((min_lo2, _))) =
                (ctx.infer_bounds(hi1), ctx.infer_bounds(lo2))
            {
                if max_hi1 <= min_lo2 {
                    return true;
                }
            }
            if let (Some((_, max_hi2)), Some((min_lo1, _))) =
                (ctx.infer_bounds(hi2), ctx.infer_bounds(lo1))
            {
                if max_hi2 <= min_lo1 {
                    return true;
                }
            }
            if let Some((diff_lo, _)) = ctx.infer_bounds(&cancel_affine_difference(lo2, hi1)) {
                if diff_lo >= 0 {
                    return true;
                }
            }
            if let Some((diff_lo, _)) = ctx.infer_bounds(&cancel_affine_difference(lo1, hi2)) {
                if diff_lo >= 0 {
                    return true;
                }
            }
            false
        };

    let mut sorted_sync_ids: Vec<usize> = kernel.sync_ops.iter().map(|s| s.op_id).collect();
    sorted_sync_ids.sort_unstable();
    sorted_sync_ids.dedup();
    let sync_fams = coalesce_mem_ops_by_epoch(&kernel.mem_ops, &sorted_sync_ids);

    for i in 0..sync_fams.len() {
        for j in i..sync_fams.len() {
            let f1 = &sync_fams[i];
            let f2 = &sync_fams[j];
            let e1 = f1.rep;
            let e2 = f2.rep;
            if e1.space != e2.space || e1.buffer != e2.buffer {
                continue;
            }
            if (e1.kind == MemKind::Read && e2.kind == MemKind::Read)
                || (e1.kind == MemKind::AtomicRmw && e2.kind == MemKind::AtomicRmw)
            {
                continue;
            }

            if contract.threads_per_block > 1
                && arch.sram_pools.contains_key(&e1.space)
                && e1.unit == e2.unit
                && arch.is_thread_parallel_unit(&e1.unit)
            {
                let has_bar = match barrier_ids_by_unit.get(&e1.unit) {
                    Some(bids) => bids.iter().any(|&bid| e1.op_id < bid && bid < e2.op_id),
                    None => false,
                };
                let mbar_ordered = i != j
                    && e1.active_loops.is_empty()
                    && e2.active_loops.is_empty()
                    && matched_event_edges.iter().any(|&(s_eid, w_eid)| {
                        (e1.op_id < s_eid && s_eid < w_eid && w_eid < e2.op_id)
                            || (e2.op_id < s_eid && s_eid < w_eid && w_eid < e1.op_id)
                    });
                let intra_key = (
                    "INTRA_CTA_SHARED_RACE".to_string(),
                    e1.unit.clone(),
                    e2.unit.clone(),
                    e1.space.clone(),
                    e1.buffer.clone(),
                );
                if !has_bar && !mbar_ordered && !seen_race_keys.contains(&intra_key) {
                    let res_intra: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        let union_loops = merge_loop_indices(&e1.active_loops, &e2.active_loops);
                        ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                        let tid_a = ctx.declare_var("tid_a");
                        let tid_b = ctx.declare_var("tid_b");
                        let max_tid = (contract.threads_per_block - 1).max(0);
                        ctx.set_var_bounds("tid_a", 0, max_tid);
                        ctx.set_var_bounds("tid_b", 0, max_tid);
                        ctx.assertions.push(format!("(>= {} 0)", tid_a));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid_a,
                            smt_int(contract.threads_per_block)
                        ));
                        ctx.assertions.push(format!("(>= {} 0)", tid_b));
                        ctx.assertions.push(format!(
                            "(< {} {})",
                            tid_b,
                            smt_int(contract.threads_per_block)
                        ));
                        ctx.assertions.push(format!("(not (= {} {}))", tid_a, tid_b));

                        let (raw_lo1, raw_hi1, uk_a) = f1.instantiate(&mut ctx, "ia");
                        let (raw_lo2, raw_hi2, uk_b) = f2.instantiate(&mut ctx, "ib");

                        let lot1_e = subst_sym(
                            &raw_lo1,
                            "tid",
                            &SymExpr::Var("tid_a".to_string()),
                        );
                        let hit1_e = subst_sym(
                            &raw_hi1,
                            "tid",
                            &SymExpr::Var("tid_a".to_string()),
                        );
                        let lot2_e = subst_sym(
                            &raw_lo2,
                            "tid",
                            &SymExpr::Var("tid_b".to_string()),
                        );
                        let hit2_e = subst_sym(
                            &raw_hi2,
                            "tid",
                            &SymExpr::Var("tid_b".to_string()),
                        );
                        if footprints_provably_disjoint(&ctx, &lot1_e, &hit1_e, &lot2_e, &hit2_e) {
                            return Ok(());
                        }
                        let intra_sig = format!(
                            "intra:{}:{:?}:{}:{:?}:{:?}:{}:{:?}",
                            i == j,
                            e1.kind,
                            f1.sig_repr(),
                            e1.guard,
                            e2.kind,
                            f2.sig_repr(),
                            e2.guard
                        );
                        if !checked_sync_sigs.insert(intra_sig) {
                            return Ok(());
                        }
                        let gt1 = ctx.lower_bool(&subst_bool(
                            &e1.guard,
                            "tid",
                            &SymExpr::Var("tid_a".to_string()),
                        ))?;
                        if gt1 == "false" {
                            return Ok(());
                        }
                        let gt2 = ctx.lower_bool(&subst_bool(
                            &e2.guard,
                            "tid",
                            &SymExpr::Var("tid_b".to_string()),
                        ))?;
                        if gt2 == "false" {
                            return Ok(());
                        }
                        let lot1 = ctx.lower_sym(&lot1_e)?;
                        let hit1 = ctx.lower_sym(&hit1_e)?;
                        let lot2 = ctx.lower_sym(&lot2_e)?;
                        let hit2 = ctx.lower_sym(&hit2_e)?;

                        let ov1 = format!("(< {} {})", lot1, hit2);
                        let ov2 = format!("(< {} {})", lot2, hit1);
                        let mut intra_conds = vec![gt1, gt2, ov1, ov2];
                        if i == j
                            && e1.kind == MemKind::Write
                            && e2.kind == MemKind::Write
                            && !f1.has_duplicate_static_op
                        {
                            let tid_a_s = ctx.declare_var("tid_a");
                            let tid_b_s = ctx.declare_var("tid_b");
                            let warp_w = arch.warp_threads.max(1);
                            let (qa, _) = ctx.decompose_euclid(&tid_a_s, "tid_a", warp_w)?;
                            let (qb, _) = ctx.decompose_euclid(&tid_b_s, "tid_b", warp_w)?;
                            match (uk_a, uk_b) {
                                (Some(ka), Some(kb)) => {
                                    intra_conds.push(format!(
                                        "(or (not (= {} {})) (not (= {} {})))",
                                        ka, kb, qa, qb
                                    ));
                                }
                                _ => {
                                    intra_conds.push(format!("(not (= {} {}))", qa, qb));
                                }
                            }
                        }
                        match ctx.check_sat(
                            z3,
                            &intra_conds,
                            &["block_idx", "tid_a", "tid_b", "step"],
                        )? {
                            SatOutcome::Unsat => {}
                            SatOutcome::Unknown(r) => {
                                seen_race_keys.insert(intra_key.clone());
                                unknowns.push(format!("Inconclusive intra-CTA shared race: {}", r));
                            }
                            SatOutcome::Sat(witness) => {
                                seen_race_keys.insert(intra_key.clone());
                                findings.push(Finding {
                                    category: "sync".to_string(),
                                    rule_id: "INTRA_CTA_SHARED_RACE".to_string(),
                                    message: format!(
                                        "Unbarred cross-thread {}/{} inside {} on {}:{}",
                                        e1.kind.as_str(),
                                        e2.kind.as_str(),
                                        e1.unit,
                                        e1.space,
                                        e1.buffer
                                    ),
                                    witness,
                                });
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = res_intra {
                        unknowns.push(e);
                    }
                }
            }

            if i == j {
                continue;
            }

            let e1_reaches_e2 = match ev_reach.get(&e1.op_id) {
                Some(s) => s.contains(&e2.op_id),
                None => false,
            };
            let e2_reaches_e1 = match ev_reach.get(&e2.op_id) {
                Some(s) => s.contains(&e1.op_id),
                None => false,
            };

            let vis_key = (
                "CROSS_UNIT_VISIBILITY_RACE".to_string(),
                e1.unit.clone(),
                e2.unit.clone(),
                e1.space.clone(),
                e1.buffer.clone(),
            );
            if e1.unit != e2.unit
                && !e1_reaches_e2
                && !e2_reaches_e1
                && !seen_race_keys.contains(&vis_key)
            {
                let res_vis: Result<(), String> = (|| {
                    let mut ctx = SmtContext::new(contract)?;
                    let union_loops = merge_loop_indices(&e1.active_loops, &e2.active_loops);
                    ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                    let tid_a = ctx.declare_var("tid_a");
                    let tid_b = ctx.declare_var("tid_b");
                    let max_tid = (contract.threads_per_block - 1).max(0);
                    ctx.set_var_bounds("tid_a", 0, max_tid);
                    ctx.set_var_bounds("tid_b", 0, max_tid);
                    ctx.assertions.push(format!("(>= {} 0)", tid_a));
                    ctx.assertions.push(format!(
                        "(< {} {})",
                        tid_a,
                        smt_int(contract.threads_per_block)
                    ));
                    ctx.assertions.push(format!("(>= {} 0)", tid_b));
                    ctx.assertions.push(format!(
                        "(< {} {})",
                        tid_b,
                        smt_int(contract.threads_per_block)
                    ));

                    let (raw_lo1, raw_hi1, _) = f1.instantiate(&mut ctx, "va");
                    let (raw_lo2, raw_hi2, _) = f2.instantiate(&mut ctx, "vb");

                    let lo1_e = subst_sym(
                        &raw_lo1,
                        "tid",
                        &SymExpr::Var("tid_a".to_string()),
                    );
                    let hi1_e = subst_sym(
                        &raw_hi1,
                        "tid",
                        &SymExpr::Var("tid_a".to_string()),
                    );
                    let lo2_e = subst_sym(
                        &raw_lo2,
                        "tid",
                        &SymExpr::Var("tid_b".to_string()),
                    );
                    let hi2_e = subst_sym(
                        &raw_hi2,
                        "tid",
                        &SymExpr::Var("tid_b".to_string()),
                    );
                    if footprints_provably_disjoint(&ctx, &lo1_e, &hi1_e, &lo2_e, &hi2_e) {
                        return Ok(());
                    }
                    let vis_sig = format!(
                        "vis:{}:{}:{}:{:?}:{}:{:?}",
                        e1.unit,
                        e2.unit,
                        f1.sig_repr(),
                        e1.guard,
                        f2.sig_repr(),
                        e2.guard
                    );
                    if !checked_sync_sigs.insert(vis_sig) {
                        return Ok(());
                    }
                    let g1 = ctx.lower_bool(&subst_bool(
                        &e1.guard,
                        "tid",
                        &SymExpr::Var("tid_a".to_string()),
                    ))?;
                    if g1 == "false" {
                        return Ok(());
                    }
                    let g2 = ctx.lower_bool(&subst_bool(
                        &e2.guard,
                        "tid",
                        &SymExpr::Var("tid_b".to_string()),
                    ))?;
                    if g2 == "false" {
                        return Ok(());
                    }
                    let lo1 = ctx.lower_sym(&lo1_e)?;
                    let hi1 = ctx.lower_sym(&hi1_e)?;
                    let lo2 = ctx.lower_sym(&lo2_e)?;
                    let hi2 = ctx.lower_sym(&hi2_e)?;

                    let ov1 = format!("(< {} {})", lo1, hi2);
                    let ov2 = format!("(< {} {})", lo2, hi1);
                    match ctx.check_sat(
                        z3,
                        &[g1, g2, ov1, ov2],
                        &["block_idx", "step", "step_1"],
                    )? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            seen_race_keys.insert(vis_key.clone());
                            unknowns.push(format!("Inconclusive cross-unit race check: {}", r));
                        }
                        SatOutcome::Sat(witness) => {
                            seen_race_keys.insert(vis_key.clone());
                            findings.push(Finding {
                                category: "sync".to_string(),
                                rule_id: "CROSS_UNIT_VISIBILITY_RACE".to_string(),
                                message: format!(
                                    "Uncovered cross-unit {}/{} between {} and {} on {}:{}",
                                    e1.kind.as_str(),
                                    e2.kind.as_str(),
                                    e1.unit,
                                    e2.unit,
                                    e1.space,
                                    e1.buffer
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res_vis {
                    unknowns.push(e);
                }
            }

            if e1.unit != e2.unit {
                let (ua, ub) = if e1.unit <= e2.unit {
                    (e1.unit.clone(), e2.unit.clone())
                } else {
                    (e2.unit.clone(), e1.unit.clone())
                };
                if let Some(req_prim) = coherence_lookup.get(&(e1.space.clone(), ua.clone(), ub.clone())) {
                    let has_loop_proxy_or_bar = kernel.sync_ops.iter().any(|s| {
                        (s.kind == SyncKind::ProxyFence
                            || (s.kind == SyncKind::Barrier && s.sem_class == "named_barrier"))
                            && !s.active_loops.is_empty()
                    });
                    let is_s2g_raw = arch.is_thread_parallel_unit(&e1.unit)
                        && e1.kind == MemKind::Write
                        && arch.is_async_dma_unit(&e2.unit)
                        && e2.kind == MemKind::Read;
                    let is_loop_war_proxy_hazard = req_prim == "proxy_fence"
                        && !e1.active_loops.is_empty()
                        && !e2.active_loops.is_empty()
                        && !has_loop_proxy_or_bar
                        && ((arch.is_thread_parallel_unit(&e1.unit)
                            && e1.kind == MemKind::Read
                            && arch.is_async_dma_unit(&e2.unit)
                            && e2.kind == MemKind::Write)
                            || (arch.is_thread_parallel_unit(&e2.unit)
                                && e2.kind == MemKind::Read
                                && arch.is_async_dma_unit(&e1.unit)
                                && e1.kind == MemKind::Write));
                    let requires_check = if req_prim == "proxy_fence" {
                        is_s2g_raw || is_loop_war_proxy_hazard
                    } else {
                        true
                    };
                    let covered = if !requires_check {
                        true
                    } else if req_prim == "dcci" {
                        e1.dcci_covered || e2.dcci_covered
                    } else if is_loop_war_proxy_hazard {
                        false
                    } else {
                        e2.proxy_fenced
                    };
                    let coh_key = (
                        "MISSING_DATAPATH_COHERENCE".to_string(),
                        ua,
                        ub,
                        e1.space.clone(),
                        e1.buffer.clone(),
                    );
                    if !covered && !seen_race_keys.contains(&coh_key) {
                        let res_coh: Result<(), String> = (|| {
                            let mut ctx = SmtContext::new(contract)?;
                            let union_loops =
                                merge_loop_indices(&e1.active_loops, &e2.active_loops);
                            ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                            let tid_a = ctx.declare_var("tid_a");
                            let tid_b = ctx.declare_var("tid_b");
                            let max_tid = (contract.threads_per_block - 1).max(0);
                            ctx.set_var_bounds("tid_a", 0, max_tid);
                            ctx.set_var_bounds("tid_b", 0, max_tid);
                            ctx.assertions.push(format!("(>= {} 0)", tid_a));
                            ctx.assertions.push(format!(
                                "(< {} {})",
                                tid_a,
                                smt_int(contract.threads_per_block)
                            ));
                            ctx.assertions.push(format!("(>= {} 0)", tid_b));
                            ctx.assertions.push(format!(
                                "(< {} {})",
                                tid_b,
                                smt_int(contract.threads_per_block)
                            ));

                            let (raw_lo1, raw_hi1, _) = f1.instantiate(&mut ctx, "ca");
                            let (raw_lo2, raw_hi2, _) = f2.instantiate(&mut ctx, "cb");

                            let mut lo1_e = subst_sym(
                                &raw_lo1,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            );
                            let mut hi1_e = subst_sym(
                                &raw_hi1,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            );
                            let mut lo2_e = subst_sym(
                                &raw_lo2,
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            );
                            let mut hi2_e = subst_sym(
                                &raw_hi2,
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            );
                            if req_prim == "dcci" && arch.dcache_line_bytes > 1 {
                                let line = arch.dcache_line_bytes;
                                if !arch.is_async_dma_unit(&e1.unit) {
                                    lo1_e = SymExpr::mul(
                                        SymExpr::FloorDiv(Box::new(lo1_e), line),
                                        SymExpr::Const(line),
                                    );
                                    hi1_e = SymExpr::AlignUp(Box::new(hi1_e), line);
                                }
                                if !arch.is_async_dma_unit(&e2.unit) {
                                    lo2_e = SymExpr::mul(
                                        SymExpr::FloorDiv(Box::new(lo2_e), line),
                                        SymExpr::Const(line),
                                    );
                                    hi2_e = SymExpr::AlignUp(Box::new(hi2_e), line);
                                }
                            }
                            if footprints_provably_disjoint(&ctx, &lo1_e, &hi1_e, &lo2_e, &hi2_e) {
                                return Ok(());
                            }
                            let coh_sig = format!(
                                "coh:{}:{}:{}:{}:{:?}:{}:{:?}",
                                req_prim,
                                e1.unit,
                                e2.unit,
                                f1.sig_repr(),
                                e1.guard,
                                f2.sig_repr(),
                                e2.guard
                            );
                            if !checked_sync_sigs.insert(coh_sig) {
                                return Ok(());
                            }
                            let g1 = ctx.lower_bool(&subst_bool(
                                &e1.guard,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            ))?;
                            if g1 == "false" {
                                return Ok(());
                            }
                            let g2 = ctx.lower_bool(&subst_bool(
                                &e2.guard,
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            ))?;
                            if g2 == "false" {
                                return Ok(());
                            }
                            let lo1 = ctx.lower_sym(&lo1_e)?;
                            let hi1 = ctx.lower_sym(&hi1_e)?;
                            let lo2 = ctx.lower_sym(&lo2_e)?;
                            let hi2 = ctx.lower_sym(&hi2_e)?;

                            let ov1 = format!("(< {} {})", lo1, hi2);
                            let ov2 = format!("(< {} {})", lo2, hi1);
                            match ctx.check_sat(z3, &[g1, g2, ov1, ov2], &["block_idx", "step"])? {
                                SatOutcome::Unsat => {}
                                SatOutcome::Unknown(r) => {
                                    unknowns.push(format!(
                                        "Inconclusive datapath coherence check: {}",
                                        r
                                    ));
                                }
                                SatOutcome::Sat(witness) => {
                                    seen_race_keys.insert(coh_key.clone());
                                    findings.push(Finding {
                                        category: "sync".to_string(),
                                        rule_id: "MISSING_DATAPATH_COHERENCE".to_string(),
                                        message: format!(
                                            "Missing '{}' coherence primitive between {} and {} on {}:{}",
                                            req_prim, e1.unit, e2.unit, e1.space, e1.buffer
                                        ),
                                        witness,
                                    });
                                }
                            }
                            Ok(())
                        })();
                        if let Err(e) = res_coh {
                            unknowns.push(e);
                        }
                    }
                }
            }

            if !kernel.loops.is_empty()
                && !e1.active_loops.is_empty()
                && !e2.active_loops.is_empty()
                && e1.space != "gm"
            {
                let outer_lp = &kernel.loops[0];
                let iv_name = &outer_lp.iv_name;
                for &(efam, lfam) in &[(f1, f2), (f2, f1)] {
                    let earlier = efam.rep;
                    let later = lfam.rep;
                    let wrap_key = (
                        "PIPELINE_WRAP_RACE".to_string(),
                        earlier.unit.clone(),
                        later.unit.clone(),
                        e1.space.clone(),
                        e1.buffer.clone(),
                    );
                    let wrap_ordered = match (unit_idx.get(&earlier.unit), unit_idx.get(&later.unit)) {
                        (Some(&ui), Some(&uj)) => match min_lag[ui][uj] {
                            Some(d_min) => d_min <= stage_mod,
                            None => false,
                        },
                        _ => false,
                    };
                    if !wrap_ordered && !seen_race_keys.contains(&wrap_key) {
                        let res_wrap: Result<(), String> = (|| {
                            let mut ctx = SmtContext::new(contract)?;
                            let union_loops =
                                merge_loop_indices(&earlier.active_loops, &later.active_loops);
                            ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                            let trip_s = ctx.lower_sym(&outer_lp.trip_count)?;
                            let iv_s = ctx.declare_var(iv_name);
                            ctx.assertions.push(format!(
                                "(< (+ {} {}) {})",
                                iv_s,
                                smt_int(stage_mod),
                                trip_s
                            ));
                            let tid_a = ctx.declare_var("tid_a");
                            let tid_b = ctx.declare_var("tid_b");
                            let max_tid = (contract.threads_per_block - 1).max(0);
                            ctx.set_var_bounds("tid_a", 0, max_tid);
                            ctx.set_var_bounds("tid_b", 0, max_tid);
                            ctx.assertions.push(format!("(>= {} 0)", tid_a));
                            ctx.assertions.push(format!(
                                "(< {} {})",
                                tid_a,
                                smt_int(contract.threads_per_block)
                            ));
                            ctx.assertions.push(format!("(>= {} 0)", tid_b));
                            ctx.assertions.push(format!(
                                "(< {} {})",
                                tid_b,
                                smt_int(contract.threads_per_block)
                            ));

                            let (raw_elo, raw_ehi, _) = efam.instantiate(&mut ctx, "wa");
                            let (raw_llo, raw_lhi, _) = lfam.instantiate(&mut ctx, "wb");

                            let step_plus_s = SymExpr::add(
                                SymExpr::Var(iv_name.clone()),
                                SymExpr::Const(stage_mod),
                            );
                            let eg = subst_bool(
                                &earlier.guard,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            );
                            let elo = subst_sym(
                                &raw_elo,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            );
                            let ehi = subst_sym(
                                &raw_ehi,
                                "tid",
                                &SymExpr::Var("tid_a".to_string()),
                            );
                            let lg = subst_bool(
                                &subst_bool(&later.guard, iv_name, &step_plus_s),
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            );
                            let llo = subst_sym(
                                &subst_sym(&raw_llo, iv_name, &step_plus_s),
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            );
                            let lhi = subst_sym(
                                &subst_sym(&raw_lhi, iv_name, &step_plus_s),
                                "tid",
                                &SymExpr::Var("tid_b".to_string()),
                            );

                            if footprints_provably_disjoint(&ctx, &elo, &ehi, &llo, &lhi) {
                                return Ok(());
                            }
                            let wrap_sig = format!(
                                "wrap:{}:{}:{}:{:?}:{}:{:?}:{}",
                                earlier.unit,
                                later.unit,
                                efam.sig_repr(),
                                earlier.guard,
                                lfam.sig_repr(),
                                later.guard,
                                stage_mod
                            );
                            if !checked_sync_sigs.insert(wrap_sig) {
                                return Ok(());
                            }
                            let eg_s = ctx.lower_bool(&eg)?;
                            let lg_s = ctx.lower_bool(&lg)?;
                            let elo_s = ctx.lower_sym(&elo)?;
                            let ehi_s = ctx.lower_sym(&ehi)?;
                            let llo_s = ctx.lower_sym(&llo)?;
                            let lhi_s = ctx.lower_sym(&lhi)?;

                            let ov1 = format!("(< {} {})", elo_s, lhi_s);
                            let ov2 = format!("(< {} {})", llo_s, ehi_s);
                            match ctx.check_sat(z3, &[eg_s, lg_s, ov1, ov2], &[iv_name.as_str()])?
                            {
                                SatOutcome::Unsat => {}
                                SatOutcome::Unknown(r) => {
                                    unknowns.push(format!(
                                        "Inconclusive pipeline wrap race check: {}",
                                        r
                                    ));
                                }
                                SatOutcome::Sat(witness) => {
                                    seen_race_keys.insert(wrap_key.clone());
                                    findings.push(Finding {
                                        category: "sync".to_string(),
                                        rule_id: "PIPELINE_WRAP_RACE".to_string(),
                                        message: format!(
                                            "Unordered cross-period buffer reuse {}@t -> {}@t+{} on {}:{}",
                                            earlier.unit,
                                            later.unit,
                                            stage_mod,
                                            e1.space,
                                            e1.buffer
                                        ),
                                        witness,
                                    });
                                }
                            }
                            Ok(())
                        })();
                        if let Err(e) = res_wrap {
                            unknowns.push(e);
                        }
                    }
                }
            }
        }
    }

    (findings, unknowns)
}
