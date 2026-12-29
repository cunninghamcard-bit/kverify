use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::Finding;
use kverify_ir::cfg::{LifecycleKind, MemKind, SyncKind};
use kverify_ir::expr::{
    cancel_affine_difference, parse_contract_expr, split_affine_base_and_const, subst_bool,
    subst_sym, BoolExpr, CmpOp, SymExpr,
};
use kverify_middle::model::{
    AnalyzedKernel, LoweredLifecycleOp, LoweredMemOp, LoweredSyncOp, PhaseTag,
};
use petgraph::algo::tarjan_scc;
use petgraph::graphmap::DiGraphMap;

use crate::smt::{BatchObligation, BatchOutcome, SatOutcome, SmtContext, Z3Process};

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
    fn instantiate(
        &self,
        ctx: &mut SmtContext<'_>,
        tag: &str,
    ) -> (SymExpr, SymExpr, Option<String>) {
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
        let uk = ctx.fresh_bounded_var(&format!("suk_{}", tag), 0, self.count - 1);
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
            BoolExpr,
            bool,
            bool,
            SymExpr,
            i64,
        ),
        Vec<(i64, &'a LoweredMemOp)>,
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
            mop.guard.clone(),
            mop.proxy_fenced,
            mop.dcci_covered,
            base_lo,
            span_b,
        );
        buckets.entry(key).or_default().push((c_off, mop));
    }

    for ((_, _, _, _, _, _, _, _, _, base_lo, span_b), mut items) in buckets {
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
            while end < unique.len() && unique[end].0.saturating_sub(unique[end - 1].0) == stride {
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
            let ctx = SmtContext::new(contract)?;
            let bdim_e = parse_contract_expr(&contract.block_dim_expr)?;
            let viol = BoolExpr::cmp(CmpOp::Gt, bdim_e, SymExpr::Const(arch.physical_cores));
            match ctx.check_single(z3, &BoolExpr::Lit(true), &viol, &[])? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive global barrier residency check: {}",
                        r
                    ));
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
                        let max_tid = (contract.threads_per_block - 1).max(0);
                        ctx.declare_bounded_var("tid_a", 0, max_tid);
                        ctx.declare_bounded_var("tid_b", 0, max_tid);
                        let g1 = subst_bool(&d1.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                        let g2 = subst_bool(&d2.guard, "tid", &SymExpr::Var("tid_b".to_string()));
                        let warp_w = arch.warp_threads.max(1);
                        let cond = if d1.block_id == d2.block_id {
                            BoolExpr::Lit(true)
                        } else {
                            BoolExpr::cmp(
                                CmpOp::Ne,
                                SymExpr::FloorDiv(
                                    Box::new(SymExpr::Var("tid_a".to_string())),
                                    warp_w,
                                ),
                                SymExpr::FloorDiv(
                                    Box::new(SymExpr::Var("tid_b".to_string())),
                                    warp_w,
                                ),
                            )
                        };
                        match ctx.check_single(
                            z3,
                            &BoolExpr::and(g1, g2),
                            &cond,
                            &["tid_a", "tid_b"],
                        )? {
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
                        || (!st_op.active_loops.is_empty() && ww.active_loops == st_op.active_loops)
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
                            let mut skip_all = BoolExpr::Lit(true);
                            let mut covered_count = 0usize;
                            for c in &after_commits {
                                let mut zero_disj = BoolExpr::Lit(false);
                                let mut any_lp = false;
                                for &lp_i in &c.active_loops {
                                    if !ew.active_loops.contains(&lp_i) {
                                        if let Some(lp) = kernel.loops.get(lp_i) {
                                            any_lp = true;
                                            zero_disj = BoolExpr::or(
                                                zero_disj,
                                                BoolExpr::cmp(
                                                    CmpOp::Le,
                                                    lp.trip_count.clone(),
                                                    SymExpr::Const(0),
                                                ),
                                            );
                                        }
                                    }
                                }
                                if any_lp {
                                    covered_count += 1;
                                    skip_all = BoolExpr::and(skip_all, zero_disj);
                                }
                            }
                            if covered_count != after_commits.len() {
                                return Ok(false);
                            }
                            if let SatOutcome::Sat(witness) =
                                ctx.check_single(z3, &ew.guard, &skip_all, &["block_idx", "tid"])?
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
                let max_tid = (contract.threads_per_block - 1).max(0);
                ctx.declare_bounded_var("tid_a", 0, max_tid);
                ctx.declare_bounded_var("tid_b", 0, max_tid);
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Var("tid_a".to_string()),
                    SymExpr::Var("tid_b".to_string()),
                ));
                let ga = subst_bool(&bi.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                let gb = subst_bool(&bi.guard, "tid", &SymExpr::Var("tid_b".to_string()));
                let slot_eq = match &bi.slot_index {
                    Some(si) => {
                        let sa = subst_sym(si, "tid", &SymExpr::Var("tid_a".to_string()));
                        let sb = subst_sym(si, "tid", &SymExpr::Var("tid_b".to_string()));
                        BoolExpr::cmp(CmpOp::Eq, sa, sb)
                    }
                    None => BoolExpr::Lit(true),
                };
                if let SatOutcome::Sat(witness) =
                    ctx.check_single(z3, &BoolExpr::and(ga, gb), &slot_eq, &["tid_a", "tid_b"])?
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
                message: "Cluster barrier wait precedes initial cluster barrier arrival"
                    .to_string(),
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
                .or_default()
                .push(sop);
        } else if sop.kind == SyncKind::Wait {
            waits_by_chan
                .entry(sop.channel.clone())
                .or_default()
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

        let s_pre = sigs
            .iter()
            .filter(|s| s.phase == PhaseTag::Prologue)
            .count();
        let s_loop = sigs
            .iter()
            .filter(|s| matches!(s.phase, PhaseTag::LoopBody(_)))
            .count();
        let s_epi = sigs
            .iter()
            .filter(|s| s.phase == PhaseTag::Epilogue)
            .count();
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

        let mut ordered_uncond: Vec<(usize, i64)> = Vec::new();
        for s_item in &sigs {
            if s_item.guard == BoolExpr::Lit(true) {
                ordered_uncond.push((s_item.op_id, 1));
            }
        }
        for w_item in &wts {
            if w_item.guard == BoolExpr::Lit(true) {
                ordered_uncond.push((w_item.op_id, -1));
            }
        }
        ordered_uncond.sort_by_key(|(oid, delta)| (*oid, -*delta));
        let mut running_cnt = 0i64;
        let mut peak_static_cnt = 0i64;
        for (_, delta) in &ordered_uncond {
            running_cnt += *delta;
            if running_cnt < 0 {
                running_cnt = 0;
            }
            if running_cnt > peak_static_cnt {
                peak_static_cnt = running_cnt;
            }
        }
        if peak_static_cnt > max_cap {
            findings.push(Finding {
                category: "sync".to_string(),
                rule_id: "SEMAPHORE_CAPACITY_OVERFLOW".to_string(),
                message: format!(
                    "Channel '{}' reaches {} concurrent in-flight signals exceeding capacity {}",
                    chan, peak_static_cnt, max_cap
                ),
                witness: BTreeMap::new(),
            });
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
                if z3.record_transcript || s_op.guard != w_op.guard {
                    let mut guard_diverged = false;
                    let res_g: Result<(), String> = (|| {
                        let mut ctx = SmtContext::new(contract)?;
                        let union_loops =
                            merge_loop_indices(&s_op.active_loops, &w_op.active_loops);
                        ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                        let diff = BoolExpr::Xor(
                            Box::new(s_op.guard.clone()),
                            Box::new(w_op.guard.clone()),
                        );
                        match ctx.check_single(
                            z3,
                            &BoolExpr::Lit(true),
                            &diff,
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
            let cross_phase_peel_lag = if s_op.phase == PhaseTag::Prologue
                && matches!(w_op.phase, PhaseTag::LoopBody(_))
            {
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
            .or_default()
            .push(mop.op_id);
    }
    for sop in &kernel.sync_ops {
        match sop.kind {
            SyncKind::Signal => {
                events_by_unit
                    .entry(sop.src_unit.clone())
                    .or_default()
                    .push(sop.op_id);
            }
            SyncKind::Wait => {
                events_by_unit
                    .entry(sop.dst_unit.clone())
                    .or_default()
                    .push(sop.op_id);
            }
            SyncKind::Barrier => {
                events_by_unit
                    .entry(sop.src_unit.clone())
                    .or_default()
                    .push(sop.op_id);
                events_by_unit
                    .entry(sop.dst_unit.clone())
                    .or_default()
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
                .or_default()
                .insert(ordered[idx + 1]);
        }
    }
    for &(s_eid, w_eid) in &matched_event_edges {
        all_ev_ids.insert(s_eid);
        all_ev_ids.insert(w_eid);
        ev_adj.entry(s_eid).or_default().insert(w_eid);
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

    let active_tp_units = arch
        .thread_parallel_units
        .iter()
        .filter(|u| kernel.units_used.contains(*u))
        .count();
    let mut reported_cap_channels: BTreeSet<String> = BTreeSet::new();
    for f in &findings {
        if f.rule_id == "SEMAPHORE_CAPACITY_OVERFLOW" {
            for k in signals_by_chan.keys() {
                if f.message.contains(&format!("'{}'", k)) {
                    reported_cap_channels.insert(k.clone());
                }
            }
        }
    }
    for (chan, raw_sigs) in &signals_by_chan {
        if reported_cap_channels.contains(chan) {
            continue;
        }
        let Some(raw_wts) = waits_by_chan.get(chan) else {
            continue;
        };
        if raw_sigs.is_empty() || raw_wts.is_empty() {
            continue;
        }
        let sem_cls = &raw_sigs[0].sem_class;
        let max_cap = match arch.semaphores.get(sem_cls) {
            Some(sp) => sp.max_capacity,
            None => 1,
        };
        let s_pre_uncond = raw_sigs
            .iter()
            .filter(|s| s.phase == PhaseTag::Prologue && s.guard == BoolExpr::Lit(true))
            .count() as i64;
        let w_pre_all = raw_wts
            .iter()
            .filter(|w| w.phase == PhaseTag::Prologue)
            .count() as i64;
        let pre_inflight = (s_pre_uncond - w_pre_all).max(0);

        for (lp_idx, lp) in kernel.loops.iter().enumerate() {
            if reported_cap_channels.contains(chan) {
                break;
            }
            let cand_loop_sigs: Vec<&LoweredSyncOp> = raw_sigs
                .iter()
                .copied()
                .filter(|s| s.active_loops.contains(&lp_idx))
                .collect();
            if cand_loop_sigs.is_empty() {
                continue;
            }
            let mut u_sigs: Vec<&LoweredSyncOp> = Vec::new();
            for s in cand_loop_sigs {
                if s.guard == BoolExpr::Lit(true) {
                    u_sigs.push(s);
                    continue;
                }
                let saved_tr = z3.record_transcript;
                z3.record_transcript = false;
                let every_trip_on_cta0 = (|| -> Result<bool, String> {
                    let mut c0 = SmtContext::new(contract)?;
                    c0.bind_exec_domain(arch, kernel, &s.active_loops)?;
                    c0.add_constraint(BoolExpr::cmp(
                        CmpOp::Eq,
                        SymExpr::Var("block_idx".to_string()),
                        SymExpr::Const(0),
                    ));
                    c0.add_constraint(BoolExpr::cmp(
                        CmpOp::Eq,
                        SymExpr::Var("tid".to_string()),
                        SymExpr::Const(0),
                    ));
                    c0.add_constraint(BoolExpr::cmp(
                        CmpOp::Eq,
                        SymExpr::Var("sub_block_idx".to_string()),
                        SymExpr::Const(0),
                    ));
                    if contract.has_nd_grid() {
                        for ax in ["ctaid_x", "ctaid_y", "ctaid_z"] {
                            c0.add_constraint(BoolExpr::cmp(
                                CmpOp::Eq,
                                SymExpr::Var(ax.to_string()),
                                SymExpr::Const(0),
                            ));
                        }
                    }
                    let can_exec = c0.check_single(z3, &BoolExpr::Lit(true), &s.guard, &[])?;
                    if !matches!(can_exec, SatOutcome::Sat(_)) {
                        return Ok(false);
                    }
                    let can_skip = c0.check_single(
                        z3,
                        &BoolExpr::Lit(true),
                        &BoolExpr::not(s.guard.clone()),
                        &[],
                    )?;
                    Ok(matches!(can_skip, SatOutcome::Unsat))
                })();
                z3.record_transcript = saved_tr;
                if matches!(every_trip_on_cta0, Ok(true)) {
                    u_sigs.push(s);
                }
            }
            if u_sigs.is_empty() {
                continue;
            }
            let l_wts: Vec<&LoweredSyncOp> = raw_wts
                .iter()
                .copied()
                .filter(|w| w.active_loops.contains(&lp_idx))
                .collect();
            let rate = u_sigs.len() as i64;
            let w_rate = l_wts.len() as i64;

            let net_unbounded_per_trip = if rate > w_rate {
                Some(rate - w_rate)
            } else if max_cap > 1 {
                let mut worst_rev_lag: Option<i64> = Some(0);
                let mut any_missing_backpressure = false;
                for s_op in &u_sigs {
                    let has_prior_wait_on_us = kernel.sync_ops.iter().any(|x| {
                        x.kind == SyncKind::Wait
                            && x.dst_unit == s_op.src_unit
                            && x.active_loops.contains(&lp_idx)
                            && x.op_id < s_op.op_id
                    });
                    let mut best_for_sig: Option<i64> = None;
                    for w_op in &l_wts {
                        let same_iter_hb = match ev_reach.get(&w_op.op_id) {
                            Some(r) => r.contains(&s_op.op_id),
                            None => false,
                        };
                        let cand_lag: Option<i64> = if same_iter_hb {
                            Some(0)
                        } else if w_op.dst_unit == s_op.src_unit {
                            Some(if w_op.op_id < s_op.op_id { 0 } else { 1 })
                        } else if arch.is_thread_parallel_unit(&w_op.dst_unit)
                            && arch.is_async_dma_unit(&s_op.src_unit)
                            && active_tp_units <= 1
                        {
                            Some(if w_op.op_id < s_op.op_id { 0 } else { 1 })
                        } else {
                            match (unit_idx.get(&w_op.dst_unit), unit_idx.get(&s_op.src_unit)) {
                                (Some(&wi), Some(&si)) => match min_lag[wi][si] {
                                    Some(d) => {
                                        if has_prior_wait_on_us {
                                            Some(d.max(1))
                                        } else {
                                            Some(d.saturating_add(1))
                                        }
                                    }
                                    None => None,
                                },
                                _ => None,
                            }
                        };
                        if let Some(cl) = cand_lag {
                            best_for_sig = Some(match best_for_sig {
                                Some(cur) => cur.min(cl),
                                None => cl,
                            });
                        }
                    }
                    match best_for_sig {
                        Some(bl) => {
                            if let Some(cur_w) = worst_rev_lag {
                                worst_rev_lag = Some(cur_w.max(bl));
                            }
                        }
                        None => {
                            any_missing_backpressure = true;
                            worst_rev_lag = None;
                        }
                    }
                }
                if any_missing_backpressure {
                    Some(rate)
                } else if let Some(max_l) = worst_rev_lag {
                    let steady_peak = pre_inflight.saturating_add(rate.saturating_mul(max_l));
                    if steady_peak > max_cap {
                        Some(rate)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(step_growth) = net_unbounded_per_trip {
                let res_cap: Result<(), String> = (|| {
                    let mut ctx = SmtContext::new(contract)?;
                    ctx.bind_exec_domain(arch, kernel, &[lp_idx])?;
                    let total_inflight = SymExpr::add(
                        SymExpr::Const(pre_inflight),
                        SymExpr::mul(SymExpr::Const(step_growth), lp.trip_count.clone()),
                    );
                    let viol = BoolExpr::cmp(CmpOp::Gt, total_inflight, SymExpr::Const(max_cap));
                    let wvars = vec![
                        "block_idx".to_string(),
                        "sub_block_idx".to_string(),
                        lp.iv_name.clone(),
                    ];
                    let wref: Vec<&str> = wvars.iter().map(|s| s.as_str()).collect();
                    match ctx.check_single(z3, &BoolExpr::Lit(true), &viol, &wref)? {
                        SatOutcome::Unsat => {}
                        SatOutcome::Unknown(r) => {
                            unknowns.push(format!(
                                "Inconclusive cross-iteration semaphore capacity check on {}: {}",
                                chan, r
                            ));
                        }
                        SatOutcome::Sat(witness) => {
                            reported_cap_channels.insert(chan.clone());
                            findings.push(Finding {
                                category: "sync".to_string(),
                                rule_id: "SEMAPHORE_CAPACITY_OVERFLOW".to_string(),
                                message: format!(
                                    "Channel '{}' accumulates unthrottled cross-iteration signals exceeding capacity {}",
                                    chan, max_cap
                                ),
                                witness,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res_cap {
                    unknowns.push(e);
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
                .or_default()
                .push(sop.op_id);
        }
    }

    let has_loop_proxy_or_bar = kernel.sync_ops.iter().any(|s| {
        (s.kind == SyncKind::ProxyFence
            || (s.kind == SyncKind::Barrier && s.sem_class == "named_barrier"))
            && !s.active_loops.is_empty()
    });

    let mut sorted_sync_ids: Vec<usize> = kernel.sync_ops.iter().map(|s| s.op_id).collect();
    sorted_sync_ids.sort_unstable();
    sorted_sync_ids.dedup();
    let sync_fams = coalesce_mem_ops_by_epoch(&kernel.mem_ops, &sorted_sync_ids);

    type RaceKey = (String, String, String, String, String);
    let mut intra_groups: BTreeMap<(RaceKey, Vec<usize>), Vec<(usize, usize)>> = BTreeMap::new();
    let mut vis_groups: BTreeMap<(RaceKey, Vec<usize>), Vec<(usize, usize)>> = BTreeMap::new();
    let mut coh_groups: BTreeMap<(RaceKey, String, Vec<usize>), Vec<(usize, usize)>> =
        BTreeMap::new();
    let mut wrap_groups: BTreeMap<(RaceKey, Vec<usize>), Vec<(usize, usize)>> = BTreeMap::new();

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
            let union_loops = merge_loop_indices(&e1.active_loops, &e2.active_loops);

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
                if !has_bar && !mbar_ordered {
                    let intra_key = (
                        "INTRA_CTA_SHARED_RACE".to_string(),
                        e1.unit.clone(),
                        e2.unit.clone(),
                        e1.space.clone(),
                        e1.buffer.clone(),
                    );
                    intra_groups
                        .entry((intra_key, union_loops.clone()))
                        .or_default()
                        .push((i, j));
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

            if e1.unit != e2.unit && !e1_reaches_e2 && !e2_reaches_e1 {
                let vis_key = (
                    "CROSS_UNIT_VISIBILITY_RACE".to_string(),
                    e1.unit.clone(),
                    e2.unit.clone(),
                    e1.space.clone(),
                    e1.buffer.clone(),
                );
                vis_groups
                    .entry((vis_key, union_loops.clone()))
                    .or_default()
                    .push((i, j));
            }

            if e1.unit != e2.unit {
                let (ua, ub) = if e1.unit <= e2.unit {
                    (e1.unit.clone(), e2.unit.clone())
                } else {
                    (e2.unit.clone(), e1.unit.clone())
                };
                if let Some(req_prim) =
                    coherence_lookup.get(&(e1.space.clone(), ua.clone(), ub.clone()))
                {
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
                    if !covered {
                        let coh_key = (
                            "MISSING_DATAPATH_COHERENCE".to_string(),
                            ua,
                            ub,
                            e1.space.clone(),
                            e1.buffer.clone(),
                        );
                        coh_groups
                            .entry((coh_key, req_prim.clone(), union_loops.clone()))
                            .or_default()
                            .push((i, j));
                    }
                }
            }

            if !kernel.loops.is_empty()
                && !e1.active_loops.is_empty()
                && !e2.active_loops.is_empty()
                && e1.space != "gm"
            {
                for &(ei, li) in &[(i, j), (j, i)] {
                    let earlier = sync_fams[ei].rep;
                    let later = sync_fams[li].rep;
                    let wrap_ordered =
                        match (unit_idx.get(&earlier.unit), unit_idx.get(&later.unit)) {
                            (Some(&ui), Some(&uj)) => match min_lag[ui][uj] {
                                Some(d_min) => d_min <= stage_mod,
                                None => false,
                            },
                            _ => false,
                        };
                    if !wrap_ordered {
                        let wrap_key = (
                            "PIPELINE_WRAP_RACE".to_string(),
                            earlier.unit.clone(),
                            later.unit.clone(),
                            e1.space.clone(),
                            e1.buffer.clone(),
                        );
                        wrap_groups
                            .entry((wrap_key, union_loops.clone()))
                            .or_default()
                            .push((ei, li));
                    }
                }
            }
        }
    }

    let mut seen_race_keys: BTreeSet<RaceKey> = BTreeSet::new();
    let mut checked_sync_sigs: BTreeSet<String> = BTreeSet::new();
    let max_tid = (contract.threads_per_block - 1).max(0);
    let warp_w = arch.warp_threads.max(1);

    for ((intra_key, union_loops), pairs) in intra_groups {
        if seen_race_keys.contains(&intra_key) {
            continue;
        }
        let res_intra: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &union_loops)?;
            ctx.declare_bounded_var("tid_a", 0, max_tid);
            ctx.declare_bounded_var("tid_b", 0, max_tid);
            ctx.add_constraint(BoolExpr::cmp(
                CmpOp::Ne,
                SymExpr::Var("tid_a".to_string()),
                SymExpr::Var("tid_b".to_string()),
            ));
            let wvars = vec![
                "block_idx".to_string(),
                "tid_a".to_string(),
                "tid_b".to_string(),
                "step".to_string(),
            ];
            let mut batch = Vec::new();
            for (i, j) in pairs {
                let f1 = &sync_fams[i];
                let f2 = &sync_fams[j];
                let e1 = f1.rep;
                let e2 = f2.rep;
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
                    continue;
                }
                let (raw_lo1, raw_hi1, uk_a) = f1.instantiate(&mut ctx, "ia");
                let (raw_lo2, raw_hi2, uk_b) = f2.instantiate(&mut ctx, "ib");
                let lot1 = subst_sym(&raw_lo1, "tid", &SymExpr::Var("tid_a".to_string()));
                let hit1 = subst_sym(&raw_hi1, "tid", &SymExpr::Var("tid_a".to_string()));
                let lot2 = subst_sym(&raw_lo2, "tid", &SymExpr::Var("tid_b".to_string()));
                let hit2 = subst_sym(&raw_hi2, "tid", &SymExpr::Var("tid_b".to_string()));
                if !z3.record_transcript
                    && ctx.footprints_provably_disjoint(&lot1, &hit1, &lot2, &hit2)
                {
                    continue;
                }
                let gt1 = subst_bool(&e1.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                let gt2 = subst_bool(&e2.guard, "tid", &SymExpr::Var("tid_b".to_string()));
                let mut viol = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lot1, hit2),
                    BoolExpr::cmp(CmpOp::Lt, lot2, hit1),
                );
                if i == j
                    && e1.kind == MemKind::Write
                    && e2.kind == MemKind::Write
                    && !f1.has_duplicate_static_op
                {
                    let diff_warp = BoolExpr::cmp(
                        CmpOp::Ne,
                        SymExpr::FloorDiv(Box::new(SymExpr::Var("tid_a".to_string())), warp_w),
                        SymExpr::FloorDiv(Box::new(SymExpr::Var("tid_b".to_string())), warp_w),
                    );
                    let extra = match (uk_a, uk_b) {
                        (Some(ka), Some(kb)) => BoolExpr::or(
                            BoolExpr::cmp(CmpOp::Ne, SymExpr::Var(ka), SymExpr::Var(kb)),
                            diff_warp,
                        ),
                        _ => diff_warp,
                    };
                    viol = BoolExpr::and(viol, extra);
                }
                batch.push(BatchObligation {
                    guard: BoolExpr::and(gt1, gt2),
                    violation: viol,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (e1, e2),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    seen_race_keys.insert(intra_key);
                    unknowns.push(format!("Inconclusive intra-CTA shared race: {}", r));
                }
                BatchOutcome::Hit {
                    meta: (e1, e2),
                    witness,
                    ..
                } => {
                    seen_race_keys.insert(intra_key);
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

    for ((vis_key, union_loops), pairs) in vis_groups {
        if seen_race_keys.contains(&vis_key) {
            continue;
        }
        let res_vis: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &union_loops)?;
            ctx.declare_bounded_var("tid_a", 0, max_tid);
            ctx.declare_bounded_var("tid_b", 0, max_tid);
            let wvars = vec![
                "block_idx".to_string(),
                "step".to_string(),
                "step_1".to_string(),
            ];
            let mut batch = Vec::new();
            for (i, j) in pairs {
                let f1 = &sync_fams[i];
                let f2 = &sync_fams[j];
                let e1 = f1.rep;
                let e2 = f2.rep;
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
                    continue;
                }
                let (raw_lo1, raw_hi1, _) = f1.instantiate(&mut ctx, "va");
                let (raw_lo2, raw_hi2, _) = f2.instantiate(&mut ctx, "vb");
                let lo1 = subst_sym(&raw_lo1, "tid", &SymExpr::Var("tid_a".to_string()));
                let hi1 = subst_sym(&raw_hi1, "tid", &SymExpr::Var("tid_a".to_string()));
                let lo2 = subst_sym(&raw_lo2, "tid", &SymExpr::Var("tid_b".to_string()));
                let hi2 = subst_sym(&raw_hi2, "tid", &SymExpr::Var("tid_b".to_string()));
                if !z3.record_transcript && ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2)
                {
                    continue;
                }
                let g1 = subst_bool(&e1.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                let g2 = subst_bool(&e2.guard, "tid", &SymExpr::Var("tid_b".to_string()));
                let overlap = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lo1, hi2),
                    BoolExpr::cmp(CmpOp::Lt, lo2, hi1),
                );
                batch.push(BatchObligation {
                    guard: BoolExpr::and(g1, g2),
                    violation: overlap,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (e1, e2),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    seen_race_keys.insert(vis_key);
                    unknowns.push(format!("Inconclusive cross-unit race check: {}", r));
                }
                BatchOutcome::Hit {
                    meta: (e1, e2),
                    witness,
                    ..
                } => {
                    seen_race_keys.insert(vis_key);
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

    for ((coh_key, req_prim, union_loops), pairs) in coh_groups {
        if seen_race_keys.contains(&coh_key) {
            continue;
        }
        let res_coh: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &union_loops)?;
            ctx.declare_bounded_var("tid_a", 0, max_tid);
            ctx.declare_bounded_var("tid_b", 0, max_tid);
            let wvars = vec!["block_idx".to_string(), "step".to_string()];
            let mut batch = Vec::new();
            for (i, j) in pairs {
                let f1 = &sync_fams[i];
                let f2 = &sync_fams[j];
                let e1 = f1.rep;
                let e2 = f2.rep;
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
                    continue;
                }
                let (raw_lo1, raw_hi1, _) = f1.instantiate(&mut ctx, "ca");
                let (raw_lo2, raw_hi2, _) = f2.instantiate(&mut ctx, "cb");
                let mut lo1 = subst_sym(&raw_lo1, "tid", &SymExpr::Var("tid_a".to_string()));
                let mut hi1 = subst_sym(&raw_hi1, "tid", &SymExpr::Var("tid_a".to_string()));
                let mut lo2 = subst_sym(&raw_lo2, "tid", &SymExpr::Var("tid_b".to_string()));
                let mut hi2 = subst_sym(&raw_hi2, "tid", &SymExpr::Var("tid_b".to_string()));
                if req_prim == "dcci" && arch.dcache_line_bytes > 1 {
                    let line = arch.dcache_line_bytes;
                    if !arch.is_async_dma_unit(&e1.unit) {
                        lo1 = SymExpr::mul(
                            SymExpr::FloorDiv(Box::new(lo1), line),
                            SymExpr::Const(line),
                        );
                        hi1 = SymExpr::AlignUp(Box::new(hi1), line);
                    }
                    if !arch.is_async_dma_unit(&e2.unit) {
                        lo2 = SymExpr::mul(
                            SymExpr::FloorDiv(Box::new(lo2), line),
                            SymExpr::Const(line),
                        );
                        hi2 = SymExpr::AlignUp(Box::new(hi2), line);
                    }
                }
                if !z3.record_transcript && ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2)
                {
                    continue;
                }
                let g1 = subst_bool(&e1.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                let g2 = subst_bool(&e2.guard, "tid", &SymExpr::Var("tid_b".to_string()));
                let overlap = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lo1, hi2),
                    BoolExpr::cmp(CmpOp::Lt, lo2, hi1),
                );
                batch.push(BatchObligation {
                    guard: BoolExpr::and(g1, g2),
                    violation: overlap,
                    witness_vars: wvars.clone(),
                    probe_exprs: Vec::new(),
                    meta: (e1, e2),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive datapath coherence check: {}", r));
                }
                BatchOutcome::Hit {
                    meta: (e1, e2),
                    witness,
                    ..
                } => {
                    seen_race_keys.insert(coh_key);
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

    if let Some(outer_lp) = kernel.loops.first() {
        let iv_name = &outer_lp.iv_name;
        for ((wrap_key, union_loops), pairs) in wrap_groups {
            if seen_race_keys.contains(&wrap_key) {
                continue;
            }
            let res_wrap: Result<(), String> = (|| {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &union_loops)?;
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Lt,
                    SymExpr::add(SymExpr::Var(iv_name.clone()), SymExpr::Const(stage_mod)),
                    outer_lp.trip_count.clone(),
                ));
                ctx.declare_bounded_var("tid_a", 0, max_tid);
                ctx.declare_bounded_var("tid_b", 0, max_tid);
                let step_plus_s =
                    SymExpr::add(SymExpr::Var(iv_name.clone()), SymExpr::Const(stage_mod));
                let wvars = vec![iv_name.clone()];
                let mut batch = Vec::new();
                for (ei, li) in pairs {
                    let efam = &sync_fams[ei];
                    let lfam = &sync_fams[li];
                    let earlier = efam.rep;
                    let later = lfam.rep;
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
                        continue;
                    }
                    let (raw_elo, raw_ehi, _) = efam.instantiate(&mut ctx, "wa");
                    let (raw_llo, raw_lhi, _) = lfam.instantiate(&mut ctx, "wb");
                    let eg = subst_bool(&earlier.guard, "tid", &SymExpr::Var("tid_a".to_string()));
                    let elo = subst_sym(&raw_elo, "tid", &SymExpr::Var("tid_a".to_string()));
                    let ehi = subst_sym(&raw_ehi, "tid", &SymExpr::Var("tid_a".to_string()));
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
                    if !z3.record_transcript
                        && ctx.footprints_provably_disjoint(&elo, &ehi, &llo, &lhi)
                    {
                        continue;
                    }
                    let overlap = BoolExpr::and(
                        BoolExpr::cmp(CmpOp::Lt, elo, lhi),
                        BoolExpr::cmp(CmpOp::Lt, llo, ehi),
                    );
                    batch.push(BatchObligation {
                        guard: BoolExpr::and(eg, lg),
                        violation: overlap,
                        witness_vars: wvars.clone(),
                        probe_exprs: Vec::new(),
                        meta: (earlier, later),
                    });
                }
                match ctx.check_batch(z3, batch)? {
                    BatchOutcome::AllUnsat => {}
                    BatchOutcome::Unknown(r) => {
                        unknowns.push(format!("Inconclusive pipeline wrap race check: {}", r));
                    }
                    BatchOutcome::Hit {
                        meta: (earlier, later),
                        witness,
                        ..
                    } => {
                        seen_race_keys.insert(wrap_key);
                        findings.push(Finding {
                            category: "sync".to_string(),
                            rule_id: "PIPELINE_WRAP_RACE".to_string(),
                            message: format!(
                                "Unordered cross-period buffer reuse {}@t -> {}@t+{} on {}:{}",
                                earlier.unit, later.unit, stage_mod, earlier.space, earlier.buffer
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

    (findings, unknowns)
}
