use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use crate::smt::{
    format_assertions_certificate, make_isolated_z3_context_with_budget, specialize_sat,
    BatchObligation, BatchOutcome, SatOutcome, SmtContext, Z3Process,
};
use kverify_core::arch::{HardwareSpec, SemaphoreProtocol};
use kverify_core::contract::{KernelContract, RacePolicy};
use kverify_core::report::{Finding, IrOpLocation};
use kverify_ir::cfg::{LifecycleKind, MemKind, SyncKind};
use kverify_ir::expr::eval_const_bool;
use kverify_ir::expr::{
    cancel_affine_difference, collect_bool_vars, collect_sym_vars, parse_contract_expr,
    split_affine_base_and_const, subst_bool, subst_sym, BoolExpr, CmpOp, SymExpr,
};
use kverify_middle::model::{
    AnalyzedKernel, LoweredLifecycleOp, LoweredMemOp, LoweredSyncOp, PhaseTag,
};
use petgraph::graphmap::DiGraphMap;
use z3::ast::{Ast, Bool, Int};
use z3::{SatResult, Solver};

fn sync_op_loc(kernel: &AnalyzedKernel, op_id: usize, role: &str) -> Vec<IrOpLocation> {
    match kernel.locations.op_sites.get(&op_id) {
        Some(sr) => vec![sr.into_location(role)],
        None => Vec::new(),
    }
}

fn sync_pair_locs(
    kernel: &AnalyzedKernel,
    op_a: usize,
    role_a: &str,
    op_b: usize,
    role_b: &str,
) -> Vec<IrOpLocation> {
    if op_a == op_b {
        return sync_op_loc(kernel, op_a, "primary");
    }
    let mut out = Vec::new();
    if let Some(sa) = kernel.locations.op_sites.get(&op_a) {
        out.push(sa.into_location(role_a));
    }
    if let Some(sb) = kernel.locations.op_sites.get(&op_b) {
        out.push(sb.into_location(role_b));
    }
    out
}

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
    sync_positions: &[usize],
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
        let epoch = sync_positions.partition_point(|&pos| pos < mop.seq_order);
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

struct AccessInstance<'a> {
    side: &'a str,
    tid: SymExpr,
    loops: &'a [usize],
    coordinates: Vec<(&'a str, SymExpr)>,
}

impl<'a> AccessInstance<'a> {
    fn bind(
        ctx: &mut SmtContext<'_>,
        kernel: &'a AnalyzedKernel,
        loops: &'a [usize],
        side: &'a str,
        max_tid: i64,
        witness: &mut Vec<String>,
    ) -> Self {
        let tid = ctx.declare_bounded_var(&format!("__kv_tid_{side}"), 0, max_tid);
        witness.push(tid.clone());
        let mut instance = Self {
            side,
            tid: SymExpr::Var(tid),
            loops,
            coordinates: Vec::new(),
        };
        for &id in loops {
            let lp = &kernel.loops[id];
            let trip = instance.sym(&lp.trip_count);
            let name = ctx.declare_var(&format!("__kv_iv_{side}_{}", lp.iv_name));
            if let Some((_, upper)) = ctx.infer_bounds(&trip) {
                ctx.set_var_bounds_i128(&name, 0, (upper - 1).max(0));
            }
            witness.push(name.clone());
            let iv = SymExpr::Var(name);
            ctx.add_constraint(BoolExpr::cmp(CmpOp::Ge, iv.clone(), SymExpr::Const(0)));
            ctx.add_constraint(BoolExpr::cmp(CmpOp::Lt, iv.clone(), trip));
            instance.coordinates.push((&lp.iv_name, iv));
        }
        instance
    }

    fn sym(&self, expr: &SymExpr) -> SymExpr {
        let folded = self
            .coordinates
            .iter()
            .fold(subst_sym(expr, "tid", &self.tid), |value, (name, iv)| {
                subst_sym(&value, name, iv)
            });
        crate::smt::suffix_opaque_vars_sym(&folded, &format!("@thr_{}", self.side))
    }

    fn guard(&self, guard: &BoolExpr) -> BoolExpr {
        let folded = self
            .coordinates
            .iter()
            .fold(subst_bool(guard, "tid", &self.tid), |value, (name, iv)| {
                subst_bool(&value, name, iv)
            });
        crate::smt::suffix_opaque_vars_bool(&folded, &format!("@thr_{}", self.side))
    }

    fn barrier_count(
        &self,
        position: usize,
        barrier: &LoweredSyncOp,
        trips: &[SymExpr],
    ) -> SymExpr {
        let mut count = SymExpr::Const(i64::from(barrier.seq_order < position));
        let mut inner_count = SymExpr::Const(1);
        for (depth, &id) in barrier.active_loops.iter().enumerate().rev() {
            if self.loops.get(depth) == Some(&id) {
                count = SymExpr::add(
                    SymExpr::mul(self.coordinates[depth].1.clone(), inner_count.clone()),
                    count,
                );
            } else {
                count = SymExpr::mul(count, trips[depth].clone());
            }
            inner_count = SymExpr::mul(inner_count, trips[depth].clone());
        }
        count
    }

    fn earlier_iteration(&self, other: &Self) -> BoolExpr {
        let mut before = BoolExpr::Lit(false);
        let mut equal = BoolExpr::Lit(true);
        for (depth, (left, right)) in self.loops.iter().zip(other.loops).enumerate() {
            if left != right {
                break;
            }
            let a = self.coordinates[depth].1.clone();
            let b = other.coordinates[depth].1.clone();
            let earlier = BoolExpr::cmp(CmpOp::Lt, a.clone(), b.clone());
            before = BoolExpr::or(before, BoolExpr::and(equal.clone(), earlier));
            equal = BoolExpr::and(equal, BoolExpr::cmp(CmpOp::Eq, a, b));
        }
        before
    }
}

pub(crate) fn independent_loop_writes(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> BTreeSet<usize> {
    let mut independent = BTreeSet::new();
    for w in &kernel.mem_ops {
        if w.space != "gm" || w.kind != MemKind::Write || w.active_loops.is_empty() {
            continue;
        }
        let mut proven = false;
        for r in kernel.mem_ops.iter().filter(|r| {
            r.buffer == w.buffer
                && r.space == "gm"
                && r.kind == MemKind::Read
                && r.active_loops.iter().any(|id| w.active_loops.contains(id))
        }) {
            let mut check = || -> Result<SatOutcome, String> {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &[])?;
                let mut variables = Vec::new();
                let a = AccessInstance::bind(
                    &mut ctx,
                    kernel,
                    &w.active_loops,
                    "store",
                    contract.threads_per_block - 1,
                    &mut variables,
                );
                let b = AccessInstance::bind(
                    &mut ctx,
                    kernel,
                    &r.active_loops,
                    "load",
                    contract.threads_per_block - 1,
                    &mut variables,
                );
                let path = BoolExpr::and(
                    a.earlier_iteration(&b),
                    BoolExpr::and(a.guard(&w.guard), b.guard(&r.guard)),
                );
                let overlap = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, a.sym(&w.logical_lo), b.sym(&r.logical_hi)),
                    BoolExpr::cmp(CmpOp::Lt, b.sym(&r.logical_lo), a.sym(&w.logical_hi)),
                );
                z3.probe(|z| ctx.check_single(z, &path, &overlap, &[]))
            };
            proven = matches!(check(), Ok(SatOutcome::Unsat));
            if !proven {
                break;
            }
        }
        if proven {
            independent.insert(w.op_id);
        }
    }
    independent
}

fn same_barrier_epoch(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    barriers: &[&LoweredSyncOp],
    conditional: &BTreeSet<usize>,
    a: (&AccessInstance<'_>, &LoweredMemOp),
    b: (&AccessInstance<'_>, &LoweredMemOp),
) -> (BoolExpr, bool) {
    let mut same = BoolExpr::Lit(true);
    let mut complete = true;
    for &barrier in barriers {
        if barrier.src_unit != a.1.unit {
            continue;
        }
        let mut vars = BTreeSet::new();
        let guard = if conditional.contains(&barrier.op_id) {
            collect_bool_vars(&barrier.guard, &mut vars);
            barrier.guard.clone()
        } else {
            BoolExpr::Lit(true)
        };
        let mut trips = Vec::new();
        for &id in &barrier.active_loops {
            let trip = &kernel.loops[id].trip_count;
            collect_sym_vars(trip, &mut vars);
            trips.push(SymExpr::Ite {
                cond: Box::new(BoolExpr::cmp(CmpOp::Gt, trip.clone(), SymExpr::Const(0))),
                then_val: Box::new(trip.clone()),
                else_val: Box::new(SymExpr::Const(0)),
            });
        }
        let ca = a.0.barrier_count(a.1.seq_order, barrier, &trips);
        let cb = b.0.barrier_count(b.1.seq_order, barrier, &trips);
        if ca == cb {
            continue;
        }
        if (barrier.mode_id != 0 && barrier.mode_id != contract.threads_per_block)
            || vars.contains("tid")
            || kernel.loops.iter().any(|lp| vars.contains(&lp.iv_name))
        {
            complete = false;
            continue;
        }
        same = BoolExpr::and(
            same,
            BoolExpr::or(BoolExpr::not(guard), BoolExpr::cmp(CmpOp::Eq, ca, cb)),
        );
        if same == BoolExpr::Lit(false) {
            break;
        }
    }
    (same, complete)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AccessOrder {
    DistinctThreads,
    SameIteration,
    LaterIteration,
}

fn copy_unordered(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    (a, first): (&AccessInstance<'_>, &LoweredMemOp),
    (b, last): (&AccessInstance<'_>, &LoweredMemOp),
    order: AccessOrder,
    source_copy: bool,
) -> (BoolExpr, bool) {
    let same_thread = BoolExpr::cmp(CmpOp::Eq, a.tid.clone(), b.tid.clone());
    let mut commits = SymExpr::Const(0);
    let mut done = BoolExpr::Lit(!source_copy);
    let mut visible = BoolExpr::Lit(false);
    let mut complete = true;
    let mut visit = |s: &LoweredSyncOp, instance: &AccessInstance<'_>| {
        let mut g = instance.guard(&s.guard);
        g = subst_bool(
            &g,
            match &instance.tid {
                SymExpr::Var(t) => t,
                _ => return,
            },
            &a.tid,
        );
        if s.kind == SyncKind::Barrier
            && s.src_unit == s.dst_unit
            && (s.src_unit == first.unit || s.src_unit == last.unit)
            && (s.mode_id == 0 || s.mode_id == contract.threads_per_block)
        {
            let mut vars = BTreeSet::new();
            collect_bool_vars(&s.guard, &mut vars);
            if !vars.contains("tid") {
                visible = BoolExpr::or(visible.clone(), BoolExpr::and(done.clone(), g));
            } else {
                complete = false
            }
        } else if s.src_unit == first.unit {
            match s.kind {
                SyncKind::AsyncCommit => {
                    commits = SymExpr::add(
                        commits.clone(),
                        SymExpr::Ite {
                            cond: Box::new(g),
                            then_val: Box::new(SymExpr::Const(1)),
                            else_val: Box::new(SymExpr::Const(0)),
                        },
                    );
                }
                SyncKind::AsyncWaitAll => done = BoolExpr::or(done.clone(), g),
                SyncKind::AsyncWait if s.mode_id == 0 || first.kind == MemKind::Read => {
                    let enough =
                        BoolExpr::cmp(CmpOp::Gt, commits.clone(), SymExpr::Const(s.step_lag));
                    done = BoolExpr::or(done.clone(), BoolExpr::and(g, enough));
                }
                _ => (),
            }
        }
    };
    if order == AccessOrder::LaterIteration {
        if a.loops != b.loops || a.loops.len() != 1 {
            return (BoolExpr::Lit(true), false);
        }
        for s in &kernel.sync_ops {
            if s.seq_order > first.seq_order && s.active_loops == a.loops {
                visit(s, a)
            }
        }
        for s in &kernel.sync_ops {
            if s.seq_order < last.seq_order && s.active_loops == b.loops {
                visit(s, b)
            }
        }
    } else {
        for s in &kernel.sync_ops {
            if first.seq_order < s.seq_order && s.seq_order < last.seq_order {
                if s.active_loops == a.loops {
                    visit(s, a)
                } else if s.active_loops == b.loops {
                    visit(s, b)
                }
            }
        }
    }
    let ordered = BoolExpr::or(visible, BoolExpr::and(same_thread, done));
    (BoolExpr::not(ordered), complete)
}

fn fold_const_bool_tree(expr: &BoolExpr) -> BoolExpr {
    if let Some(v) = eval_const_bool(expr) {
        return BoolExpr::Lit(v);
    }
    match expr {
        BoolExpr::Lit(_)
        | BoolExpr::Var(_)
        | BoolExpr::UnknownPred(_)
        | BoolExpr::Cmp { .. }
        | BoolExpr::FpCmp { .. } => expr.clone(),
        BoolExpr::Not(inner) => BoolExpr::not(fold_const_bool_tree(inner)),
        BoolExpr::And(a, b) => BoolExpr::and(fold_const_bool_tree(a), fold_const_bool_tree(b)),
        BoolExpr::Or(a, b) => BoolExpr::or(fold_const_bool_tree(a), fold_const_bool_tree(b)),
        BoolExpr::Xor(a, b) => {
            let fa = fold_const_bool_tree(a);
            let fb = fold_const_bool_tree(b);
            match (&fa, &fb) {
                (BoolExpr::Lit(x), BoolExpr::Lit(y)) => BoolExpr::Lit(x != y),
                (BoolExpr::Lit(false), _) => fb,
                (_, BoolExpr::Lit(false)) => fa,
                (BoolExpr::Lit(true), _) => BoolExpr::not(fb),
                (_, BoolExpr::Lit(true)) => BoolExpr::not(fa),
                _ => BoolExpr::Xor(Box::new(fa), Box::new(fb)),
            }
        }
    }
}

fn project_tid_zero_bool(expr: &BoolExpr) -> BoolExpr {
    fold_const_bool_tree(&subst_bool(expr, "tid", &SymExpr::Const(0)))
}

fn is_unique_cta_leader_guard(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    active_loops: &[usize],
    guard: &BoolExpr,
    z3: &mut Z3Process,
) -> bool {
    if contract.threads_per_block <= 1 {
        return false;
    }
    let projected = project_tid_zero_bool(guard);
    if projected == *guard {
        return false;
    }
    let check_res: Result<bool, String> = (|| {
        let mut ctx = SmtContext::new(contract)?;
        ctx.bind_exec_domain(arch, kernel, active_loops)?;
        let non_leader = BoolExpr::cmp(CmpOp::Ge, SymExpr::v("tid"), SymExpr::Const(1));
        match z3.probe(|z| ctx.check_single(z, guard, &non_leader, &[]))? {
            SatOutcome::Unsat => Ok(true),
            SatOutcome::Sat(_) | SatOutcome::Unknown(_) => Ok(false),
        }
    })();
    matches!(check_res, Ok(true))
}

fn guards_equivalent_in_domain(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    active_loops: &[usize],
    ga: &BoolExpr,
    gb: &BoolExpr,
    z3: &mut Z3Process,
) -> bool {
    if ga == gb {
        return true;
    }
    let check_res: Result<bool, String> = (|| {
        let mut ctx = SmtContext::new(contract)?;
        ctx.bind_exec_domain(arch, kernel, active_loops)?;
        let diff = BoolExpr::Xor(Box::new(ga.clone()), Box::new(gb.clone()));
        match z3.probe(|z| ctx.check_single(z, &BoolExpr::Lit(true), &diff, &[]))? {
            SatOutcome::Unsat => Ok(true),
            SatOutcome::Sat(_) | SatOutcome::Unknown(_) => Ok(false),
        }
    })();
    matches!(check_res, Ok(true))
}

fn eff_mem_guard_ref<'a>(
    cta_mem_guards: &'a BTreeMap<usize, BoolExpr>,
    m: &'a LoweredMemOp,
) -> &'a BoolExpr {
    match cta_mem_guards.get(&m.op_id) {
        Some(pg) => pg,
        None => &m.guard,
    }
}

pub fn verify_synchronization(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings: Vec<Finding> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();

    if kernel.has_unresolved_peer_sync {
        unknowns.push(
            "Single-half MIX kernel contains unresolved cross-core peer synchronization"
                .to_string(),
        );
    }

    let uses_mbarrier_phase_tx = arch
        .semaphores
        .values()
        .any(|s| s.protocol == SemaphoreProtocol::MbarrierPhaseTx);
    let mut cta_sync_guards: BTreeMap<usize, BoolExpr> = BTreeMap::new();
    let mut cta_lifecycle_guards: BTreeMap<usize, BoolExpr> = BTreeMap::new();
    let mut cta_mem_guards: BTreeMap<usize, BoolExpr> = BTreeMap::new();
    if uses_mbarrier_phase_tx {
        for sop in &kernel.sync_ops {
            if sop.kind == SyncKind::Signal
                && arch
                    .semaphores
                    .get(&sop.sem_class)
                    .is_some_and(|s| s.protocol == SemaphoreProtocol::MbarrierPhaseTx)
                && is_unique_cta_leader_guard(
                    kernel,
                    contract,
                    arch,
                    &sop.active_loops,
                    &sop.guard,
                    z3,
                )
            {
                cta_sync_guards.insert(sop.op_id, project_tid_zero_bool(&sop.guard));
            }
        }
        for lop in &kernel.lifecycle_ops {
            if matches!(
                lop.kind,
                LifecycleKind::BarrierExpectTx | LifecycleKind::BarrierCompleteTx
            ) && is_unique_cta_leader_guard(
                kernel,
                contract,
                arch,
                &lop.active_loops,
                &lop.guard,
                z3,
            ) {
                cta_lifecycle_guards.insert(lop.op_id, project_tid_zero_bool(&lop.guard));
            }
        }
        for mop in &kernel.mem_ops {
            if arch.is_async_dma_unit(&mop.unit)
                && is_unique_cta_leader_guard(
                    kernel,
                    contract,
                    arch,
                    &mop.active_loops,
                    &mop.guard,
                    z3,
                )
            {
                cta_mem_guards.insert(mop.op_id, project_tid_zero_bool(&mop.guard));
            }
        }
    }
    let mut has_unbound_tma_tensor = false;
    if uses_mbarrier_phase_tx {
        let mut phases: BTreeMap<_, Vec<&LoweredLifecycleOp>> = BTreeMap::new();
        for op in &kernel.lifecycle_ops {
            if matches!(
                op.kind,
                LifecycleKind::TmaTensorRead | LifecycleKind::TmaTensorWrite
            ) {
                let has_box = contract.tensors.get(&op.target).is_some_and(|t| {
                    t.tma_descriptor
                        .as_ref()
                        .is_some_and(|td| td.computed_box_bytes().is_ok())
                        || t.tma_box_bytes_expr.is_some()
                });
                if !has_box {
                    has_unbound_tma_tensor = true;
                    unknowns.push(format!("Missing transaction size for {}", op.target));
                }
                if op.mode_id == 0 {
                    if has_box {
                        let reach_tmap = SmtContext::new(contract).and_then(|mut ctx| {
                            ctx.bind_exec_domain(arch, kernel, &op.active_loops)?;
                            let coords = execution_coordinates(contract);
                            ctx.check_single(z3, &BoolExpr::Lit(true), &op.guard, &coords)
                        });
                        match reach_tmap {
                            Ok(SatOutcome::Unsat) => {}
                            Ok(SatOutcome::Sat(witness)) => {
                                findings.push(
                                    Finding::violation(
                                        "sync",
                                        "MISSING_DATAPATH_COHERENCE",
                                        format!(
                                            "Device tensormap modification lacks fence.proxy.tensormap before TMA transfer on '{}'",
                                            op.target
                                        ),
                                        witness,
                                    )
                                    .with_locations(sync_op_loc(kernel, op.op_id, "primary")),
                                );
                            }
                            Ok(SatOutcome::Unknown(e)) | Err(e) => unknowns.push(e),
                        }
                    } else {
                        unknowns.push(
                            "Unproved async proxy fence visibility before tensor copy".into(),
                        );
                    }
                }
            }
            if !matches!(
                op.kind,
                LifecycleKind::BarrierExpectTx | LifecycleKind::BarrierCompleteTx
            ) {
                continue;
            }
            let preceding = kernel
                .sync_ops
                .iter()
                .filter(|w| {
                    w.kind == SyncKind::Wait
                        && w.channel == op.target
                        && w.active_loops == op.active_loops
                        && w.slot_index == op.slot_index
                        && w.seq_order < op.seq_order
                })
                .map(|w| w.seq_order)
                .max();
            phases
                .entry((&op.target, &op.active_loops, &op.slot_index, preceding))
                .or_default()
                .push(op);
        }
        for ((channel, _, slot, _), events) in phases {
            let first = events[0];
            let first_cta_g = match cta_lifecycle_guards.get(&first.op_id) {
                Some(pg) => pg,
                None => &first.guard,
            };
            let last_seq = events
                .iter()
                .map(|e| e.seq_order)
                .max()
                .expect("nonempty transaction phase");
            let wait = kernel
                .sync_ops
                .iter()
                .filter(|w| {
                    w.kind == SyncKind::Wait
                        && &w.channel == channel
                        && w.active_loops == first.active_loops
                        && &w.slot_index == slot
                        && w.seq_order > last_seq
                })
                .min_by_key(|w| w.seq_order);
            let wait_matches = wait.is_some_and(|w| {
                w.guard == BoolExpr::Lit(true)
                    || guards_equivalent_in_domain(
                        kernel,
                        contract,
                        arch,
                        &first.active_loops,
                        first_cta_g,
                        &w.guard,
                        z3,
                    )
            });
            let events_uniform = events.iter().all(|e| {
                let eg = match cta_lifecycle_guards.get(&e.op_id) {
                    Some(pg) => pg,
                    None => &e.guard,
                };
                eg == first_cta_g && e.active_loops == first.active_loops && e.byte_len.is_some()
            });
            if !wait_matches
                || !events_uniform
                || !events
                    .iter()
                    .any(|e| e.kind == LifecycleKind::BarrierExpectTx)
            {
                unknowns.push(format!(
                    "Unresolved transaction phase on {channel} at event {}",
                    first.op_id
                ));
                continue;
            }
            let total = |kind| {
                events
                    .iter()
                    .filter(|e| e.kind == kind)
                    .filter_map(|e| e.byte_len.clone())
                    .fold(SymExpr::Const(0), SymExpr::add)
            };
            let mismatch = BoolExpr::cmp(
                CmpOp::Ne,
                total(LifecycleKind::BarrierExpectTx),
                total(LifecycleKind::BarrierCompleteTx),
            );
            let res = SmtContext::new(contract).and_then(|mut ctx| {
                ctx.bind_exec_domain(arch, kernel, &first.active_loops)?;
                ctx.check_single(z3, &first.guard, &mismatch, &["block_idx", "tid"])
            });
            match res {
                Ok(SatOutcome::Unsat) => (),
                Ok(SatOutcome::Sat(witness)) => {
                    let mut locs = sync_op_loc(kernel, first.op_id, "primary");
                    let mut seen_ops = BTreeSet::new();
                    seen_ops.insert(first.op_id);
                    for ev in &events {
                        if seen_ops.insert(ev.op_id) {
                            let role = match ev.kind {
                                LifecycleKind::BarrierExpectTx => "expect_tx",
                                LifecycleKind::BarrierCompleteTx => "complete_tx",
                                _ => "related",
                            };
                            locs.extend(sync_op_loc(kernel, ev.op_id, role));
                        }
                    }
                    findings.push(
                        Finding::violation(
                            "sync",
                            "BARRIER_PHASE_IMBALANCE",
                            format!(
                                "Expected and completed transaction byte totals differ on {channel} at event {}",
                                first.op_id
                            ),
                            witness,
                        )
                        .with_locations(locs),
                    );
                }
                Ok(SatOutcome::Unknown(e)) | Err(e) => unknowns.push(e),
            }
        }
    }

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
                    findings.push(
                        Finding::violation(
                            "sync",
                            "GLOBAL_BARRIER_RESIDENCY_DEADLOCK",
                            format!(
                                "Global barrier block_dim can exceed single-wave physical_cores ({})",
                                arch.physical_cores
                            ),
                            witness,
                        )
                        .with_contract_fields(vec!["block_dim_expr".to_string()]),
                    );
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

    let mut lifetime_queries = Vec::new();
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
                LifecycleKind::PoolAsyncWrite | LifecycleKind::PoolEngineWrite => {
                    async_writes.push(lop)
                }
                LifecycleKind::PoolWaitRead => wait_reads.push(lop),
                LifecycleKind::PoolWaitWrite => wait_writes.push(lop),
                _ => {}
            }
        }
        let uses = async_reads
            .iter()
            .chain(&async_writes)
            .map(|u| (u.op_id, &u.active_loops, &u.guard))
            .chain(
                kernel
                    .mem_ops
                    .iter()
                    .filter(|m| m.space == pool.name)
                    .map(|m| (m.op_id, &m.active_loops, &m.guard)),
            );
        for (id, loops, guard) in uses {
            let mut missing = guard.clone();
            for a in allocs.iter().filter(|a| a.op_id < id) {
                if !loops.starts_with(&a.active_loops) {
                    unknowns.push(format!("Unresolved allocation iteration for {}", pool.name));
                    missing = BoolExpr::Lit(false);
                    break;
                }
                missing = BoolExpr::and(missing, BoolExpr::not(a.guard.clone()));
            }
            lifetime_queries.push((
                loops,
                missing,
                format!("Pool {} used before allocation at {id}", pool.name),
                sync_op_loc(kernel, id, "primary"),
            ));
        }
        if allocs.is_empty() {
            continue;
        }
        for a in &allocs {
            let mut missing = a.guard.clone();
            for d in deallocs.iter().filter(|d| d.op_id > a.op_id) {
                if !a.active_loops.starts_with(&d.active_loops) {
                    unknowns.push(format!("Unresolved release iteration for {}", pool.name));
                    missing = BoolExpr::Lit(false);
                    break;
                }
                missing = BoolExpr::and(missing, BoolExpr::not(d.guard.clone()));
            }
            lifetime_queries.push((
                &a.active_loops,
                missing,
                format!("Pool {} allocation {} lacks release", pool.name, a.op_id),
                sync_op_loc(kernel, a.op_id, "primary"),
            ));
        }
        if deallocs.is_empty() {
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
                        ctx.declare_bounded_var("__kv_tid_a", 0, max_tid);
                        ctx.declare_bounded_var("__kv_tid_b", 0, max_tid);
                        let g1 =
                            subst_bool(&d1.guard, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                        let g2 =
                            subst_bool(&d2.guard, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                        let warp_w = arch.warp_threads.max(1);
                        let cond = if d1.block_id == d2.block_id {
                            BoolExpr::Lit(true)
                        } else {
                            BoolExpr::cmp(
                                CmpOp::Ne,
                                SymExpr::FloorDiv(
                                    Box::new(SymExpr::Var("__kv_tid_a".to_string())),
                                    warp_w,
                                ),
                                SymExpr::FloorDiv(
                                    Box::new(SymExpr::Var("__kv_tid_b".to_string())),
                                    warp_w,
                                ),
                            )
                        };
                        match ctx.check_single(
                            z3,
                            &BoolExpr::and(g1, g2),
                            &cond,
                            &["__kv_tid_a", "__kv_tid_b"],
                        )? {
                            SatOutcome::Sat(witness) => {
                                findings.push(
                                    Finding::violation(
                                        "sync",
                                        "POOL_LIFETIME_VIOLATION",
                                        format!(
                                            "Dynamic on-chip pool '{}' deallocated multiple times",
                                            pool.name
                                        ),
                                        witness,
                                    )
                                    .with_locations(
                                        sync_pair_locs(
                                            kernel,
                                            d1.op_id,
                                            "conflicting",
                                            d2.op_id,
                                            "conflicting",
                                        ),
                                    ),
                                );
                                Ok(true)
                            }
                            SatOutcome::Unsat => Ok(false),
                            SatOutcome::Unknown(r) => Err(format!(
                                "Inconclusive multi-dealloc pool lifetime check on '{}': {}",
                                pool.name, r
                            )),
                        }
                    })();
                    match res_md {
                        Ok(true) => {
                            reported_multi_dealloc = true;
                            break;
                        }
                        Ok(false) => {}
                        Err(e) => unknowns.push(e),
                    }
                }
            }
        }

        let first_release = deallocs
            .iter()
            .map(|d| d.op_id)
            .min()
            .map_or(usize::MAX, |v| v);
        for (ops, waits) in [(&async_reads, &wait_reads), (&async_writes, &wait_writes)] {
            for op in ops
                .iter()
                .filter(|o| o.kind != LifecycleKind::PoolEngineWrite)
            {
                for d in &deallocs {
                    if d.op_id <= op.op_id || !op.active_loops.starts_with(&d.active_loops) {
                        unknowns.push(format!(
                            "Unresolved pool use/release order {} {}",
                            op.op_id, d.op_id
                        ));
                        continue;
                    }
                    let mut missing = BoolExpr::and(op.guard.clone(), d.guard.clone());
                    for w in waits
                        .iter()
                        .filter(|w| w.op_id > op.op_id && w.op_id < d.op_id)
                    {
                        if !op.active_loops.starts_with(&w.active_loops) {
                            unknowns.push(format!("Unresolved wait iteration {}", w.op_id));
                            missing = BoolExpr::Lit(false);
                            break;
                        }
                        missing = BoolExpr::and(missing, BoolExpr::not(w.guard.clone()));
                    }
                    lifetime_queries.push((
                        &op.active_loops,
                        missing,
                        format!(
                            "Pool {} {:?} {} lacks completion wait before release {}",
                            pool.name, op.kind, op.op_id, d.op_id
                        ),
                        sync_pair_locs(kernel, op.op_id, "producer", d.op_id, "consumer"),
                    ));
                }
            }
        }

        let engine_writes: Vec<&LoweredLifecycleOp> = async_writes
            .iter()
            .copied()
            .filter(|w| w.kind == LifecycleKind::PoolEngineWrite)
            .collect();
        if !engine_writes.is_empty() {
            let commits: Vec<&LoweredSyncOp> = kernel
                .sync_ops
                .iter()
                .filter(|s| {
                    engine_writes.iter().any(|w| w.unit == s.src_unit) && s.kind == SyncKind::Signal
                })
                .collect();
            if commits.is_empty() {
                for ew in &engine_writes {
                    for d in &deallocs {
                        if ew.op_id < d.op_id && ew.active_loops.starts_with(&d.active_loops) {
                            lifetime_queries.push((
                                &ew.active_loops,
                                BoolExpr::and(ew.guard.clone(), d.guard.clone()),
                                format!(
                                    "Pool {} engine write {} lacks commit",
                                    pool.name, ew.op_id
                                ),
                                sync_pair_locs(kernel, ew.op_id, "producer", d.op_id, "consumer"),
                            ));
                        } else {
                            unknowns.push(format!("Unresolved engine release {}", d.op_id));
                        }
                    }
                }
            } else {
                for ew in &engine_writes {
                    let after_commits: Vec<&LoweredSyncOp> = commits
                        .iter()
                        .copied()
                        .filter(|c| {
                            c.src_unit == ew.unit && c.op_id > ew.op_id && c.op_id < first_release
                        })
                        .collect();
                    if after_commits.is_empty() {
                        unknowns.push(format!(
                            "No commit proven between engine write {} and release",
                            ew.op_id
                        ));
                        continue;
                    }
                    if !after_commits.iter().any(|c| {
                        ew.active_loops.starts_with(&c.active_loops)
                            && (c.guard == ew.guard || c.guard == BoolExpr::Lit(true))
                    }) {
                        unknowns.push(format!(
                            "Incomplete conditional commit coverage for engine write {}",
                            ew.op_id
                        ));
                    }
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
                            match ctx.check_single(
                                z3,
                                &ew.guard,
                                &skip_all,
                                &["block_idx", "tid"],
                            )? {
                                SatOutcome::Sat(witness) => {
                                    findings.push(
                                        Finding::violation(
                                            "sync",
                                            "POOL_LIFETIME_VIOLATION",
                                            format!(
                                                "Asynchronous tensor copy/MMA on '{}' remains uncommitted before deallocation on zero-trip inner loop",
                                                pool.name
                                            ),
                                            witness,
                                        )
                                        .with_locations(sync_op_loc(kernel, ew.op_id, "primary")),
                                    );
                                    return Ok(true);
                                }
                                SatOutcome::Unsat => {}
                                SatOutcome::Unknown(r) => {
                                    return Err(format!(
                                        "Inconclusive zero-trip pool lifetime check on '{}': {}",
                                        pool.name, r
                                    ));
                                }
                            }
                            Ok(false)
                        })();
                        match res_skip {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(e) => unknowns.push(e),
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
                ctx.declare_bounded_var("__kv_tid_a", 0, max_tid);
                ctx.declare_bounded_var("__kv_tid_b", 0, max_tid);
                ctx.add_constraint(BoolExpr::cmp(
                    CmpOp::Ne,
                    SymExpr::Var("__kv_tid_a".to_string()),
                    SymExpr::Var("__kv_tid_b".to_string()),
                ));
                let ga = subst_bool(&bi.guard, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let gb = subst_bool(&bi.guard, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                let slot_eq = match &bi.slot_index {
                    Some(si) => {
                        let sa = subst_sym(si, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                        let sb = subst_sym(si, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                        BoolExpr::cmp(CmpOp::Eq, sa, sb)
                    }
                    None => BoolExpr::Lit(true),
                };
                match ctx.check_single(
                    z3,
                    &BoolExpr::and(ga, gb),
                    &slot_eq,
                    &["__kv_tid_a", "__kv_tid_b"],
                )? {
                    SatOutcome::Sat(witness) => {
                        seen_bar_init_targets.insert(bi.target.clone());
                        findings.push(
                            Finding::violation(
                                "sync",
                                "BARRIER_MULTI_LANE_INIT",
                                format!(
                                    "Hardware barrier '{}' initialized concurrently by multiple threads",
                                    bi.target
                                ),
                                witness,
                            )
                            .with_locations(sync_op_loc(kernel, bi.op_id, "primary")),
                        );
                    }
                    SatOutcome::Unsat => {}
                    SatOutcome::Unknown(r) => {
                        unknowns.push(format!(
                            "Inconclusive multi-lane barrier init check on '{}': {}",
                            bi.target, r
                        ));
                    }
                }
                Ok(())
            })();
            if let Err(e) = res_bi {
                unknowns.push(e);
            }
        }
    }

    for (loops, guard, message, locs) in lifetime_queries {
        let check = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, loops)?;
            let mut vars = execution_coordinates(contract);
            vars.extend(loops.iter().map(|&i| kernel.loops[i].iv_name.as_str()));
            ctx.check_single(z3, &guard, &BoolExpr::Lit(true), &vars)
        })();
        match check {
            Ok(SatOutcome::Unsat) => (),
            Ok(SatOutcome::Sat(witness)) => findings.push(
                Finding::violation("sync", "POOL_LIFETIME_VIOLATION", message, witness)
                    .with_locations(locs),
            ),
            Ok(SatOutcome::Unknown(e)) | Err(e) => unknowns.push(e),
        }
    }
    match check_barrier_lifetimes(kernel, contract, arch, z3) {
        Ok(Some(finding)) => findings.push(finding),
        Ok(None) => (),
        Err(e) => unknowns.push(e),
    }

    let mut conditional = BTreeSet::new();
    let mut reachable_sync_ops: Vec<&LoweredSyncOp> = Vec::new();
    let mut checked_ids = BTreeSet::new();
    for sop in &kernel.sync_ops {
        if kernel.has_unresolved_peer_sync && sop.pre_peer_wait_guard == BoolExpr::Lit(false) {
            continue;
        }
        let mut violations = Vec::new();
        if let Some(spec) = arch.semaphores.get(&sop.sem_class) {
            let cross_core = spec.protocol == SemaphoreProtocol::CrossCoreCounting;
            if cross_core && arch.reserved_crosscore_flags.contains(&sop.flag_id) {
                violations.push((
                    "RESERVED_FLAG_CONFLICT",
                    format!(
                        "Cross-core flag_id={} is reserved by hardware global sync",
                        sop.flag_id
                    ),
                ));
            }
            let max_id = if cross_core {
                arch.max_crosscore_flag_id
            } else {
                spec.max_id
            };
            if sop.flag_id < 0 || sop.flag_id > max_id {
                violations.push((
                    "ILLEGAL_SEMAPHORE_ID",
                    format!(
                        "Semaphore id={} outside {} range [0, {max_id}]",
                        sop.flag_id, sop.sem_class
                    ),
                ));
            }
        }
        if sop.guard != BoolExpr::Lit(true) || !violations.is_empty() {
            let reachable = (|| -> Result<bool, String> {
                let mut ctx = SmtContext::new(contract)?;
                ctx.bind_exec_domain(arch, kernel, &sop.active_loops)?;
                let validity = if violations.is_empty() {
                    z3.probe(|z3| ctx.check_single(z3, &sop.guard, &BoolExpr::Lit(true), &[]))
                } else {
                    let mut vars = execution_coordinates(contract);
                    vars.extend(
                        sop.active_loops
                            .iter()
                            .map(|&id| kernel.loops[id].iv_name.as_str()),
                    );
                    ctx.check_single(z3, &sop.guard, &BoolExpr::Lit(true), &vars)
                };
                let witness = match validity? {
                    SatOutcome::Unsat => return Ok(false),
                    SatOutcome::Unknown(e) => return Err(e),
                    SatOutcome::Sat(model) => model,
                };
                for (rule_id, message) in violations {
                    if checked_ids.insert((sop.op_id, rule_id)) {
                        findings.push(
                            Finding::violation("sync", rule_id, message, witness.clone())
                                .with_locations(sync_op_loc(kernel, sop.op_id, "primary")),
                        );
                    }
                }
                let eff_sop_g = match cta_sync_guards.get(&sop.op_id) {
                    Some(pg) => pg,
                    None => &sop.guard,
                };
                if *eff_sop_g != BoolExpr::Lit(true) {
                    match z3.probe(|z3| {
                        ctx.check_single(
                            z3,
                            &BoolExpr::Lit(true),
                            &BoolExpr::not(eff_sop_g.clone()),
                            &[],
                        )
                    })? {
                        SatOutcome::Sat(_) => {
                            conditional.insert(sop.op_id);
                        }
                        SatOutcome::Unknown(e) => return Err(e),
                        SatOutcome::Unsat => (),
                    }
                }
                Ok(true)
            })();
            match reachable {
                Ok(false) => continue,
                Ok(true) => (),
                Err(e) => {
                    unknowns.push(e);
                    conditional.insert(sop.op_id);
                }
            }
        }
        reachable_sync_ops.push(sop);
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

    let mut carried_edges = Vec::new();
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
            continue;
        }
        let s_pre = sigs
            .iter()
            .filter(|s| s.phase == PhaseTag::Prologue)
            .count();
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
                if s_op.guard != w_op.guard {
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
                                findings.push(
                                    Finding::violation(
                                        "sync",
                                        "ASYMMETRIC_SIGNAL_WAIT_GUARD",
                                        format!(
                                            "Signal and wait guards diverge on channel '{}'",
                                            chan
                                        ),
                                        witness,
                                    )
                                    .with_locations(
                                        sync_pair_locs(
                                            kernel, s_op.op_id, "producer", w_op.op_id, "consumer",
                                        ),
                                    ),
                                );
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

            if w_op.step_lag != 0 || s_op.slot_index != w_op.slot_index {
                continue;
            }
            if same_phase_seq
                && s_op.step_lag == 0
                && s_op.active_loops == w_op.active_loops
                && s_op.op_id < w_op.op_id
                && sigs.iter().zip(&wts).all(|(a, b)| {
                    let ga = match cta_sync_guards.get(&a.op_id) {
                        Some(pg) => pg,
                        None => &a.guard,
                    };
                    let gb = match cta_sync_guards.get(&b.op_id) {
                        Some(pg) => pg,
                        None => &b.guard,
                    };
                    a.active_loops == b.active_loops && ga == gb && a.slot_index == b.slot_index
                })
            {
                matched_event_edges.push((s_op.op_id, w_op.op_id));
            } else if s_op.step_lag <= 1
                && s_pre == 1
                && sigs.len() == 2
                && wts.len() == 2
                && sigs[1].active_loops == wts[0].active_loops
                && !sigs[1].active_loops.is_empty()
                && wts[1].phase == PhaseTag::Epilogue
                && sigs[1].op_id == s_op.op_id
                && wts[0].op_id == w_op.op_id
                && sigs
                    .iter()
                    .chain(&wts)
                    .all(|o| o.slot_index == s_op.slot_index)
                && sigs[0].op_id < w_op.op_id
                && w_op.op_id < s_op.op_id
                && s_op.op_id < wts[1].op_id
                && !conditional.contains(&s_op.op_id)
                && !conditional.contains(&w_op.op_id)
            {
                let covers = |z3: &mut Z3Process| -> Result<SatOutcome, String> {
                    let mut ctx = SmtContext::new(contract)?;
                    ctx.bind_exec_domain(arch, kernel, &s_op.active_loops)?;
                    let missing =
                        BoolExpr::not(BoolExpr::and(sigs[0].guard.clone(), wts[1].guard.clone()));
                    z3.probe(|z| ctx.check_single(z, &s_op.guard, &missing, &[]))
                };
                if (!conditional.contains(&sigs[0].op_id) && !conditional.contains(&wts[1].op_id))
                    || matches!(covers(z3), Ok(SatOutcome::Unsat))
                {
                    carried_edges.push((s_op.op_id, w_op.op_id));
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
    for sop in &reachable_sync_ops {
        if conditional.contains(&sop.op_id)
            && !matches!(sop.kind, SyncKind::Signal | SyncKind::Wait)
        {
            continue;
        }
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
            }
            SyncKind::AsyncWait
            | SyncKind::AsyncCommit
            | SyncKind::AsyncWaitAll
            | SyncKind::Dcci
            | SyncKind::ProxyFence
            | SyncKind::UnresolvedPeerSignal
            | SyncKind::UnresolvedPeerWait => {}
        }
    }
    let issue_waits: BTreeSet<_> = reachable_sync_ops
        .iter()
        .filter(|s| {
            !conditional.contains(&s.op_id) && issue_stall(arch, s.kind, &s.src_unit, &s.dst_unit)
        })
        .map(|s| s.op_id)
        .collect();
    if z3.record_transcript {
        z3.record(&format!("event_order issue_waits={issue_waits:?} units={events_by_unit:?} simultaneous={matched_event_edges:?} next_iteration={carried_edges:?} conditional={conditional:?}"));
    }
    let eff_sync_g = |op_id: usize| -> Option<&BoolExpr> {
        reachable_sync_ops
            .iter()
            .find(|s| s.op_id == op_id)
            .map(|s| match cta_sync_guards.get(&s.op_id) {
                Some(pg) => pg,
                None => &s.guard,
            })
    };
    let is_cta_tp_barrier = |op_id: usize| -> bool {
        arch.issue_unit.is_none()
            && reachable_sync_ops.iter().any(|s| {
                s.op_id == op_id
                    && s.kind == SyncKind::Barrier
                    && s.src_unit == s.dst_unit
                    && arch.is_thread_parallel_unit(&s.src_unit)
            })
    };
    let sync_active_for_pair = |op_id: usize, a: &LoweredMemOp, b: &LoweredMemOp| -> bool {
        if !conditional.contains(&op_id) {
            return true;
        }
        let Some(sg) = eff_sync_g(op_id) else {
            return false;
        };
        sg == eff_mem_guard_ref(&cta_mem_guards, a) || sg == eff_mem_guard_ref(&cta_mem_guards, b)
    };
    let locally_ordered = |a: &LoweredMemOp, b: &LoweredMemOp| {
        if a.op_id >= b.op_id {
            return false;
        }
        let mut reached = BTreeSet::from([a.op_id]);
        let mut stack = vec![a.op_id];
        while let Some(id) = stack.pop() {
            if issue_waits.contains(&id) && id < b.op_id {
                return true;
            }
            if arch.is_async_dma_unit(&b.unit) && id < b.op_id && is_cta_tp_barrier(id) {
                return true;
            }
            for (unit, ids) in &events_by_unit {
                if !ids.contains(&id) {
                    continue;
                }
                if unit == &b.unit {
                    return true;
                }
                for &next in ids {
                    if id < next
                        && next < b.op_id
                        && sync_active_for_pair(next, a, b)
                        && !reached.contains(&next)
                        && reachable_sync_ops.iter().any(|s| {
                            s.op_id == next
                                && (a.active_loops.starts_with(&s.active_loops)
                                    || b.active_loops.starts_with(&s.active_loops))
                        })
                    {
                        reached.insert(next);
                        stack.push(next);
                    }
                }
            }
            for &(src, next) in &matched_event_edges {
                if src == id
                    && sync_active_for_pair(next, a, b)
                    && next < b.op_id
                    && reachable_sync_ops.iter().any(|s| {
                        s.op_id == next
                            && (a.active_loops.starts_with(&s.active_loops)
                                || b.active_loops.starts_with(&s.active_loops))
                    })
                    && reached.insert(next)
                {
                    stack.push(next)
                }
            }
        }
        false
    };
    let event_units: BTreeSet<_> = kernel
        .sync_ops
        .iter()
        .filter(|s| matches!(s.kind, SyncKind::Signal | SyncKind::Wait))
        .flat_map(|s| [s.src_unit.as_str(), s.dst_unit.as_str()])
        .collect();
    let group_units: BTreeSet<_> = kernel
        .sync_ops
        .iter()
        .filter(|s| {
            matches!(
                s.kind,
                SyncKind::AsyncCommit | SyncKind::AsyncWait | SyncKind::AsyncWaitAll
            )
        })
        .map(|s| s.src_unit.as_str())
        .collect();
    let is_copy = |m: &LoweredMemOp| {
        m.space != "gm"
            && (group_units.contains(m.unit.as_str())
                || (!arch.thread_parallel_units.is_empty()
                    && arch.is_async_dma_unit(&m.unit)
                    && !event_units.contains(m.unit.as_str())))
    };
    let ordered_next_path =
        |a: &LoweredMemOp, b: &LoweredMemOp| -> Option<Vec<((u8, usize), (u8, usize))>> {
            if a.active_loops != b.active_loops || a.active_loops.is_empty() {
                return None;
            }
            let scope = &a.active_loops;
            let bg = eff_mem_guard_ref(&cta_mem_guards, b);
            if let Some(&(u, v)) = matched_event_edges.iter().find(|&&(u, v)| {
                v < b.op_id
                    && reachable_sync_ops.iter().any(|s| {
                        let sg = match cta_sync_guards.get(&s.op_id) {
                            Some(pg) => pg,
                            None => &s.guard,
                        };
                        s.op_id == u && s.src_unit == a.unit && &s.active_loops == scope && sg == bg
                    })
                    && reachable_sync_ops.iter().any(|s| {
                        let sg = match cta_sync_guards.get(&s.op_id) {
                            Some(pg) => pg,
                            None => &s.guard,
                        };
                        s.op_id == v && s.dst_unit == b.unit && &s.active_loops == scope && sg == bg
                    })
            }) {
                return Some(vec![
                    ((0, a.op_id), (1, u)),
                    ((1, u), (1, v)),
                    ((1, v), (1, b.op_id)),
                ]);
            }
            let src_node = (0u8, a.op_id);
            let dst_node = (1u8, b.op_id);
            let mut seen = BTreeSet::from([src_node]);
            let mut parent: BTreeMap<(u8, usize), (u8, usize)> = BTreeMap::new();
            let mut stack = vec![src_node];
            while let Some((iteration, id)) = stack.pop() {
                let cur_node = (iteration, id);
                if cur_node == dst_node
                    || (issue_waits.contains(&id) && (iteration == 0 || id < b.op_id))
                    || (arch.is_async_dma_unit(&b.unit)
                        && is_cta_tp_barrier(id)
                        && (iteration == 0 || id < b.op_id))
                {
                    let mut steps = Vec::new();
                    if cur_node != dst_node {
                        steps.push((cur_node, dst_node));
                    }
                    let mut walk = cur_node;
                    while let Some(&prev) = parent.get(&walk) {
                        steps.push((prev, walk));
                        walk = prev;
                    }
                    steps.reverse();
                    if !steps.is_empty() {
                        return Some(steps);
                    }
                }
                let mut visit = |i: u8, other: usize| {
                    if seen.insert((i, other)) {
                        parent.insert((i, other), cur_node);
                        stack.push((i, other));
                    }
                };
                let local = |other| {
                    kernel.sync_ops.iter().any(|s| {
                        s.op_id == other
                            && &s.active_loops == scope
                            && sync_active_for_pair(other, a, b)
                    })
                };
                for (unit, ids) in &events_by_unit {
                    if !ids.contains(&id) {
                        continue;
                    }
                    if unit == &b.unit && (iteration == 0 || id < b.op_id) {
                        visit(1, b.op_id)
                    }
                    for &other in ids {
                        if local(other) {
                            if id < other {
                                visit(iteration, other)
                            }
                            if iteration == 0 {
                                visit(1, other)
                            }
                        }
                    }
                }
                for &(u, v) in &matched_event_edges {
                    if u == id && local(v) {
                        visit(iteration, v)
                    }
                }
                if iteration == 0 {
                    for &(u, v) in &carried_edges {
                        if u == id && local(v) {
                            visit(1, v)
                        }
                    }
                }
            }
            None
        };

    if !kernel.has_unresolved_peer_sync
        && (!signals_by_chan.is_empty() || !waits_by_chan.is_empty())
    {
        check_unrolled_dag_semaphore_capacity(
            kernel,
            contract,
            arch,
            &reachable_sync_ops,
            &conditional,
            &cta_sync_guards,
            has_unbound_tma_tensor,
            &mut findings,
            &mut unknowns,
            z3,
        );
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

    let barriers: Vec<_> = reachable_sync_ops
        .iter()
        .copied()
        .filter(|sop| {
            sop.kind == SyncKind::Barrier
                && sop.src_unit == sop.dst_unit
                && arch
                    .semaphores
                    .get(&sop.sem_class)
                    .is_some_and(|sp| sp.protocol == SemaphoreProtocol::BarrierSync)
        })
        .collect();

    let has_loop_proxy_or_bar = kernel.sync_ops.iter().any(|s| {
        !conditional.contains(&s.op_id)
            && (s.kind == SyncKind::ProxyFence
                || (s.kind == SyncKind::Barrier
                    && arch
                        .semaphores
                        .get(&s.sem_class)
                        .is_some_and(|sp| sp.protocol == SemaphoreProtocol::BarrierSync)))
            && !s.active_loops.is_empty()
    });

    let mut sync_positions: Vec<usize> = kernel.sync_ops.iter().map(|s| s.seq_order).collect();
    sync_positions.sort_unstable();
    sync_positions.dedup();
    let sync_fams = coalesce_mem_ops_by_epoch(&kernel.mem_ops, &sync_positions);

    type RaceKey = (String, String, String, String, String);
    type DynamicGroup = (RaceKey, AccessOrder, Vec<usize>, Vec<usize>);
    let mut dynamic_groups: BTreeMap<DynamicGroup, Vec<(usize, usize)>> = BTreeMap::new();
    let mut vis_groups: BTreeMap<(RaceKey, Vec<usize>), Vec<(usize, usize)>> = BTreeMap::new();
    let mut coh_groups: BTreeMap<(RaceKey, String, Vec<usize>), Vec<(usize, usize)>> =
        BTreeMap::new();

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
                let mbar_ordered = i != j
                    && locally_ordered(e1, e2)
                    && e1.active_loops.is_empty()
                    && e2.active_loops.is_empty()
                    && matched_event_edges.iter().any(|&(s_eid, w_eid)| {
                        (e1.op_id < s_eid && s_eid < w_eid && w_eid < e2.op_id)
                            && reachable_sync_ops.iter().any(|s| {
                                s.op_id == s_eid
                                    && s.src_unit == e1.unit
                                    && s.active_loops.is_empty()
                            })
                            && reachable_sync_ops.iter().any(|s| {
                                s.op_id == w_eid
                                    && s.dst_unit == e2.unit
                                    && s.active_loops.is_empty()
                            })
                    });
                if !mbar_ordered {
                    let intra_key = (
                        "INTRA_CTA_SHARED_RACE".to_string(),
                        e1.unit.clone(),
                        e2.unit.clone(),
                        e1.space.clone(),
                        e1.buffer.clone(),
                    );
                    dynamic_groups
                        .entry((
                            intra_key,
                            AccessOrder::DistinctThreads,
                            e1.active_loops.clone(),
                            e2.active_loops.clone(),
                        ))
                        .or_default()
                        .push((i, j));
                }
            }

            let async_pair = is_copy(e1) || is_copy(e2);
            if i == j && !async_pair {
                continue;
            }
            if async_pair && i != j && e1.unit != e2.unit {
                let (a, b) = if e1.seq_order < e2.seq_order {
                    (i, j)
                } else {
                    (j, i)
                };
                let first = sync_fams[a].rep;
                let last = sync_fams[b].rep;
                dynamic_groups
                    .entry((
                        (
                            "CROSS_UNIT_VISIBILITY_RACE".into(),
                            first.unit.clone(),
                            last.unit.clone(),
                            first.space.clone(),
                            first.buffer.clone(),
                        ),
                        AccessOrder::SameIteration,
                        first.active_loops.clone(),
                        last.active_loops.clone(),
                    ))
                    .or_default()
                    .push((a, b));
            }

            if !async_pair
                && e1.unit != e2.unit
                && !locally_ordered(e1, e2)
                && !locally_ordered(e2, e1)
            {
                let mut reachable = BTreeSet::from([e1.unit.as_str()]);
                let mut pending = BTreeMap::new();
                for op in reachable_sync_ops
                    .iter()
                    .filter(|op| e1.op_id < op.op_id && op.op_id < e2.op_id)
                {
                    let op_eff_g = match cta_sync_guards.get(&op.op_id) {
                        Some(pg) => pg,
                        None => &op.guard,
                    };
                    let enabled = !conditional.contains(&op.op_id)
                        || op_eff_g == eff_mem_guard_ref(&cta_mem_guards, e1)
                        || op_eff_g == eff_mem_guard_ref(&cta_mem_guards, e2);
                    if !enabled || !op.active_loops.iter().all(|l| union_loops.contains(l)) {
                        continue;
                    }
                    if op.kind == SyncKind::Signal && reachable.contains(op.src_unit.as_str()) {
                        pending.insert((&op.channel, &op.slot_index), op);
                    }
                    if op.kind == SyncKind::Wait {
                        if let Some(sig) = pending.remove(&(&op.channel, &op.slot_index)) {
                            let sig_eff_g = match cta_sync_guards.get(&sig.op_id) {
                                Some(pg) => pg,
                                None => &sig.guard,
                            };
                            if sig.active_loops == op.active_loops
                                && sig_eff_g == op_eff_g
                                && sig.step_lag == 0
                                && op.step_lag == 0
                                && arch
                                    .semaphores
                                    .get(&op.sem_class)
                                    .is_some_and(|s| s.arrival_multiplier == 1)
                                && signals_by_chan[&op.channel].len()
                                    == waits_by_chan[&op.channel].len()
                                && signals_by_chan[&op.channel]
                                    .iter()
                                    .zip(&waits_by_chan[&op.channel])
                                    .all(|(s, w)| {
                                        let sg = match cta_sync_guards.get(&s.op_id) {
                                            Some(pg) => pg,
                                            None => &s.guard,
                                        };
                                        let wg = match cta_sync_guards.get(&w.op_id) {
                                            Some(pg) => pg,
                                            None => &w.guard,
                                        };
                                        sg == wg
                                            && s.active_loops == w.active_loops
                                            && s.op_id < w.op_id
                                            && s.slot_index == w.slot_index
                                    })
                            {
                                reachable.insert(op.dst_unit.as_str());
                            }
                        }
                    }
                }
                if !reachable.contains(e2.unit.as_str()) {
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
                    let is_g2s_raw = !has_unbound_tma_tensor
                        && arch.is_async_dma_unit(&e1.unit)
                        && e1.kind == MemKind::Write
                        && arch.is_thread_parallel_unit(&e2.unit)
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
                        is_s2g_raw || is_g2s_raw || is_loop_war_proxy_hazard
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

            if e1.unit != e2.unit
                && !e1.active_loops.is_empty()
                && e1.active_loops.first() == e2.active_loops.first()
                && e1.space != "gm"
            {
                for &(ei, li) in &[(i, j), (j, i)] {
                    let earlier = sync_fams[ei].rep;
                    let later = sync_fams[li].rep;
                    let mut ordered_ok = false;
                    if !async_pair {
                        if let Some(hb_steps) = ordered_next_path(earlier, later) {
                            let mut hb_smt = String::new();
                            let mut declared_nodes = BTreeSet::new();
                            for &((i0, o0), (i1, o1)) in &hb_steps {
                                for (it, op) in [(i0, o0), (i1, o1)] {
                                    if declared_nodes.insert((it, op)) {
                                        hb_smt.push_str(&format!(
                                            "(declare-const __hb_{it}_{op} Int)\n"
                                        ));
                                    }
                                }
                                hb_smt.push_str(&format!(
                                    "(assert (< __hb_{i0}_{o0} __hb_{i1}_{o1}))\n"
                                ));
                            }
                            hb_smt.push_str(&format!(
                                "(assert (>= __hb_0_{} __hb_1_{}))\n",
                                earlier.op_id, later.op_id
                            ));
                            if crate::smt::verify_raw_smt2_unsat(z3, &hb_smt, 200, false) {
                                z3.record(&format!(
                                    "ordered_access write_or_read={} next={} loops={:?}",
                                    earlier.op_id, later.op_id, earlier.active_loops
                                ));
                                ordered_ok = true;
                            }
                        }
                    }
                    if !ordered_ok {
                        let wrap_key = (
                            "PIPELINE_WRAP_RACE".to_string(),
                            earlier.unit.clone(),
                            later.unit.clone(),
                            e1.space.clone(),
                            e1.buffer.clone(),
                        );
                        dynamic_groups
                            .entry((
                                wrap_key,
                                AccessOrder::LaterIteration,
                                earlier.active_loops.clone(),
                                later.active_loops.clone(),
                            ))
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

    for ((key, order, loops_a, loops_b), pairs) in dynamic_groups {
        if seen_race_keys.contains(&key) {
            continue;
        }
        let result: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, kernel, &[])?;
            let mut wvars: Vec<_> = execution_coordinates(contract)
                .into_iter()
                .filter(|&v| v != "tid")
                .map(str::to_owned)
                .collect();
            let a = AccessInstance::bind(&mut ctx, kernel, &loops_a, "a", max_tid, &mut wvars);
            let b = AccessInstance::bind(&mut ctx, kernel, &loops_b, "b", max_tid, &mut wvars);
            ctx.add_constraint(match order {
                AccessOrder::DistinctThreads => {
                    BoolExpr::cmp(CmpOp::Ne, a.tid.clone(), b.tid.clone())
                }
                AccessOrder::LaterIteration => a.earlier_iteration(&b),
                AccessOrder::SameIteration => BoolExpr::not(BoolExpr::or(
                    a.earlier_iteration(&b),
                    b.earlier_iteration(&a),
                )),
            });
            let mut batch = Vec::new();
            for (i, j) in pairs {
                let f1 = &sync_fams[i];
                let f2 = &sync_fams[j];
                let e1 = f1.rep;
                let e2 = f2.rep;
                if kernel.has_unresolved_peer_sync
                    && (e1.pre_peer_wait_guard == BoolExpr::Lit(false)
                        || e2.pre_peer_wait_guard == BoolExpr::Lit(false))
                {
                    continue;
                }
                let (unordered, complete) = match order {
                    AccessOrder::DistinctThreads => same_barrier_epoch(
                        kernel,
                        contract,
                        &barriers,
                        &conditional,
                        (&a, e1),
                        (&b, e2),
                    ),
                    _ if is_copy(e1) || is_copy(e2) => {
                        copy_unordered(kernel, contract, (&a, e1), (&b, e2), order, is_copy(e1))
                    }
                    AccessOrder::LaterIteration => {
                        let partial = reachable_sync_ops.iter().any(|s| {
                            !s.active_loops.is_empty()
                                && s.active_loops.first() == e1.active_loops.first()
                                && (s.kind == SyncKind::Signal && s.src_unit == e1.unit
                                    || s.kind == SyncKind::Barrier
                                        && s.src_unit == e1.unit
                                        && s.src_unit != s.dst_unit)
                        });
                        (BoolExpr::Lit(true), !partial)
                    }
                    AccessOrder::SameIteration => (BoolExpr::Lit(true), true),
                };
                if unordered == BoolExpr::Lit(false) {
                    continue;
                }
                let (raw_lo1, raw_hi1, k1) = f1.instantiate(&mut ctx, "ia");
                let (raw_lo2, raw_hi2, k2) = f2.instantiate(&mut ctx, "ib");
                let lot1 = a.sym(&raw_lo1);
                let hit1 = a.sym(&raw_hi1);
                let lot2 = b.sym(&raw_lo2);
                let hit2 = b.sym(&raw_hi2);
                if ctx.footprints_provably_disjoint(&lot1, &hit1, &lot2, &hit2) {
                    continue;
                }
                let mut witness_vars = wvars.clone();
                witness_vars.extend(k1);
                witness_vars.extend(k2);
                let guard = BoolExpr::and(
                    unordered,
                    BoolExpr::and(a.guard(&e1.guard), b.guard(&e2.guard)),
                );
                let mut viol = BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Lt, lot1.clone(), hit2.clone()),
                    BoolExpr::cmp(CmpOp::Lt, lot2.clone(), hit1.clone()),
                );
                if contract.race_policy == Some(RacePolicy::AllowIdenticalAlignedWrites)
                    && i == j
                    && f1.count == 1
                    && !f1.has_duplicate_static_op
                    && f1.span_bytes > 0
                    && e1.kind == MemKind::Write
                    && e1.physical_lo == e1.logical_lo
                    && e1.physical_hi == e1.logical_hi
                    && matches!(
                        e1.value_expr,
                        Some(
                            kverify_ir::expr::ValueExpr::F32(_)
                                | kverify_ir::expr::ValueExpr::Bits { .. }
                        )
                    )
                {
                    let unaligned = BoolExpr::cmp(
                        CmpOp::Ne,
                        SymExpr::Mod(Box::new(lot1.clone()), f1.span_bytes),
                        SymExpr::Const(0),
                    );
                    let different = BoolExpr::or(
                        BoolExpr::cmp(CmpOp::Ne, lot1, lot2),
                        BoolExpr::cmp(CmpOp::Ne, hit1, hit2),
                    );
                    viol = BoolExpr::and(viol, BoolExpr::or(unaligned, different));
                }
                batch.push(BatchObligation {
                    guard,
                    violation: viol,
                    witness_vars,
                    probe_exprs: Vec::new(),
                    meta: (e1, e2, complete),
                });
            }
            match ctx.check_batch(z3, batch)? {
                BatchOutcome::AllUnsat => {}
                BatchOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive {} check: {r}", key.0))
                }
                BatchOutcome::Hit {
                    meta: (_, _, false),
                    ..
                } => unknowns.push(format!(
                    "Unresolved barrier participation or loop schedule on {}",
                    key.4
                )),
                BatchOutcome::Hit {
                    meta: (e1, e2, true),
                    witness,
                    ..
                } => {
                    if order == AccessOrder::LaterIteration
                        && (is_copy(e1) || is_copy(e2))
                        && kernel.sync_ops.iter().any(|s| {
                            s.active_loops == e1.active_loops
                                && matches!(s.kind, SyncKind::AsyncWait | SyncKind::AsyncWaitAll)
                        })
                    {
                        let iv = &kernel.loops[e1.active_loops[0]].iv_name;
                        let adjacent = witness
                            .get(&format!("iv_a_{iv}"))
                            .and_then(|v| v.checked_add(1))
                            .is_some_and(|next| witness.get(&format!("iv_b_{iv}")) == Some(&next));
                        if !adjacent {
                            return Err(format!("Unresolved intervening copy groups on {}", key.4));
                        }
                    }
                    let message = match order {
                        AccessOrder::DistinctThreads => format!(
                            "Unbarred cross-thread {}/{} inside {} on {}:{}",
                            e1.kind.as_str(),
                            e2.kind.as_str(),
                            e1.unit,
                            e1.space,
                            e1.buffer
                        ),
                        AccessOrder::SameIteration => format!(
                            "Missing copy completion between {} and {} on {}",
                            e1.op_id, e2.op_id, e1.buffer
                        ),
                        AccessOrder::LaterIteration => format!(
                            "Unordered cross-iteration buffer reuse from {} to {} on {}:{}",
                            e1.unit, e2.unit, e1.space, e1.buffer
                        ),
                    };
                    let locs = match order {
                        AccessOrder::DistinctThreads => {
                            sync_pair_locs(kernel, e1.op_id, "conflicting", e2.op_id, "conflicting")
                        }
                        AccessOrder::SameIteration | AccessOrder::LaterIteration => {
                            sync_pair_locs(kernel, e1.op_id, "producer", e2.op_id, "consumer")
                        }
                    };
                    findings.push(
                        Finding::violation("sync", key.0.clone(), message, witness)
                            .with_locations(locs)
                            .with_storage_inputs(ctx.take_f2i_storage_inputs()),
                    );
                    seen_race_keys.insert(key);
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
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
            ctx.declare_bounded_var("__kv_tid_a", 0, max_tid);
            ctx.declare_bounded_var("__kv_tid_b", 0, max_tid);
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
                let lo1 = subst_sym(&raw_lo1, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let hi1 = subst_sym(&raw_hi1, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let lo2 = subst_sym(&raw_lo2, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                let hi2 = subst_sym(&raw_hi2, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                if kernel.has_unresolved_peer_sync
                    && (e1.pre_peer_wait_guard == BoolExpr::Lit(false)
                        || e2.pre_peer_wait_guard == BoolExpr::Lit(false))
                {
                    continue;
                }
                if ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2) {
                    continue;
                }
                let g1 = subst_bool(&e1.guard, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let g2 = subst_bool(&e2.guard, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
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
                    findings.push(
                        Finding::violation(
                            "sync",
                            "CROSS_UNIT_VISIBILITY_RACE",
                            format!(
                                "Uncovered cross-unit {}/{} between {} and {} on {}:{}",
                                e1.kind.as_str(),
                                e2.kind.as_str(),
                                e1.unit,
                                e2.unit,
                                e1.space,
                                e1.buffer
                            ),
                            witness,
                        )
                        .with_locations(sync_pair_locs(
                            kernel,
                            e1.op_id,
                            "conflicting",
                            e2.op_id,
                            "conflicting",
                        )),
                    );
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
            ctx.declare_bounded_var("__kv_tid_a", 0, max_tid);
            ctx.declare_bounded_var("__kv_tid_b", 0, max_tid);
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
                let mut lo1 = subst_sym(&raw_lo1, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let mut hi1 = subst_sym(&raw_hi1, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let mut lo2 = subst_sym(&raw_lo2, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
                let mut hi2 = subst_sym(&raw_hi2, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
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
                if kernel.has_unresolved_peer_sync
                    && (e1.pre_peer_wait_guard == BoolExpr::Lit(false)
                        || e2.pre_peer_wait_guard == BoolExpr::Lit(false))
                {
                    continue;
                }
                if ctx.footprints_provably_disjoint(&lo1, &hi1, &lo2, &hi2) {
                    continue;
                }
                let g1 = subst_bool(&e1.guard, "tid", &SymExpr::Var("__kv_tid_a".to_string()));
                let g2 = subst_bool(&e2.guard, "tid", &SymExpr::Var("__kv_tid_b".to_string()));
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
                    findings.push(
                        Finding::violation(
                            "sync",
                            "MISSING_DATAPATH_COHERENCE",
                            format!(
                                "Missing '{}' coherence primitive between {} and {} on {}:{}",
                                req_prim, e1.unit, e2.unit, e1.space, e1.buffer
                            ),
                            witness,
                        )
                        .with_locations(sync_pair_locs(
                            kernel, e1.op_id, "producer", e2.op_id, "consumer",
                        )),
                    );
                }
            }
            Ok(())
        })();
        if let Err(e) = res_coh {
            unknowns.push(e);
        }
    }

    (findings, unknowns)
}

fn substitute_point_loads_sym(
    expr: &SymExpr,
    contract: &KernelContract,
    point: &BTreeMap<String, i64>,
) -> SymExpr {
    match expr {
        SymExpr::UninterpretedLoad { tensor, index, .. } => {
            if let Some(addr) = eval_sym_with_point(index, contract, point) {
                if let Some(&v) = point.get(&format!("load({tensor},{addr})")) {
                    return SymExpr::Const(v);
                }
            }
            expr.clone()
        }
        SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_) => expr.clone(),
        SymExpr::TruncBits { expr: e, bits } => SymExpr::TruncBits {
            expr: Box::new(substitute_point_loads_sym(e, contract, point)),
            bits: *bits,
        },
        SymExpr::ZeroExt { expr: e, bits } => SymExpr::ZeroExt {
            expr: Box::new(substitute_point_loads_sym(e, contract, point)),
            bits: *bits,
        },
        SymExpr::SignExt { expr: e, bits } => SymExpr::SignExt {
            expr: Box::new(substitute_point_loads_sym(e, contract, point)),
            bits: *bits,
        },
        SymExpr::Add(l, r) => SymExpr::Add(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::Sub(l, r) => SymExpr::Sub(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::Mul(l, r) => SymExpr::Mul(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::FloorDiv(e, d) => {
            SymExpr::FloorDiv(Box::new(substitute_point_loads_sym(e, contract, point)), *d)
        }
        SymExpr::CeilDiv(e, d) => {
            SymExpr::CeilDiv(Box::new(substitute_point_loads_sym(e, contract, point)), *d)
        }
        SymExpr::Mod(e, d) => {
            SymExpr::Mod(Box::new(substitute_point_loads_sym(e, contract, point)), *d)
        }
        SymExpr::SignedDiv(l, r) => SymExpr::SignedDiv(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::SignedRem(l, r) => SymExpr::SignedRem(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::SymDiv(l, r) => SymExpr::SymDiv(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::SymMod(l, r) => SymExpr::SymMod(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::AlignUp(e, a) => {
            SymExpr::AlignUp(Box::new(substitute_point_loads_sym(e, contract, point)), *a)
        }
        SymExpr::BitAnd(l, r) => SymExpr::BitAnd(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::BitOr(l, r) => SymExpr::BitOr(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::BitXor(l, r) => SymExpr::BitXor(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::BitShl(l, r) => SymExpr::BitShl(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::BitShr(l, r) => SymExpr::BitShr(
            Box::new(substitute_point_loads_sym(l, contract, point)),
            Box::new(substitute_point_loads_sym(r, contract, point)),
        ),
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => SymExpr::Ite {
            cond: Box::new(substitute_point_loads_bool(cond, contract, point)),
            then_val: Box::new(substitute_point_loads_sym(then_val, contract, point)),
            else_val: Box::new(substitute_point_loads_sym(else_val, contract, point)),
        },
    }
}

fn substitute_point_loads_bool(
    bexpr: &BoolExpr,
    contract: &KernelContract,
    point: &BTreeMap<String, i64>,
) -> BoolExpr {
    match bexpr {
        BoolExpr::Lit(_) | BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => bexpr.clone(),
        BoolExpr::FpCmp { .. } => bexpr.clone(),
        BoolExpr::Not(a) => {
            BoolExpr::Not(Box::new(substitute_point_loads_bool(a, contract, point)))
        }
        BoolExpr::And(l, r) => BoolExpr::And(
            Box::new(substitute_point_loads_bool(l, contract, point)),
            Box::new(substitute_point_loads_bool(r, contract, point)),
        ),
        BoolExpr::Or(l, r) => BoolExpr::Or(
            Box::new(substitute_point_loads_bool(l, contract, point)),
            Box::new(substitute_point_loads_bool(r, contract, point)),
        ),
        BoolExpr::Xor(l, r) => BoolExpr::Xor(
            Box::new(substitute_point_loads_bool(l, contract, point)),
            Box::new(substitute_point_loads_bool(r, contract, point)),
        ),
        BoolExpr::Cmp { op, lhs, rhs } => BoolExpr::Cmp {
            op: *op,
            lhs: Box::new(substitute_point_loads_sym(lhs, contract, point)),
            rhs: Box::new(substitute_point_loads_sym(rhs, contract, point)),
        },
    }
}

fn eval_sym_with_point(
    expr: &SymExpr,
    contract: &KernelContract,
    point: &BTreeMap<String, i64>,
) -> Option<i64> {
    let mut cur = expr.clone();
    for (s_name, sb) in &contract.scalar_bindings {
        if let Ok(se) = parse_contract_expr(&sb.expr) {
            cur = subst_sym(&cur, s_name, &se);
        }
    }
    for (k, v) in point {
        if !k.starts_with("load(") && !k.starts_with("cvt(") {
            cur = subst_sym(&cur, k, &SymExpr::Const(*v));
        }
    }
    cur = substitute_point_loads_sym(&cur, contract, point);
    cur.eval_const_i64()
}

fn eval_bool_with_point(
    bexpr: &BoolExpr,
    contract: &KernelContract,
    point: &BTreeMap<String, i64>,
) -> Option<bool> {
    let mut cur = bexpr.clone();
    for (s_name, sb) in &contract.scalar_bindings {
        if let Ok(se) = parse_contract_expr(&sb.expr) {
            cur = subst_bool(&cur, s_name, &se);
        }
    }
    for (k, v) in point {
        if !k.starts_with("load(") && !k.starts_with("cvt(") {
            cur = subst_bool(&cur, k, &SymExpr::Const(*v));
        }
    }
    cur = substitute_point_loads_bool(&cur, contract, point);
    eval_const_bool(&cur)
}

struct GuardedEvent<'a, E> {
    seq_order: usize,
    active_loops: &'a [usize],
    guard: &'a BoolExpr,
    slot_index: Option<&'a SymExpr>,
    event: E,
}

enum ScheduleError {
    LoopTripsExceeded {
        loop_id: usize,
        trips: i64,
        message: String,
    },
    BudgetExceeded {
        message: String,
    },
    ProbedGuardsExceeded {
        message: String,
    },
    Hard(String),
}

fn instantiate_schedule<E: Copy>(
    sops: &[GuardedEvent<'_, E>],
    depth: usize,
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    pt: &mut BTreeMap<String, i64>,
    ctx: &SmtContext,
    z3: &mut Z3Process,
    events: &mut Vec<(E, Option<i64>)>,
    conditions: &mut BTreeSet<BoolExpr>,
    probed_guards: &mut usize,
) -> Result<(), ScheduleError> {
    let mut idx = 0;
    while idx < sops.len() {
        let op = &sops[idx];
        let bind = |mut guard: BoolExpr,
                    cur_pt: &BTreeMap<String, i64>|
         -> Result<BoolExpr, ScheduleError> {
            for &id in &op.active_loops[..depth] {
                let name = &kernel.loops[id].iv_name;
                let value = *cur_pt.get(name).ok_or_else(|| {
                    ScheduleError::Hard(format!("Missing loop coordinate {name}"))
                })?;
                guard = subst_bool(&guard, name, &SymExpr::Const(value));
            }
            Ok(guard)
        };
        if let Some(&lid) = op.active_loops.get(depth) {
            let lp = &kernel.loops[lid];
            let trips = eval_sym_with_point(&lp.trip_count, contract, pt)
                .ok_or_else(|| {
                    ScheduleError::Hard(format!("Cannot evaluate {} trip count", lp.iv_name))
                })?
                .max(0);
            if trips > 256 {
                return Err(ScheduleError::LoopTripsExceeded {
                    loop_id: lid,
                    trips,
                    message: format!(
                        "No periodicity proof for {} with {trips} iterations",
                        lp.iv_name
                    ),
                });
            }
            conditions.insert(bind(
                BoolExpr::cmp(
                    if trips == 0 { CmpOp::Le } else { CmpOp::Eq },
                    lp.trip_count.clone(),
                    SymExpr::Const(trips),
                ),
                pt,
            )?);
            let mut end = idx + 1;
            while end < sops.len() && sops[end].active_loops.get(depth) == Some(&lid) {
                end += 1;
            }
            for i in 0..trips {
                let prev = pt.insert(lp.iv_name.clone(), i);
                let sub_res = instantiate_schedule(
                    &sops[idx..end],
                    depth + 1,
                    kernel,
                    contract,
                    pt,
                    ctx,
                    z3,
                    events,
                    conditions,
                    probed_guards,
                );
                match prev {
                    Some(pv) => {
                        pt.insert(lp.iv_name.clone(), pv);
                    }
                    None => {
                        pt.remove(&lp.iv_name);
                    }
                }
                sub_res?;
            }
            idx = end;
        } else {
            let g = bind(op.guard.clone(), pt)?;
            let neg_g_lookup = BoolExpr::not(g.clone());
            let enabled = if let Some(b) = ctx.eval_static_bool(&g) {
                b
            } else if conditions.contains(&g) {
                true
            } else if conditions.contains(&neg_g_lookup) {
                false
            } else if let Some(b) = eval_bool_with_point(&g, contract, pt) {
                conditions.insert(if b { g } else { neg_g_lookup });
                b
            } else if ctx.can_compile_bool(&g) {
                if *probed_guards >= 4 {
                    return Err(ScheduleError::ProbedGuardsExceeded {
                        message: "Unproved conditional schedule beyond enumeration budget".into(),
                    });
                }
                *probed_guards += 1;
                let coords = execution_coordinates(contract);
                let mut pin = conditions
                    .iter()
                    .cloned()
                    .fold(BoolExpr::Lit(true), BoolExpr::and);
                for d in &contract.dim_order {
                    if let Some(&dv) = pt.get(d) {
                        pin = BoolExpr::and(
                            pin,
                            BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(d.clone()), SymExpr::Const(dv)),
                        );
                    }
                }
                for &c in &coords {
                    if let Some(&cv) = pt.get(c) {
                        pin = BoolExpr::and(
                            pin,
                            BoolExpr::cmp(
                                CmpOp::Eq,
                                SymExpr::Var(c.to_string()),
                                SymExpr::Const(cv),
                            ),
                        );
                    }
                }
                let pos_probe = z3
                    .probe_seed(|pz3| ctx.check_single(pz3, &pin, &g, &coords))
                    .map_err(ScheduleError::Hard)?;
                match pos_probe {
                    SatOutcome::Sat(ext) => {
                        for (ek, ev) in ext {
                            pt.entry(ek).or_insert(ev);
                        }
                        conditions.insert(g);
                        true
                    }
                    SatOutcome::Unsat => {
                        let neg_probe = z3
                            .probe_seed(|pz3| ctx.check_single(pz3, &pin, &neg_g_lookup, &coords))
                            .map_err(ScheduleError::Hard)?;
                        match neg_probe {
                            SatOutcome::Sat(ext) => {
                                for (ek, ev) in ext {
                                    pt.entry(ek).or_insert(ev);
                                }
                                conditions.insert(neg_g_lookup);
                                false
                            }
                            SatOutcome::Unsat => false,
                            SatOutcome::Unknown(_) => {
                                return Err(ScheduleError::Hard(format!(
                                    "Unresolved guard at position {}",
                                    op.seq_order
                                )));
                            }
                        }
                    }
                    SatOutcome::Unknown(_) => {
                        return Err(ScheduleError::Hard(format!(
                            "Unresolved guard at position {}",
                            op.seq_order
                        )));
                    }
                }
            } else {
                return Err(ScheduleError::Hard(format!(
                    "Unresolved guard at position {}",
                    op.seq_order
                )));
            };
            if enabled {
                if events.len() >= 4096 {
                    return Err(ScheduleError::BudgetExceeded {
                        message: "Unrolled synchronization graph exceeds solver budget".into(),
                    });
                }
                let slot = if let Some(slot) = op.slot_index {
                    let value = eval_sym_with_point(slot, contract, pt).ok_or_else(|| {
                        ScheduleError::Hard("Unresolved synchronization slot".into())
                    })?;
                    conditions.insert(bind(
                        BoolExpr::cmp(CmpOp::Eq, slot.clone(), SymExpr::Const(value)),
                        pt,
                    )?);
                    Some(value)
                } else {
                    None
                };
                events.push((op.event, slot));
            }
            idx += 1;
        }
    }
    Ok(())
}

fn execution_coordinates(contract: &KernelContract) -> Vec<&str> {
    let mut vars = vec!["block_idx", "sub_block_idx", "tid"];
    if contract.has_nd_grid() {
        vars.extend(["ctaid_x", "ctaid_y", "ctaid_z"]);
    }
    vars
}

fn max_active_loop_at_point<E>(
    events: &[GuardedEvent<'_, E>],
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    pt: &BTreeMap<String, i64>,
) -> Option<(usize, i64)> {
    let mut best: Option<(usize, i64)> = None;
    let mut seen = BTreeSet::new();
    for ev in events {
        for &lid in ev.active_loops {
            if !seen.insert(lid) {
                continue;
            }
            if let Some(trips) = eval_sym_with_point(&kernel.loops[lid].trip_count, contract, pt) {
                if trips > 1 {
                    match best {
                        Some((_, cur)) if cur >= trips => {}
                        _ => best = Some((lid, trips)),
                    }
                }
            }
        }
    }
    best
}

struct ScheduleExplorer {
    seeds: VecDeque<BoolExpr>,
    deferred_unknown: Option<String>,
    narrow_steps: usize,
    probed_schedules: usize,
}

impl ScheduleExplorer {
    fn new<E>(
        kernel: &AnalyzedKernel,
        contract: &KernelContract,
        events: &[GuardedEvent<'_, E>],
    ) -> Self {
        let mut seeds = VecDeque::new();
        let mut min_dims = Vec::new();
        for d in &contract.dim_order {
            if let Some(db) = contract.dims.get(d) {
                min_dims.push(BoolExpr::cmp(
                    CmpOp::Eq,
                    SymExpr::Var(d.clone()),
                    SymExpr::Const(db.min_val),
                ));
            }
        }
        let coords = execution_coordinates(contract);
        let zero_coords = coords.iter().fold(BoolExpr::Lit(true), |acc, &c| {
            BoolExpr::and(
                acc,
                BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(c.to_string()), SymExpr::Const(0)),
            )
        });
        if !min_dims.is_empty() && min_dims.len() == contract.dim_order.len() {
            let min_conj = min_dims
                .into_iter()
                .fold(BoolExpr::Lit(true), BoolExpr::and);
            seeds.push_back(BoolExpr::and(min_conj.clone(), zero_coords));
            seeds.push_back(min_conj);
        } else {
            seeds.push_back(zero_coords);
        }
        let mut top_loops = BTreeSet::new();
        for ev in events {
            if let Some(&lid) = ev.active_loops.first() {
                top_loops.insert(lid);
            }
        }
        for lid in top_loops {
            let tc = &kernel.loops[lid].trip_count;
            if !matches!(tc, SymExpr::Const(_)) {
                seeds.push_back(BoolExpr::cmp(CmpOp::Eq, tc.clone(), SymExpr::Const(1)));
                seeds.push_back(BoolExpr::cmp(CmpOp::Eq, tc.clone(), SymExpr::Const(2)));
            }
        }
        Self {
            seeds,
            deferred_unknown: None,
            narrow_steps: 0,
            probed_schedules: 0,
        }
    }
}

type Schedule<E> = (BTreeMap<String, i64>, Vec<(E, Option<i64>)>, BoolExpr);

fn next_schedule<E: Copy>(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    z3: &mut Z3Process,
    ctx: &mut SmtContext<'_>,
    events: &[GuardedEvent<'_, E>],
    covered: &mut BTreeSet<BoolExpr>,
    explorer: &mut ScheduleExplorer,
) -> Result<Option<Schedule<E>>, String> {
    if covered.contains(&BoolExpr::Lit(true)) {
        explorer.seeds.clear();
    }
    let coords = execution_coordinates(contract);
    loop {
        let mut picked = None;
        while let Some(seed) = explorer.seeds.pop_front() {
            match z3.probe_seed(|z3| ctx.check_single(z3, &seed, &BoolExpr::Lit(true), &coords))? {
                SatOutcome::Sat(point) => {
                    picked = Some(point);
                    break;
                }
                SatOutcome::Unsat | SatOutcome::Unknown(_) => {}
            }
        }
        let mut pt = match picked {
            Some(point) => point,
            None => match z3.probe(|z3| {
                ctx.check_single(z3, &BoolExpr::Lit(true), &BoolExpr::Lit(true), &coords)
            })? {
                SatOutcome::Unsat => {
                    return match explorer.deferred_unknown.take() {
                        Some(msg) => Err(msg),
                        None => Ok(None),
                    };
                }
                SatOutcome::Sat(point) => point,
                SatOutcome::Unknown(e) => {
                    return Err(format!("Synchronization coverage inconclusive: {e}"));
                }
            },
        };
        if explorer.deferred_unknown.is_some() && covered.len() >= 4 {
            return Err(explorer
                .deferred_unknown
                .take()
                .expect("deferred_unknown present"));
        }
        let mut enabled = Vec::new();
        let mut conditions = BTreeSet::new();
        let mut probed_guards = 0usize;
        match instantiate_schedule(
            events,
            0,
            kernel,
            contract,
            &mut pt,
            ctx,
            z3,
            &mut enabled,
            &mut conditions,
            &mut probed_guards,
        ) {
            Ok(()) => {}
            Err(ScheduleError::Hard(msg)) => return Err(msg),
            Err(ScheduleError::LoopTripsExceeded {
                loop_id,
                trips,
                message,
            }) => {
                if explorer.deferred_unknown.is_none() {
                    explorer.deferred_unknown = Some(message.clone());
                }
                if explorer.narrow_steps < 6 && trips > 1 {
                    explorer.narrow_steps += 1;
                    let bound = trips.min(257) - 1;
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Le,
                        kernel.loops[loop_id].trip_count.clone(),
                        SymExpr::Const(bound),
                    ));
                    continue;
                }
                return Err(match explorer.deferred_unknown.take() {
                    Some(msg) => msg,
                    None => message,
                });
            }
            Err(ScheduleError::ProbedGuardsExceeded { message }) => {
                if explorer.deferred_unknown.is_none() {
                    explorer.deferred_unknown = Some(message.clone());
                }
                if explorer.narrow_steps < 2 {
                    if let Some((lid, trips)) =
                        max_active_loop_at_point(events, kernel, contract, &pt)
                    {
                        if trips > 2 {
                            explorer.narrow_steps += 1;
                            ctx.add_constraint(BoolExpr::cmp(
                                CmpOp::Le,
                                kernel.loops[lid].trip_count.clone(),
                                SymExpr::Const(2),
                            ));
                            continue;
                        }
                    }
                }
                return Err(match explorer.deferred_unknown.take() {
                    Some(msg) => msg,
                    None => message,
                });
            }
            Err(ScheduleError::BudgetExceeded { message }) => {
                if explorer.deferred_unknown.is_none() {
                    explorer.deferred_unknown = Some(message.clone());
                }
                if explorer.narrow_steps < 6 {
                    if let Some((lid, trips)) =
                        max_active_loop_at_point(events, kernel, contract, &pt)
                    {
                        explorer.narrow_steps += 1;
                        let bound = if trips > 64 { 64 } else { trips - 1 };
                        ctx.add_constraint(BoolExpr::cmp(
                            CmpOp::Le,
                            kernel.loops[lid].trip_count.clone(),
                            SymExpr::Const(bound),
                        ));
                        continue;
                    }
                }
                return Err(match explorer.deferred_unknown.take() {
                    Some(msg) => msg,
                    None => message,
                });
            }
        }
        if probed_guards > 0 {
            explorer.probed_schedules += 1;
            if explorer.probed_schedules > 16 {
                return Err("Unproved conditional schedule beyond enumeration budget".into());
            }
        }
        if conditions.len() > u128::BITS as usize {
            let message = String::from("Unproved conditional schedule beyond enumeration budget");
            if explorer.deferred_unknown.is_none() {
                explorer.deferred_unknown = Some(message.clone());
            }
            if explorer.narrow_steps < 6 {
                if let Some((lid, trips)) = max_active_loop_at_point(events, kernel, contract, &pt)
                {
                    explorer.narrow_steps += 1;
                    let bound = if trips > 64 { 64 } else { trips - 1 };
                    ctx.add_constraint(BoolExpr::cmp(
                        CmpOp::Le,
                        kernel.loops[lid].trip_count.clone(),
                        SymExpr::Const(bound),
                    ));
                    continue;
                }
            }
            return Err(match explorer.deferred_unknown.take() {
                Some(msg) => msg,
                None => message,
            });
        }
        let trace = conditions
            .into_iter()
            .fold(BoolExpr::Lit(true), BoolExpr::and);
        if !covered.insert(trace.clone()) || covered.len() > 256 {
            return Err("Unproved synchronization trace coverage".into());
        }
        return Ok(Some((pt, enabled, trace)));
    }
}

fn trace_witness(
    ctx: &SmtContext<'_>,
    z3: &mut Z3Process,
    trace: &BoolExpr,
) -> Result<BTreeMap<String, i64>, String> {
    match ctx.check_single(
        z3,
        trace,
        &BoolExpr::Lit(true),
        &execution_coordinates(ctx.contract),
    )? {
        SatOutcome::Sat(witness) => Ok(witness),
        SatOutcome::Unsat => Err("Inconsistent synchronization path constraints".into()),
        SatOutcome::Unknown(e) => Err(e),
    }
}

fn check_barrier_lifetimes(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> Result<Option<Finding>, String> {
    use LifecycleKind::{
        BarrierArrive, BarrierInit, BarrierInvalidate, ClusterArrive, ClusterSharedAccess,
        ClusterWait, PoolDealloc,
    };

    let invalidated: BTreeSet<_> = kernel
        .lifecycle_ops
        .iter()
        .filter(|op| op.kind == BarrierInvalidate)
        .map(|op| &op.target)
        .collect();
    let has_cluster_ops = kernel
        .lifecycle_ops
        .iter()
        .any(|op| matches!(op.kind, ClusterArrive | ClusterWait | ClusterSharedAccess));
    let cluster_ctas = match contract.cluster_ctas() {
        Some(cc) => cc,
        None if has_cluster_ops => {
            return Err(
                "Cluster barrier or shared access requires explicit launch_grid.cluster_ctas in contract"
                    .to_string(),
            );
        }
        None => 1,
    };
    let shared = cluster_ctas > 1
        && kernel
            .lifecycle_ops
            .iter()
            .any(|op| op.kind == ClusterSharedAccess);
    let mut ops: Vec<_> = kernel
        .lifecycle_ops
        .iter()
        .filter(|op| match op.kind {
            ClusterArrive | ClusterWait | BarrierInvalidate => true,
            ClusterSharedAccess => shared,
            PoolDealloc => shared && op.mode_id == 2,
            BarrierInit => invalidated.contains(&op.target),
            _ => false,
        })
        .map(|op| GuardedEvent {
            seq_order: op.seq_order,
            active_loops: &op.active_loops,
            guard: &op.guard,
            slot_index: op.slot_index.as_ref(),
            event: (op.op_id, op.kind, &op.target),
        })
        .collect();
    ops.extend(
        kernel
            .sync_ops
            .iter()
            .filter(|op| op.kind == SyncKind::Signal && invalidated.contains(&op.channel))
            .map(|op| GuardedEvent {
                seq_order: op.seq_order,
                active_loops: &op.active_loops,
                guard: &op.guard,
                slot_index: op.slot_index.as_ref(),
                event: (op.op_id, BarrierArrive, &op.channel),
            }),
    );
    if ops.is_empty() {
        return Ok(None);
    }
    ops.sort_by_key(|op| op.seq_order);
    let mut ctx = SmtContext::new(contract)?;
    ctx.bind_exec_domain(arch, kernel, &[])?;
    let mut covered = BTreeSet::new();
    let mut explorer = ScheduleExplorer::new(kernel, contract, &ops);
    while let Some((_, events, trace)) = next_schedule(
        kernel,
        contract,
        z3,
        &mut ctx,
        &ops,
        &mut covered,
        &mut explorer,
    )? {
        let mut pending: Option<usize> = None;
        let mut needs_wait: Option<usize> = None;
        let mut invalid = BTreeMap::new();
        let mut error: Option<(&str, usize)> = None;
        for ((op_id, kind, target), slot) in events {
            match kind {
                ClusterArrive if pending.is_some() => {
                    error = Some((
                        "Repeated cluster barrier arrival without intervening wait",
                        op_id,
                    ))
                }
                ClusterWait if pending.is_none() => {
                    error = Some(("Cluster barrier wait without pending arrival", op_id))
                }
                ClusterArrive => pending = Some(op_id),
                ClusterWait => {
                    pending = None;
                    needs_wait = None;
                }
                ClusterSharedAccess => needs_wait = Some(op_id),
                PoolDealloc => needs_wait = None,
                BarrierInit => {
                    invalid.remove(&(target, slot));
                }
                BarrierInvalidate => {
                    invalid.insert((target, slot), op_id);
                }
                BarrierArrive => {
                    if let Some(&inv_id) = invalid.get(&(target, slot)) {
                        return Ok(Some(
                            Finding::violation(
                                "sync",
                                "BARRIER_PHASE_IMBALANCE",
                                format!(
                                    "Barrier '{target}' receives asynchronous arrival after invalidation"
                                ),
                                trace_witness(&ctx, z3, &trace)?,
                            )
                            .with_locations(sync_pair_locs(
                                kernel,
                                inv_id,
                                "producer",
                                op_id,
                                "consumer",
                            )),
                        ));
                    }
                }
                _ => (),
            }
            if error.is_some() {
                break;
            }
        }
        let mismatch = error.or_else(|| {
            if let Some(pid) = pending {
                Some(("Cluster barrier arrival without subsequent wait", pid))
            } else if let Some(sid) = needs_wait {
                Some((
                    "Distributed cluster shared memory accessed without cluster synchronization before CTA exit",
                    sid,
                ))
            } else {
                None
            }
        });
        if let Some((message, mis_op_id)) = mismatch {
            return Ok(Some(
                Finding::violation(
                    "sync",
                    "CLUSTER_BARRIER_MISNEST",
                    message,
                    trace_witness(&ctx, z3, &trace)?,
                )
                .with_locations(sync_op_loc(kernel, mis_op_id, "primary")),
            ));
        }
        z3.record("structural_eq barrier_balance");
        ctx.add_constraint(BoolExpr::not(trace));
    }
    Ok(None)
}

fn issue_stall(arch: &HardwareSpec, kind: SyncKind, src: &str, dst: &str) -> bool {
    arch.issue_unit.as_ref().is_some_and(|u| match kind {
        SyncKind::Wait => dst == u,
        SyncKind::Barrier => src == u || dst == u,
        _ => false,
    })
}

#[derive(Clone, Default, Eq, PartialEq, Ord, PartialOrd)]
struct ChannelOrder<'a> {
    consumed: BTreeSet<&'a str>,
    ordered: BTreeMap<&'a str, BTreeSet<&'a str>>,
    pending: BTreeMap<&'a str, BTreeSet<&'a str>>,
    issued: BTreeSet<&'a str>,
}

impl<'a> ChannelOrder<'a> {
    fn execute(&mut self, op: &'a LoweredSyncOp, arch: &HardwareSpec) -> bool {
        let ch = op.channel.as_str();
        let signal = op.kind == SyncKind::Signal;
        let unit = if signal {
            op.src_unit.as_str()
        } else {
            op.dst_unit.as_str()
        };
        let past = self.ordered.entry(unit).or_default();
        past.extend(self.issued.iter().copied());
        if signal {
            if self.consumed.contains(ch) && !past.contains(ch) {
                return false;
            }
            return self.pending.insert(ch, past.clone()).is_none();
        }
        let Some(sent) = self.pending.remove(ch) else {
            return false;
        };
        past.extend(sent);
        self.consumed.insert(ch);
        for history in self.ordered.values_mut().chain(self.pending.values_mut()) {
            history.remove(ch);
        }
        self.issued.remove(ch);
        let current = self.ordered.entry(unit).or_default();
        current.insert(ch);
        if issue_stall(arch, op.kind, &op.src_unit, &op.dst_unit) {
            self.issued.clone_from(current);
        }
        true
    }
}

#[derive(Clone)]
struct SymbolicChannelOrder {
    consumed: Vec<String>,
    is_pending: Vec<String>,
    pending_ord: Vec<Vec<String>>,
    ordered: Vec<Vec<String>>,
    issued: Vec<String>,
}

fn emit_channel_order_step_smt2(
    st: &SymbolicChannelOrder,
    op: &LoweredSyncOp,
    enable: &str,
    ch_map: &BTreeMap<&str, usize>,
    unit_map: &BTreeMap<&str, usize>,
    arch: &HardwareSpec,
    step_id: usize,
    out: &mut String,
) -> (SymbolicChannelOrder, String) {
    let nc = ch_map.len();
    let nu = unit_map.len();
    let ch = ch_map[op.channel.as_str()];
    let signal = op.kind == SyncKind::Signal;
    let unit = if signal {
        unit_map[op.src_unit.as_str()]
    } else {
        unit_map[op.dst_unit.as_str()]
    };
    let mut past = Vec::with_capacity(nc);
    for d in 0..nc {
        let pname = format!("__co_p_{step_id}_{d}");
        out.push_str(&format!(
            "(define-fun {pname} () Bool (or {} {}))\n",
            st.ordered[unit][d], st.issued[d]
        ));
        past.push(pname);
    }

    let err_name = format!("__co_err_{step_id}");
    if signal {
        out.push_str(&format!(
            "(define-fun {err_name} () Bool (and {enable} (or {} (and {} (not {})))))\n",
            st.is_pending[ch], st.consumed[ch], past[ch]
        ));
        let mut next = st.clone();
        for d in 0..nc {
            let oname = format!("__co_ord_{step_id}_{unit}_{d}");
            out.push_str(&format!(
                "(define-fun {oname} () Bool (ite {enable} {} {}))\n",
                past[d], st.ordered[unit][d]
            ));
            next.ordered[unit][d] = oname;

            let poname = format!("__co_po_{step_id}_{ch}_{d}");
            out.push_str(&format!(
                "(define-fun {poname} () Bool (ite {enable} {} {}))\n",
                past[d], st.pending_ord[ch][d]
            ));
            next.pending_ord[ch][d] = poname;
        }
        let ipname = format!("__co_ip_{step_id}_{ch}");
        out.push_str(&format!(
            "(define-fun {ipname} () Bool (ite {enable} true {}))\n",
            st.is_pending[ch]
        ));
        next.is_pending[ch] = ipname;
        (next, err_name)
    } else {
        out.push_str(&format!(
            "(define-fun {err_name} () Bool (and {enable} (not {})))\n",
            st.is_pending[ch]
        ));
        let mut joined = Vec::with_capacity(nc);
        for d in 0..nc {
            let jname = format!("__co_jn_{step_id}_{d}");
            out.push_str(&format!(
                "(define-fun {jname} () Bool (or {} {}))\n",
                past[d], st.pending_ord[ch][d]
            ));
            joined.push(jname);
        }
        let mut next = st.clone();
        let cname = format!("__co_con_{step_id}_{ch}");
        out.push_str(&format!(
            "(define-fun {cname} () Bool (ite {enable} true {}))\n",
            st.consumed[ch]
        ));
        next.consumed[ch] = cname;

        let ipname = format!("__co_ip_{step_id}_{ch}");
        out.push_str(&format!(
            "(define-fun {ipname} () Bool (ite {enable} false {}))\n",
            st.is_pending[ch]
        ));
        next.is_pending[ch] = ipname;

        for u in 0..nu {
            for d in 0..nc {
                let raw_val = if u == unit {
                    if d == ch {
                        "true"
                    } else {
                        joined[d].as_str()
                    }
                } else if d == ch {
                    "false"
                } else {
                    st.ordered[u][d].as_str()
                };
                let oname = format!("__co_ord_{step_id}_{u}_{d}");
                out.push_str(&format!(
                    "(define-fun {oname} () Bool (ite {enable} {raw_val} {}))\n",
                    st.ordered[u][d]
                ));
                next.ordered[u][d] = oname;
            }
        }
        for c in 0..nc {
            for d in 0..nc {
                let raw_po = if c == ch || d == ch {
                    "false"
                } else {
                    st.pending_ord[c][d].as_str()
                };
                let poname = format!("__co_po_{step_id}_{c}_{d}");
                out.push_str(&format!(
                    "(define-fun {poname} () Bool (ite {enable} {raw_po} {}))\n",
                    st.pending_ord[c][d]
                ));
                next.pending_ord[c][d] = poname;
            }
        }
        let stalls_issue = issue_stall(arch, op.kind, &op.src_unit, &op.dst_unit);
        for d in 0..nc {
            let raw_iss = if stalls_issue {
                if d == ch {
                    "true"
                } else {
                    joined[d].as_str()
                }
            } else if d == ch {
                "false"
            } else {
                st.issued[d].as_str()
            };
            let isname = format!("__co_iss_{step_id}_{d}");
            out.push_str(&format!(
                "(define-fun {isname} () Bool (ite {enable} {raw_iss} {}))\n",
                st.issued[d]
            ));
            next.issued[d] = isname;
        }
        (next, err_name)
    }
}

fn emit_channel_order_inv_smt2<'a>(
    seen: &BTreeSet<ChannelOrder<'a>>,
    channels: &[&'a str],
    units: &[&'a str],
    st: &SymbolicChannelOrder,
    tag: &str,
    out: &mut String,
) -> String {
    let mut cubes = Vec::with_capacity(seen.len());
    for (s_idx, concrete) in seen.iter().enumerate() {
        let mut lits = Vec::new();
        for (ci, &ch) in channels.iter().enumerate() {
            let c_val = concrete.consumed.contains(ch);
            lits.push(if c_val {
                st.consumed[ci].clone()
            } else {
                format!("(not {})", st.consumed[ci])
            });
            let pend_set = concrete.pending.get(ch);
            lits.push(if pend_set.is_some() {
                st.is_pending[ci].clone()
            } else {
                format!("(not {})", st.is_pending[ci])
            });
            for (di, &dch) in channels.iter().enumerate() {
                let po_val = pend_set.is_some_and(|ps| ps.contains(dch));
                lits.push(if po_val {
                    st.pending_ord[ci][di].clone()
                } else {
                    format!("(not {})", st.pending_ord[ci][di])
                });
            }
            let iss_val = concrete.issued.contains(ch);
            lits.push(if iss_val {
                st.issued[ci].clone()
            } else {
                format!("(not {})", st.issued[ci])
            });
        }
        for (ui, &un) in units.iter().enumerate() {
            let ord_set = concrete.ordered.get(un);
            for (di, &dch) in channels.iter().enumerate() {
                let o_val = ord_set.is_some_and(|os| os.contains(dch));
                lits.push(if o_val {
                    st.ordered[ui][di].clone()
                } else {
                    format!("(not {})", st.ordered[ui][di])
                });
            }
        }
        let cube_name = format!("__co_cube_{tag}_{s_idx}");
        let body = if lits.is_empty() {
            "true".to_string()
        } else {
            format!("(and {})", lits.join(" "))
        };
        out.push_str(&format!("(define-fun {cube_name} () Bool {body})\n"));
        cubes.push(cube_name);
    }
    let inv_name = format!("__co_inv_{tag}");
    let inv_body = if cubes.is_empty() {
        "false".to_string()
    } else if cubes.len() == 1 {
        cubes[0].clone()
    } else {
        format!("(or {})", cubes.join(" "))
    };
    out.push_str(&format!("(define-fun {inv_name} () Bool {inv_body})\n"));
    inv_name
}

fn proves_repeated_schedule(
    ops: &[&LoweredSyncOp],
    conditional: &BTreeSet<usize>,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> bool {
    let Some(start) = ops.iter().position(|o| !o.active_loops.is_empty()) else {
        return false;
    };
    let end = ops[start..]
        .iter()
        .position(|o| o.active_loops.is_empty())
        .map_or(ops.len(), |n| start + n);
    let body = &ops[start..end];
    if body
        .iter()
        .any(|o| o.active_loops != ops[start].active_loops)
        || ops[..start]
            .iter()
            .chain(&ops[end..])
            .any(|o| !o.active_loops.is_empty() || conditional.contains(&o.op_id))
        || ops.iter().any(|o| {
            o.slot_index.as_ref().is_some_and(|v| {
                v.eval_const_i64().is_none()
                    || ops
                        .iter()
                        .any(|p| p.channel == o.channel && p.slot_index != o.slot_index)
            }) || !matches!(o.kind, SyncKind::Signal | SyncKind::Wait)
                || !arch.semaphores.get(&o.sem_class).is_some_and(|sp| {
                    sp.arrival_multiplier == 1
                        && sp.effective_arrival_capacity() >= 1
                        && sp.protocol == SemaphoreProtocol::Counting
                })
        })
    {
        return false;
    }
    let mut predicates = Vec::new();
    let mut masks = Vec::new();
    for op in body {
        if conditional.contains(&op.op_id) {
            let idx = match predicates.iter().position(|p| *p == &op.guard) {
                Some(i) => i,
                None => {
                    predicates.push(&op.guard);
                    predicates.len() - 1
                }
            };
            if idx >= 6 {
                return false;
            }
            masks.push(1usize << idx);
        } else {
            masks.push(0);
        }
    }
    let mut entry = ChannelOrder::default();
    if !ops[..start].iter().all(|op| entry.execute(op, arch)) {
        return false;
    }
    let mut seen = BTreeSet::new();
    let mut todo = vec![entry];
    while let Some(state) = todo.pop() {
        if !seen.insert(state.clone()) {
            continue;
        }
        if seen.len() > 256 {
            return false;
        }
        let mut exit = state.clone();
        if !ops[end..].iter().all(|op| exit.execute(op, arch)) || !exit.pending.is_empty() {
            return false;
        }
        for choice in 0..(1usize << predicates.len()) {
            let mut next = state.clone();
            for (op, &mask) in body.iter().zip(&masks) {
                if (mask == 0 || choice & mask != 0) && !next.execute(op, arch) {
                    return false;
                }
            }
            if !seen.contains(&next) {
                todo.push(next);
            }
        }
    }

    let mut ch_set: BTreeSet<&str> = BTreeSet::new();
    let mut unit_set: BTreeSet<&str> = BTreeSet::new();
    for op in ops {
        ch_set.insert(op.channel.as_str());
        unit_set.insert(op.src_unit.as_str());
        unit_set.insert(op.dst_unit.as_str());
    }
    let channels: Vec<&str> = ch_set.into_iter().collect();
    let units: Vec<&str> = unit_set.into_iter().collect();
    if channels.is_empty() || units.is_empty() {
        return false;
    }
    let ch_map: BTreeMap<&str, usize> = channels.iter().enumerate().map(|(i, &c)| (c, i)).collect();
    let unit_map: BTreeMap<&str, usize> = units.iter().enumerate().map(|(i, &u)| (u, i)).collect();
    let nc = channels.len();
    let nu = units.len();

    let mut smt = String::new();
    let zero_state = SymbolicChannelOrder {
        consumed: vec!["false".to_string(); nc],
        is_pending: vec!["false".to_string(); nc],
        pending_ord: vec![vec!["false".to_string(); nc]; nc],
        ordered: vec![vec!["false".to_string(); nc]; nu],
        issued: vec!["false".to_string(); nc],
    };
    let mut step_id = 0usize;
    let mut pro_st = zero_state;
    let mut pro_errs = Vec::new();
    for op in &ops[..start] {
        step_id += 1;
        let (ns, err) = emit_channel_order_step_smt2(
            &pro_st, op, "true", &ch_map, &unit_map, arch, step_id, &mut smt,
        );
        pro_st = ns;
        pro_errs.push(err);
    }
    let inv_entry =
        emit_channel_order_inv_smt2(&seen, &channels, &units, &pro_st, "entry", &mut smt);
    let mut init_disj = pro_errs;
    init_disj.push(format!("(not {inv_entry})"));
    smt.push_str(&format!(
        "(define-fun __co_init_bad () Bool (or {}))\n",
        init_disj.join(" ")
    ));

    let mut sym_consumed = Vec::with_capacity(nc);
    let mut sym_is_pending = Vec::with_capacity(nc);
    let mut sym_pending_ord = vec![Vec::with_capacity(nc); nc];
    let mut sym_ordered = vec![Vec::with_capacity(nc); nu];
    let mut sym_issued = Vec::with_capacity(nc);
    for c in 0..nc {
        let cn = format!("__co_sym_con_{c}");
        let ipn = format!("__co_sym_ip_{c}");
        let isn = format!("__co_sym_iss_{c}");
        smt.push_str(&format!(
            "(declare-const {cn} Bool)\n(declare-const {ipn} Bool)\n(declare-const {isn} Bool)\n"
        ));
        sym_consumed.push(cn);
        sym_is_pending.push(ipn);
        sym_issued.push(isn);
        for d in 0..nc {
            let pon = format!("__co_sym_po_{c}_{d}");
            smt.push_str(&format!("(declare-const {pon} Bool)\n"));
            sym_pending_ord[c].push(pon);
        }
    }
    for u in 0..nu {
        for d in 0..nc {
            let on = format!("__co_sym_ord_{u}_{d}");
            smt.push_str(&format!("(declare-const {on} Bool)\n"));
            sym_ordered[u].push(on);
        }
    }
    for p_idx in 0..predicates.len() {
        smt.push_str(&format!("(declare-const __co_pred_{p_idx} Bool)\n"));
    }
    let sym_st = SymbolicChannelOrder {
        consumed: sym_consumed,
        is_pending: sym_is_pending,
        pending_ord: sym_pending_ord,
        ordered: sym_ordered,
        issued: sym_issued,
    };
    let inv_sym = emit_channel_order_inv_smt2(&seen, &channels, &units, &sym_st, "sym", &mut smt);

    let mut body_st = sym_st.clone();
    let mut body_errs = Vec::new();
    for (op, &mask) in body.iter().zip(&masks) {
        step_id += 1;
        let en = if mask == 0 {
            "true".to_string()
        } else {
            format!("__co_pred_{}", mask.trailing_zeros())
        };
        let (ns, err) = emit_channel_order_step_smt2(
            &body_st, op, &en, &ch_map, &unit_map, arch, step_id, &mut smt,
        );
        body_st = ns;
        body_errs.push(err);
    }
    let inv_next =
        emit_channel_order_inv_smt2(&seen, &channels, &units, &body_st, "next", &mut smt);
    let mut consec_disj = body_errs;
    consec_disj.push(format!("(not {inv_next})"));
    smt.push_str(&format!(
        "(define-fun __co_consec_bad () Bool (and {inv_sym} (or {})))\n",
        consec_disj.join(" ")
    ));

    let mut epi_st = sym_st;
    let mut epi_errs = Vec::new();
    for op in &ops[end..] {
        step_id += 1;
        let (ns, err) = emit_channel_order_step_smt2(
            &epi_st, op, "true", &ch_map, &unit_map, arch, step_id, &mut smt,
        );
        epi_st = ns;
        epi_errs.push(err);
    }
    let mut exit_disj = epi_errs;
    for ip in &epi_st.is_pending {
        exit_disj.push(ip.clone());
    }
    let exit_or = if exit_disj.is_empty() {
        "false".to_string()
    } else {
        format!("(or {})", exit_disj.join(" "))
    };
    smt.push_str(&format!(
        "(define-fun __co_exit_bad () Bool (and {inv_sym} {exit_or}))\n"
    ));
    smt.push_str("(assert (or __co_init_bad __co_consec_bad __co_exit_bad))\n");
    crate::smt::verify_raw_smt2_unsat(z3, &smt, 600, false)
}

fn check_unrolled_dag_semaphore_capacity(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    reachable_sops: &[&LoweredSyncOp],
    conditional: &BTreeSet<usize>,
    cta_sync_guards: &BTreeMap<usize, BoolExpr>,
    has_unbound_tma_tensor: bool,
    findings: &mut Vec<Finding>,
    unknowns: &mut Vec<String>,
    z3: &mut Z3Process,
) {
    let mut ordered_sops: Vec<&LoweredSyncOp> = reachable_sops.to_vec();
    ordered_sops.sort_by_key(|s| s.seq_order);

    ordered_sops.retain(|s| {
        matches!(s.kind, SyncKind::Signal | SyncKind::Wait)
            || (s.kind == SyncKind::Barrier
                && (s.src_unit != s.dst_unit
                    || issue_stall(arch, s.kind, &s.src_unit, &s.dst_unit)))
    });
    while ordered_sops
        .last()
        .is_some_and(|op| op.kind == SyncKind::Barrier && op.active_loops.is_empty())
    {
        ordered_sops.pop();
    }
    if proves_repeated_schedule(&ordered_sops, conditional, arch, z3) {
        z3.record("inductive channel_order");
        return;
    }
    if verify_mbarrier_phase_parity_and_schedule(
        kernel,
        contract,
        arch,
        &ordered_sops,
        cta_sync_guards,
        has_unbound_tma_tensor,
        findings,
        unknowns,
        z3,
    ) {
        z3.record("inductive mbarrier_phase_parity");
        return;
    }
    if ordered_sops.iter().any(|o| o.active_loops.len() > 1) {
        let mut domain = match SmtContext::new(contract) {
            Ok(c) => c,
            Err(e) => {
                unknowns.push(e);
                return;
            }
        };
        let mut seen = BTreeSet::new();
        for event in &ordered_sops {
            if !seen.insert(&event.active_loops) {
                continue;
            }
            if let Err(e) = domain.bind_exec_domain(arch, kernel, &event.active_loops) {
                unknowns.push(e);
                return;
            }
            if event.active_loops.iter().any(|&id| {
                domain
                    .infer_bounds(&kernel.loops[id].trip_count)
                    .is_some_and(|(_, upper)| upper > 256)
            }) {
                unknowns.push(
                    "No induction proof for nested synchronization loop above unrolling limit"
                        .into(),
                );
                return;
            }
        }
    }
    let mut ctx = match SmtContext::new(contract) {
        Ok(c) => c,
        Err(e) => {
            unknowns.push(e);
            return;
        }
    };
    if let Err(e) = ctx.bind_exec_domain(arch, kernel, &[]) {
        unknowns.push(e);
        return;
    }
    let schedule: Vec<_> = ordered_sops
        .into_iter()
        .map(|op| GuardedEvent {
            seq_order: op.seq_order,
            active_loops: &op.active_loops,
            guard: if conditional.contains(&op.op_id) {
                match cta_sync_guards.get(&op.op_id) {
                    Some(pg) => pg,
                    None => &op.guard,
                }
            } else {
                &BoolExpr::Lit(true)
            },
            slot_index: op.slot_index.as_ref(),
            event: op,
        })
        .collect();
    let mut covered = BTreeSet::new();
    let mut explorer = ScheduleExplorer::new(kernel, contract, &schedule);
    loop {
        let (pt, events, trace) = match next_schedule(
            kernel,
            contract,
            z3,
            &mut ctx,
            &schedule,
            &mut covered,
            &mut explorer,
        ) {
            Ok(Some(schedule)) => schedule,
            Ok(None) => break,
            Err(e) => {
                unknowns.push(e);
                break;
            }
        };
        let n_ev = events.len();
        let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut last_on_unit: BTreeMap<String, usize> = BTreeMap::new();
        let mut last_issue_stall: Option<usize> = None;
        let mut sigs_per_chan: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut wts_per_chan: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut cls_per_chan: BTreeMap<String, String> = BTreeMap::new();

        for (eid, (ev, slot)) in events.iter().enumerate() {
            if let Some(st) = last_issue_stall {
                edges.insert((st, eid));
            }
            let stalls_issue = issue_stall(arch, ev.kind, &ev.src_unit, &ev.dst_unit);
            if stalls_issue {
                last_issue_stall = Some(eid);
            }

            match ev.kind {
                SyncKind::Signal | SyncKind::Wait => {
                    let (unit, channels) = if ev.kind == SyncKind::Signal {
                        (&ev.src_unit, &mut sigs_per_chan)
                    } else {
                        (&ev.dst_unit, &mut wts_per_chan)
                    };
                    if let Some(prev) = last_on_unit.insert(unit.clone(), eid) {
                        edges.insert((prev, eid));
                    }
                    let channel = match slot {
                        Some(value) => format!("{}[{value}]", ev.channel),
                        None => ev.channel.clone(),
                    };
                    channels.entry(channel.clone()).or_default().push(eid);
                    cls_per_chan.insert(channel, ev.sem_class.clone());
                }
                SyncKind::Barrier => {
                    if let Some(&prev) = last_on_unit.get(&ev.src_unit) {
                        edges.insert((prev, eid));
                    }
                    if let Some(&prev) = last_on_unit.get(&ev.dst_unit) {
                        edges.insert((prev, eid));
                    }
                    last_on_unit.insert(ev.src_unit.clone(), eid);
                    last_on_unit.insert(ev.dst_unit.clone(), eid);
                }
                _ => {}
            }
        }

        let mut violations = Vec::new();
        for (ch, cls) in &cls_per_chan {
            let Some(spec) = arch.semaphores.get(cls) else {
                unknowns.push(format!("Unspecified semaphore {cls}"));
                continue;
            };
            let signals = sigs_per_chan.get(ch).map_or(&[][..], Vec::as_slice);
            let waits = wts_per_chan.get(ch).map_or(&[][..], Vec::as_slice);
            let Ok(mult) = usize::try_from(spec.arrival_multiplier) else {
                unknowns.push(format!("Invalid arrival_multiplier on semaphore {cls}"));
                return;
            };
            let Some(expected_signals) = waits.len().checked_mul(mult) else {
                unknowns.push(format!("Signal multiplicity product overflow on {ch}"));
                return;
            };
            if signals.len() != expected_signals {
                if spec.protocol == SemaphoreProtocol::MbarrierPhaseTx {
                    unknowns.push(format!("Unresolved transaction phase multiplicity on {ch}"));
                    return;
                } else {
                    let primary_op = signals
                        .first()
                        .or_else(|| waits.first())
                        .map(|&eid| events[eid].0.op_id);
                    violations.push((
                        "UNPAIRED_SEMAPHORE_OPERATION",
                        format!(
                            "Channel {ch} has {} signals for {} waits with multiplicity {mult}",
                            signals.len(),
                            waits.len()
                        ),
                        primary_op,
                    ));
                }
            }
            for (group, &wait) in signals.chunks_exact(mult).zip(waits) {
                for &signal in group {
                    edges.insert((signal, wait));
                }
            }
        }
        let graph = DiGraphMap::<usize, ()>::from_edges(edges.iter().copied());
        let cyclic = petgraph::algo::is_cyclic_directed(&graph);
        if cyclic {
            let cyc_op = events.first().map(|(ev, _)| ev.op_id);
            violations.push((
                "SYNC_DEADLOCK_CYCLE",
                "Enabled synchronization instances form a cycle".into(),
                cyc_op,
            ));
        }
        if !violations.is_empty() {
            match trace_witness(&ctx, z3, &trace) {
                Ok(witness) => {
                    findings.extend(violations.into_iter().map(|(rule_id, message, op_opt)| {
                        let locs = match op_opt {
                            Some(oid) => sync_op_loc(kernel, oid, "primary"),
                            None => Vec::new(),
                        };
                        Finding::violation("sync", rule_id, message, witness.clone())
                            .with_locations(locs)
                    }))
                }
                Err(e) => unknowns.push(e),
            }
        }
        if cyclic {
            ctx.add_constraint(BoolExpr::not(trace));
            continue;
        }

        let mut chan_mults: BTreeMap<String, i64> = BTreeMap::new();
        let mut chan_caps: BTreeMap<String, i64> = BTreeMap::new();
        let mut all_counting_protocols = true;
        for (och, ocls) in &cls_per_chan {
            let Some(ospec) = arch.semaphores.get(ocls) else {
                unknowns.push(format!("Unspecified semaphore {ocls} on channel {och}"));
                return;
            };
            if !matches!(
                ospec.protocol,
                SemaphoreProtocol::Counting | SemaphoreProtocol::CrossCoreCounting
            ) {
                all_counting_protocols = false;
            }
            chan_mults.insert(och.clone(), ospec.arrival_multiplier);
            chan_caps.insert(och.clone(), ospec.effective_arrival_capacity());
        }

        let mut ev_chan: Vec<Option<String>> = vec![None; n_ev];
        for (eid, (ev, slot)) in events.iter().enumerate() {
            if matches!(ev.kind, SyncKind::Signal | SyncKind::Wait) {
                let channel = match slot {
                    Some(value) => format!("{}[{value}]", ev.channel),
                    None => ev.channel.clone(),
                };
                ev_chan[eid] = Some(channel);
            }
        }

        let prior = findings.len();
        let mut reported_overflow_chans: BTreeSet<String> = BTreeSet::new();
        for (ch, s_list) in &sigs_per_chan {
            if reported_overflow_chans.contains(ch) {
                continue;
            }
            let Some(sem_spec) = cls_per_chan.get(ch).and_then(|c| arch.semaphores.get(c)) else {
                unknowns.push(format!("Unspecified semaphore class on channel {ch}"));
                return;
            };
            let max_cap = sem_spec.effective_arrival_capacity();
            let arr_mult = sem_spec.arrival_multiplier;
            if (s_list.len() as i64) <= max_cap {
                continue;
            }

            let waits = wts_per_chan.get(ch).map_or(&[][..], Vec::as_slice);
            let single_src = s_list
                .windows(2)
                .all(|w| events[w[0]].0.src_unit == events[w[1]].0.src_unit);
            let single_dst = waits
                .windows(2)
                .all(|w| events[w[0]].0.dst_unit == events[w[1]].0.dst_unit);
            let first_missing_sig = if single_src && single_dst && max_cap >= 1 && arr_mult >= 1 {
                let mut miss = None;
                for (i, &sig) in s_list.iter().enumerate().skip(max_cap as usize) {
                    let w_ok = waits
                        .get((i - max_cap as usize) / arr_mult as usize)
                        .is_some_and(|&w| {
                            petgraph::algo::has_path_connecting(&graph, w, sig, None)
                        });
                    if !w_ok {
                        miss = Some(sig);
                        break;
                    }
                }
                if miss.is_none() {
                    continue;
                }
                miss
            } else {
                None
            };

            if n_ev > 512 {
                let Some(target_sig) = first_missing_sig else {
                    unknowns.push(format!(
                        "No bounded capacity proof for {ch} on {n_ev} events"
                    ));
                    return;
                };
                if !all_counting_protocols || arr_mult != 1 || n_ev > 8192 {
                    unknowns.push(format!(
                        "No bounded capacity proof for {ch} on {n_ev} events"
                    ));
                    return;
                }
                let mut in_anc = vec![false; n_ev];
                let mut bfs_q = VecDeque::new();
                in_anc[target_sig] = true;
                bfs_q.push_back(target_sig);
                while let Some(curr) = bfs_q.pop_front() {
                    for pred in graph.neighbors_directed(curr, petgraph::Direction::Incoming) {
                        if !in_anc[pred] {
                            in_anc[pred] = true;
                            bfs_q.push_back(pred);
                        }
                    }
                }
                let mut indeg = vec![0usize; n_ev];
                for &(u, v) in &edges {
                    if in_anc[u] && in_anc[v] {
                        indeg[v] += 1;
                    }
                }
                let mut ready_waits: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
                let mut ready_signals: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
                for eid in 0..n_ev {
                    if in_anc[eid] && indeg[eid] == 0 {
                        if events[eid].0.kind == SyncKind::Signal {
                            ready_signals.push(Reverse(eid));
                        } else {
                            ready_waits.push(Reverse(eid));
                        }
                    }
                }
                let mut occ: BTreeMap<String, i64> =
                    cls_per_chan.keys().map(|k| (k.clone(), 0i64)).collect();
                let mut prefix_done = vec![0i64; n_ev];
                let mut overflow_hit: Option<(String, i64, usize)> = None;
                let mut replay_aborted = false;

                while let Some(Reverse(u)) = ready_waits.pop().or_else(|| ready_signals.pop()) {
                    prefix_done[u] = 1;
                    if let Some(ref ech) = ev_chan[u] {
                        if events[u].0.kind == SyncKind::Wait {
                            let m = match chan_mults.get(ech) {
                                Some(&mv) => mv,
                                None => {
                                    replay_aborted = true;
                                    break;
                                }
                            };
                            let Some(cur_occ) = occ.get_mut(ech) else {
                                replay_aborted = true;
                                break;
                            };
                            *cur_occ -= m;
                            if *cur_occ < 0 {
                                replay_aborted = true;
                                break;
                            }
                        } else if events[u].0.kind == SyncKind::Signal {
                            let cap = match chan_caps.get(ech) {
                                Some(&cv) => cv,
                                None => {
                                    replay_aborted = true;
                                    break;
                                }
                            };
                            let Some(cur_occ) = occ.get_mut(ech) else {
                                replay_aborted = true;
                                break;
                            };
                            *cur_occ += 1;
                            if *cur_occ > cap {
                                overflow_hit = Some((ech.clone(), cap, u));
                                break;
                            }
                        }
                    }
                    for v in graph.neighbors_directed(u, petgraph::Direction::Outgoing) {
                        if in_anc[v] {
                            indeg[v] -= 1;
                            if indeg[v] == 0 {
                                if events[v].0.kind == SyncKind::Signal {
                                    ready_signals.push(Reverse(v));
                                } else {
                                    ready_waits.push(Reverse(v));
                                }
                            }
                        }
                    }
                }

                let Some((first_ch, first_cap, overflow_eid)) = overflow_hit else {
                    unknowns.push(format!(
                        "No bounded capacity proof for {ch} on {n_ev} events"
                    ));
                    return;
                };
                if replay_aborted {
                    unknowns.push(format!(
                        "No bounded capacity proof for {ch} on {n_ev} events"
                    ));
                    return;
                }
                if reported_overflow_chans.contains(&first_ch) {
                    continue;
                }
                let lia_budget = (350u32 + (n_ev as u32) * 3).min(25000);
                let record_tr = z3.record_transcript;
                let (cert_opt, verified_ok) = {
                    let local_ctx = make_isolated_z3_context_with_budget(lia_budget, false);
                    let z3_ctx = &local_ctx;
                    let solver = match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                        Some(s) => s,
                        None => Solver::new(z3_ctx),
                    };
                    crate::smt::configure_solver_budget(&solver, z3_ctx, lia_budget, false);
                    let mut assertions: Vec<Bool<'_>> = Vec::new();
                    for (name, &value) in &pt {
                        assertions.push(
                            Int::new_const(z3_ctx, name.as_str())
                                ._eq(&Int::from_i64(z3_ctx, value)),
                        );
                    }
                    let zero = Int::from_i64(z3_ctx, 0);
                    let one = Int::from_i64(z3_ctx, 1);
                    let mut done_vars: Vec<Int<'_>> = Vec::with_capacity(n_ev);
                    for (eid, &pval) in prefix_done.iter().enumerate() {
                        let dv = Int::new_const(z3_ctx, format!("__done_{eid}"));
                        assertions.push(dv._eq(if pval == 1 { &one } else { &zero }));
                        done_vars.push(dv);
                    }
                    for &(u, v) in &edges {
                        assertions.push(done_vars[v].le(&done_vars[u]));
                    }
                    for (och, os_list) in &sigs_per_chan {
                        let ow_list = match wts_per_chan.get(och) {
                            Some(v) => v.as_slice(),
                            None => &[],
                        };
                        let Some(&o_mult) = chan_mults.get(och) else {
                            continue;
                        };
                        let Some(&o_cap) = chan_caps.get(och) else {
                            continue;
                        };
                        let s_refs: Vec<&Int<'_>> =
                            os_list.iter().map(|&i| &done_vars[i]).collect();
                        let s_sum = if s_refs.is_empty() {
                            zero.clone()
                        } else {
                            Int::add(z3_ctx, &s_refs)
                        };
                        let w_refs: Vec<&Int<'_>> =
                            ow_list.iter().map(|&i| &done_vars[i]).collect();
                        let w_sum = if w_refs.is_empty() {
                            zero.clone()
                        } else {
                            let raw_w = Int::add(z3_ctx, &w_refs);
                            if o_mult == 1 {
                                raw_w
                            } else {
                                let m_ast = Int::from_i64(z3_ctx, o_mult);
                                Int::mul(z3_ctx, &[&m_ast, &raw_w])
                            }
                        };
                        let occ_ast = Int::sub(z3_ctx, &[&s_sum, &w_sum]);
                        assertions.push(occ_ast.ge(&zero));
                        let cap_ast = Int::from_i64(z3_ctx, o_cap);
                        if *och == first_ch {
                            assertions.push(occ_ast.gt(&cap_ast));
                        } else {
                            assertions.push(occ_ast.le(&cap_ast));
                        }
                    }
                    for a in &assertions {
                        solver.assert(a);
                    }
                    match solver.check() {
                        SatResult::Sat => {
                            let cert = if record_tr {
                                let raw_cert =
                                    format_assertions_certificate(z3_ctx, &assertions, false);
                                let pinned = match solver.get_model() {
                                    Some(m) => specialize_sat(z3_ctx, raw_cert, &m),
                                    None => raw_cert,
                                };
                                Some((pinned, false))
                            } else {
                                None
                            };
                            (cert, true)
                        }
                        SatResult::Unsat | SatResult::Unknown => (None, false),
                    }
                };
                if let Some((c, is_unsat)) = cert_opt {
                    z3.push_cert(c, is_unsat);
                }
                if !verified_ok {
                    unknowns.push(format!(
                        "No bounded capacity proof for {first_ch} on {n_ev} events"
                    ));
                    return;
                }
                reported_overflow_chans.insert(first_ch.clone());
                let mut witness = pt.clone();
                witness.extend(
                    prefix_done
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| (format!("__done_{i}"), v)),
                );
                findings.push(
                    Finding::violation(
                        "sync",
                        "SEMAPHORE_CAPACITY_OVERFLOW",
                        format!(
                            "Channel '{}' admits feasible prefix exceeding semaphore capacity {}",
                            first_ch, first_cap
                        ),
                        witness,
                    )
                    .with_locations(sync_op_loc(
                        kernel,
                        events[overflow_eid].0.op_id,
                        "overflow_signal",
                    )),
                );
                continue;
            }
            let record_tr = z3.record_transcript;
            let (cert_opt, completed, hit_unk) = {
                let local_ctx = make_isolated_z3_context_with_budget(350, false);
                let z3_ctx = &local_ctx;
                let solver = match Solver::new_for_logic(z3_ctx, "QF_LIA") {
                    Some(s) => s,
                    None => Solver::new(z3_ctx),
                };
                crate::smt::configure_solver_budget(&solver, z3_ctx, 350, false);
                let mut assertions: Vec<Bool<'_>> = Vec::new();

                for (name, &value) in &pt {
                    assertions.push(
                        Int::new_const(z3_ctx, name.as_str())._eq(&Int::from_i64(z3_ctx, value)),
                    );
                }
                let zero = Int::from_i64(z3_ctx, 0);
                let one = Int::from_i64(z3_ctx, 1);
                let mut done_vars: Vec<Int<'_>> = Vec::with_capacity(n_ev);
                for eid in 0..n_ev {
                    let dv = Int::new_const(z3_ctx, format!("__done_{}", eid));
                    assertions.push(dv.ge(&zero));
                    assertions.push(dv.le(&one));
                    done_vars.push(dv);
                }
                for &(u, v) in &edges {
                    assertions.push(done_vars[v].le(&done_vars[u]));
                }
                for (och, os_list) in &sigs_per_chan {
                    let ow_list = match wts_per_chan.get(och) {
                        Some(v) => v.as_slice(),
                        None => &[],
                    };
                    let Some(&o_mult) = chan_mults.get(och) else {
                        continue;
                    };
                    let s_refs: Vec<&Int<'_>> = os_list.iter().map(|&i| &done_vars[i]).collect();
                    let s_sum = if s_refs.is_empty() {
                        zero.clone()
                    } else {
                        Int::add(z3_ctx, &s_refs)
                    };
                    let w_refs: Vec<&Int<'_>> = ow_list.iter().map(|&i| &done_vars[i]).collect();
                    let w_sum = if w_refs.is_empty() {
                        zero.clone()
                    } else {
                        let raw_w = Int::add(z3_ctx, &w_refs);
                        if o_mult == 1 {
                            raw_w
                        } else {
                            let m_ast = Int::from_i64(z3_ctx, o_mult);
                            Int::mul(z3_ctx, &[&m_ast, &raw_w])
                        }
                    };
                    let occ = Int::sub(z3_ctx, &[&s_sum, &w_sum]);
                    assertions.push(occ.ge(&zero));
                    if och == ch {
                        let cap_ast = Int::from_i64(z3_ctx, max_cap);
                        assertions.push(occ.gt(&cap_ast));
                    }
                }
                for a in &assertions {
                    solver.assert(a);
                }

                match solver.check() {
                    SatResult::Unsat => {
                        let cert = if record_tr {
                            Some((
                                format_assertions_certificate(z3_ctx, &assertions, false),
                                true,
                            ))
                        } else {
                            None
                        };
                        (cert, None, false)
                    }
                    SatResult::Sat => {
                        let model_opt = solver.get_model();
                        let prefix = model_opt.as_ref().and_then(|model| {
                            done_vars
                                .iter()
                                .map(|dv| model.eval(dv, true)?.as_i64())
                                .collect::<Option<Vec<_>>>()
                        });
                        let missing = prefix.is_none();
                        let cert = if record_tr {
                            let raw_cert =
                                format_assertions_certificate(z3_ctx, &assertions, false);
                            let pinned = match &model_opt {
                                Some(m) => specialize_sat(z3_ctx, raw_cert, m),
                                None => raw_cert,
                            };
                            Some((pinned, false))
                        } else {
                            None
                        };
                        (cert, prefix, missing)
                    }
                    SatResult::Unknown => (None, None, true),
                }
            };
            if let Some((c, is_unsat)) = cert_opt {
                z3.push_cert(c, is_unsat);
            }
            if hit_unk {
                unknowns.push(format!(
                    "Inconclusive unrolled semaphore prefix capacity check on '{}'",
                    ch
                ));
            }
            if let Some(prefix) = completed {
                let overflow_op = s_list
                    .iter()
                    .copied()
                    .rfind(|&eid| prefix.get(eid) == Some(&1))
                    .map(|eid| events[eid].0.op_id);
                let locs = match overflow_op {
                    Some(oid) => sync_op_loc(kernel, oid, "overflow_signal"),
                    None => Vec::new(),
                };
                reported_overflow_chans.insert(ch.clone());
                let mut witness = pt.clone();
                witness.extend(
                    prefix
                        .into_iter()
                        .enumerate()
                        .map(|(i, v)| (format!("__done_{i}"), v)),
                );
                findings.push(
                    Finding::violation(
                        "sync",
                        "SEMAPHORE_CAPACITY_OVERFLOW",
                        format!(
                            "Channel '{}' admits feasible prefix exceeding semaphore capacity {}",
                            ch, max_cap
                        ),
                        witness,
                    )
                    .with_locations(locs),
                );
            }
        }
        ctx.add_constraint(BoolExpr::not(trace));
        if findings.len() > prior {
            break;
        }
    }
}

fn infer_mbar_slot_ceiling(
    slot_expr: &SymExpr,
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    active_loops: &[usize],
) -> Option<i64> {
    if let Some(c) = slot_expr.eval_const_i64() {
        if (0..16).contains(&c) {
            return Some(c + 1);
        }
        return None;
    }
    match slot_expr {
        SymExpr::BitAnd(_, rhs) => {
            if let Some(m) = rhs.eval_const_i64() {
                if (0..16).contains(&m) {
                    return Some(m + 1);
                }
            }
        }
        SymExpr::Mod(_, m) if *m > 0 && *m <= 16 => return Some(*m),
        _ => {}
    }
    let mut ctx = SmtContext::new(contract).ok()?;
    ctx.bind_exec_domain(arch, kernel, active_loops).ok()?;
    let (lo, hi) = ctx.infer_bounds(slot_expr)?;
    if lo >= 0 && hi < 16 {
        i64::try_from(hi + 1).ok()
    } else {
        None
    }
}

fn step_mbar_symbolic_op(
    kernel: &AnalyzedKernel,
    op: &LoweredSyncOp,
    eff_g: &BoolExpr,
    slot_e: &SymExpr,
    parity_opt: Option<&SymExpr>,
    max_slots: i64,
    pending: &mut BTreeMap<(String, i64), BoolExpr>,
    parity: &mut BTreeMap<(String, i64), SymExpr>,
    ctx: &SmtContext<'_>,
    wrefs: &[&str],
    findings: &mut Vec<Finding>,
    unknowns: &mut Vec<String>,
    z3: &mut Z3Process,
) -> Result<bool, String> {
    if *eff_g == BoolExpr::Lit(false) {
        return Ok(false);
    }
    let ch = &op.channel;
    if op.kind == SyncKind::Signal {
        let mut already_pending = BoolExpr::Lit(false);
        for s in 0..max_slots {
            let p_cur = pending
                .get(&(ch.clone(), s))
                .cloned()
                .ok_or_else(|| format!("Missing mbarrier slot state {ch}[{s}]"))?;
            already_pending = BoolExpr::or(
                already_pending,
                BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Eq, slot_e.clone(), SymExpr::Const(s)),
                    p_cur,
                ),
            );
        }
        let oob_slot = BoolExpr::or(
            BoolExpr::cmp(CmpOp::Lt, slot_e.clone(), SymExpr::Const(0)),
            BoolExpr::cmp(CmpOp::Ge, slot_e.clone(), SymExpr::Const(max_slots)),
        );
        let viol = BoolExpr::or(oob_slot, already_pending);
        match ctx.check_single(z3, eff_g, &viol, wrefs)? {
            SatOutcome::Unsat => {}
            SatOutcome::Unknown(r) => {
                unknowns.push(format!("Inconclusive mbarrier arrival check on {ch}: {r}"));
                return Err(r);
            }
            SatOutcome::Sat(witness) => {
                findings.push(
                    Finding::violation(
                        "sync",
                        "BARRIER_PHASE_IMBALANCE",
                        format!(
                            "mbarrier '{ch}' receives overlapping arrival before active phase completion"
                        ),
                        witness,
                    )
                    .with_locations(sync_op_loc(kernel, op.op_id, "primary")),
                );
                return Ok(true);
            }
        }
        for s in 0..max_slots {
            let key = (ch.clone(), s);
            let p_cur = pending[&key].clone();
            let hit = BoolExpr::and(
                eff_g.clone(),
                BoolExpr::cmp(CmpOp::Eq, slot_e.clone(), SymExpr::Const(s)),
            );
            pending.insert(key, fold_const_bool_tree(&BoolExpr::or(p_cur, hit)));
        }
        Ok(false)
    } else {
        let mut has_pending = BoolExpr::Lit(false);
        for s in 0..max_slots {
            let p_cur = pending
                .get(&(ch.clone(), s))
                .cloned()
                .ok_or_else(|| format!("Missing mbarrier slot state {ch}[{s}]"))?;
            has_pending = BoolExpr::or(
                has_pending,
                BoolExpr::and(
                    BoolExpr::cmp(CmpOp::Eq, slot_e.clone(), SymExpr::Const(s)),
                    p_cur,
                ),
            );
        }
        let missing_arrival = BoolExpr::not(has_pending);
        match ctx.check_single(z3, eff_g, &missing_arrival, wrefs)? {
            SatOutcome::Unsat => {}
            SatOutcome::Unknown(r) => {
                unknowns.push(format!("Inconclusive mbarrier wait check on {ch}: {r}"));
                return Err(r);
            }
            SatOutcome::Sat(witness) => {
                findings.push(
                    Finding::violation(
                        "sync",
                        "UNPAIRED_SEMAPHORE_OPERATION",
                        format!("mbarrier wait on '{ch}' executes without preceding phase arrival"),
                        witness,
                    )
                    .with_locations(sync_op_loc(kernel, op.op_id, "primary")),
                );
                return Ok(true);
            }
        }
        if let Some(par_e) = parity_opt {
            let mut expected_par = SymExpr::Const(0);
            for s in (0..max_slots).rev() {
                let s_par = parity[&(ch.clone(), s)].clone();
                expected_par = SymExpr::Ite {
                    cond: Box::new(BoolExpr::cmp(CmpOp::Eq, slot_e.clone(), SymExpr::Const(s))),
                    then_val: Box::new(s_par),
                    else_val: Box::new(expected_par),
                };
            }
            let par_mismatch = BoolExpr::cmp(CmpOp::Ne, par_e.clone(), expected_par);
            match ctx.check_single(z3, eff_g, &par_mismatch, wrefs)? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!("Inconclusive mbarrier parity check on {ch}: {r}"));
                    return Err(r);
                }
                SatOutcome::Sat(witness) => {
                    findings.push(
                        Finding::violation(
                            "sync",
                            "BARRIER_PHASE_IMBALANCE",
                            format!(
                                "mbarrier wait phase parity disagrees with dynamic barrier phase on '{ch}'"
                            ),
                            witness,
                        )
                        .with_locations(sync_op_loc(kernel, op.op_id, "primary")),
                    );
                    return Ok(true);
                }
            }
        }
        for s in 0..max_slots {
            let key = (ch.clone(), s);
            let hit = fold_const_bool_tree(&BoolExpr::and(
                eff_g.clone(),
                BoolExpr::cmp(CmpOp::Eq, slot_e.clone(), SymExpr::Const(s)),
            ));
            let p_cur = pending[&key].clone();
            pending.insert(
                key.clone(),
                fold_const_bool_tree(&BoolExpr::and(p_cur, BoolExpr::not(hit.clone()))),
            );
            let cur_par = parity[&key].clone();
            let flipped = match &cur_par {
                SymExpr::Const(0) => SymExpr::Const(1),
                SymExpr::Const(1) => SymExpr::Const(0),
                other => SymExpr::sub(SymExpr::Const(1), other.clone()),
            };
            let next_par = match &hit {
                BoolExpr::Lit(true) => flipped,
                BoolExpr::Lit(false) => cur_par,
                _ => SymExpr::Ite {
                    cond: Box::new(hit),
                    then_val: Box::new(flipped),
                    else_val: Box::new(cur_par),
                },
            };
            parity.insert(key, next_par);
        }
        Ok(false)
    }
}

fn verify_mbarrier_phase_parity_and_schedule(
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    ordered_sops: &[&LoweredSyncOp],
    cta_sync_guards: &BTreeMap<usize, BoolExpr>,
    has_unbound_tma_tensor: bool,
    findings: &mut Vec<Finding>,
    unknowns: &mut Vec<String>,
    z3: &mut Z3Process,
) -> bool {
    if has_unbound_tma_tensor || ordered_sops.is_empty() {
        return false;
    }
    if !ordered_sops.iter().all(|op| {
        matches!(op.kind, SyncKind::Signal | SyncKind::Wait)
            && op.active_loops.len() <= 1
            && arch.semaphores.get(&op.sem_class).is_some_and(|sp| {
                sp.protocol == SemaphoreProtocol::MbarrierPhaseTx && sp.arrival_multiplier == 1
            })
    }) {
        return false;
    }
    let mut slots_by_chan: BTreeMap<String, i64> = BTreeMap::new();
    for op in ordered_sops {
        let slot_e = match &op.slot_index {
            Some(e) => e.clone(),
            None => SymExpr::Const(0),
        };
        let Some(ceil_s) =
            infer_mbar_slot_ceiling(&slot_e, kernel, contract, arch, &op.active_loops)
        else {
            return false;
        };
        let entry = slots_by_chan.entry(op.channel.clone()).or_insert(1);
        if ceil_s > *entry {
            *entry = ceil_s;
        }
    }
    let mut pending: BTreeMap<(String, i64), BoolExpr> = BTreeMap::new();
    let mut parity: BTreeMap<(String, i64), SymExpr> = BTreeMap::new();
    for (ch, &max_s) in &slots_by_chan {
        for s in 0..max_s {
            pending.insert((ch.clone(), s), BoolExpr::Lit(false));
            parity.insert((ch.clone(), s), SymExpr::Const(0));
        }
    }

    let coords = execution_coordinates(contract);
    let mut idx = 0usize;
    while idx < ordered_sops.len() {
        let seg_loops = &ordered_sops[idx].active_loops;
        let mut end = idx + 1;
        while end < ordered_sops.len() && &ordered_sops[end].active_loops == seg_loops {
            end += 1;
        }
        let seg = &ordered_sops[idx..end];
        idx = end;

        if seg_loops.is_empty() {
            let Ok(mut ctx) = SmtContext::new(contract) else {
                return false;
            };
            if ctx.bind_exec_domain(arch, kernel, &[]).is_err() {
                return false;
            }
            for op in seg {
                let eff_g = match cta_sync_guards.get(&op.op_id) {
                    Some(pg) => pg.clone(),
                    None => op.guard.clone(),
                };
                let slot_e = match &op.slot_index {
                    Some(e) => e.clone(),
                    None => SymExpr::Const(0),
                };
                let par_opt = kernel.sync_parities.get(&op.op_id);
                let max_s = slots_by_chan[&op.channel];
                match step_mbar_symbolic_op(
                    kernel,
                    op,
                    &eff_g,
                    &slot_e,
                    par_opt,
                    max_s,
                    &mut pending,
                    &mut parity,
                    &ctx,
                    &coords,
                    findings,
                    unknowns,
                    z3,
                ) {
                    Ok(true) => return true,
                    Ok(false) => {}
                    Err(_) => return false,
                }
            }
        } else {
            let lid = seg_loops[0];
            let lp = &kernel.loops[lid];
            let Ok(mut base_ctx) = SmtContext::new(contract) else {
                return false;
            };
            if base_ctx.bind_exec_domain(arch, kernel, &[]).is_err() {
                return false;
            }
            let max_trip_opt = base_ctx
                .infer_bounds(&lp.trip_count)
                .and_then(|(_, hi)| i64::try_from(hi).ok())
                .filter(|&hi| hi <= 16);

            if let Some(max_trip) = max_trip_opt {
                for step_k in 0..max_trip.max(0) {
                    let iv_sub = SymExpr::add(
                        lp.lower_bound.clone(),
                        SymExpr::mul(SymExpr::Const(step_k), SymExpr::Const(lp.step)),
                    );
                    let in_trip =
                        BoolExpr::cmp(CmpOp::Lt, SymExpr::Const(step_k), lp.trip_count.clone());
                    for op in seg {
                        let raw_g = match cta_sync_guards.get(&op.op_id) {
                            Some(pg) => pg,
                            None => &op.guard,
                        };
                        let eff_g = fold_const_bool_tree(&BoolExpr::and(
                            in_trip.clone(),
                            subst_bool(raw_g, &lp.iv_name, &iv_sub),
                        ));
                        let slot_e = match &op.slot_index {
                            Some(e) => subst_sym(e, &lp.iv_name, &iv_sub),
                            None => SymExpr::Const(0),
                        };
                        let par_sub = kernel
                            .sync_parities
                            .get(&op.op_id)
                            .map(|pe| subst_sym(pe, &lp.iv_name, &iv_sub));
                        let max_s = slots_by_chan[&op.channel];
                        match step_mbar_symbolic_op(
                            kernel,
                            op,
                            &eff_g,
                            &slot_e,
                            par_sub.as_ref(),
                            max_s,
                            &mut pending,
                            &mut parity,
                            &base_ctx,
                            &coords,
                            findings,
                            unknowns,
                            z3,
                        ) {
                            Ok(true) => return true,
                            Ok(false) => {}
                            Err(_) => return false,
                        }
                    }
                }
            } else {
                let entry_pending = pending.clone();
                let entry_parity = parity.clone();
                let Ok(mut lp_ctx) = SmtContext::new(contract) else {
                    return false;
                };
                if lp_ctx.bind_exec_domain(arch, kernel, &[lid]).is_err() {
                    return false;
                }
                let mut lp_wvars = coords.clone();
                lp_wvars.push(lp.iv_name.as_str());
                let in_body =
                    BoolExpr::cmp(CmpOp::Lt, SymExpr::v(&lp.iv_name), lp.trip_count.clone());
                for op in seg {
                    let raw_g = match cta_sync_guards.get(&op.op_id) {
                        Some(pg) => pg,
                        None => &op.guard,
                    };
                    let eff_g =
                        fold_const_bool_tree(&BoolExpr::and(in_body.clone(), raw_g.clone()));
                    let slot_e = match &op.slot_index {
                        Some(e) => e.clone(),
                        None => SymExpr::Const(0),
                    };
                    let par_opt = kernel.sync_parities.get(&op.op_id);
                    let max_s = slots_by_chan[&op.channel];
                    match step_mbar_symbolic_op(
                        kernel,
                        op,
                        &eff_g,
                        &slot_e,
                        par_opt,
                        max_s,
                        &mut pending,
                        &mut parity,
                        &lp_ctx,
                        &lp_wvars,
                        findings,
                        unknowns,
                        z3,
                    ) {
                        Ok(true) => return true,
                        Ok(false) => {}
                        Err(_) => return false,
                    }
                }
                let mut changed_disj = BoolExpr::Lit(false);
                for (key, p_after) in &pending {
                    let p_before = &entry_pending[key];
                    changed_disj = BoolExpr::or(
                        changed_disj,
                        BoolExpr::Xor(Box::new(p_after.clone()), Box::new(p_before.clone())),
                    );
                    changed_disj = BoolExpr::or(
                        changed_disj,
                        BoolExpr::cmp(CmpOp::Ne, parity[key].clone(), entry_parity[key].clone()),
                    );
                }
                match lp_ctx.check_single(z3, &in_body, &changed_disj, &lp_wvars) {
                    Ok(SatOutcome::Unsat) => {
                        pending = entry_pending;
                        parity = entry_parity;
                    }
                    Ok(SatOutcome::Sat(_)) => {
                        let mut roll_pending = entry_pending;
                        let mut roll_parity = entry_parity;
                        for step_k in 0..2i64 {
                            let iv_sub = SymExpr::add(
                                lp.lower_bound.clone(),
                                SymExpr::mul(SymExpr::Const(step_k), SymExpr::Const(lp.step)),
                            );
                            let in_trip = BoolExpr::cmp(
                                CmpOp::Lt,
                                SymExpr::Const(step_k),
                                lp.trip_count.clone(),
                            );
                            for op in seg {
                                let raw_g = match cta_sync_guards.get(&op.op_id) {
                                    Some(pg) => pg,
                                    None => &op.guard,
                                };
                                let eff_g = fold_const_bool_tree(&BoolExpr::and(
                                    in_trip.clone(),
                                    subst_bool(raw_g, &lp.iv_name, &iv_sub),
                                ));
                                let slot_e = match &op.slot_index {
                                    Some(e) => subst_sym(e, &lp.iv_name, &iv_sub),
                                    None => SymExpr::Const(0),
                                };
                                let par_sub = kernel
                                    .sync_parities
                                    .get(&op.op_id)
                                    .map(|pe| subst_sym(pe, &lp.iv_name, &iv_sub));
                                let max_s = slots_by_chan[&op.channel];
                                if matches!(
                                    step_mbar_symbolic_op(
                                        kernel,
                                        op,
                                        &eff_g,
                                        &slot_e,
                                        par_sub.as_ref(),
                                        max_s,
                                        &mut roll_pending,
                                        &mut roll_parity,
                                        &base_ctx,
                                        &coords,
                                        findings,
                                        unknowns,
                                        z3,
                                    ),
                                    Ok(true)
                                ) {
                                    return true;
                                }
                            }
                        }
                        return false;
                    }
                    Ok(SatOutcome::Unknown(_)) | Err(_) => return false,
                }
            }
        }
    }

    let Ok(mut exit_ctx) = SmtContext::new(contract) else {
        return false;
    };
    if exit_ctx.bind_exec_domain(arch, kernel, &[]).is_err() {
        return false;
    }
    for ((ch, s), p_exit) in &pending {
        match exit_ctx.check_single(z3, &BoolExpr::Lit(true), p_exit, &coords) {
            Ok(SatOutcome::Unsat) => {}
            Ok(SatOutcome::Sat(witness)) => {
                let last_sig = ordered_sops
                    .iter()
                    .rev()
                    .find(|o| o.kind == SyncKind::Signal && &o.channel == ch)
                    .map(|o| o.op_id);
                let locs = match last_sig {
                    Some(oid) => sync_op_loc(kernel, oid, "primary"),
                    None => Vec::new(),
                };
                findings.push(
                    Finding::violation(
                        "sync",
                        "UNPAIRED_SEMAPHORE_OPERATION",
                        format!("mbarrier '{ch}[{s}]' has unconsumed arrival at kernel exit"),
                        witness,
                    )
                    .with_locations(locs),
                );
                return true;
            }
            Ok(SatOutcome::Unknown(_)) | Err(_) => return false,
        }
    }
    true
}

fn mod_op_loc(
    kernel: &AnalyzedKernel,
    op_id: usize,
    role: &str,
    module: &str,
) -> Vec<IrOpLocation> {
    match kernel.locations.op_sites.get(&op_id) {
        Some(sr) => vec![sr.into_module_location(role, module)],
        None => Vec::new(),
    }
}

pub fn verify_paired_mix_synchronization(
    aic_kernel: &AnalyzedKernel,
    aiv_kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings: Vec<Finding> = Vec::new();
    let mut unknowns: Vec<String> = Vec::new();

    for (core_tag, expected_mode, k) in [("aic", 0i64, aic_kernel), ("aiv", 1i64, aiv_kernel)] {
        for sop in &k.sync_ops {
            if matches!(
                sop.kind,
                SyncKind::UnresolvedPeerSignal | SyncKind::UnresolvedPeerWait
            ) {
                let bad_flag = sop.flag_id < 0
                    || sop.flag_id > arch.max_crosscore_flag_id
                    || arch.reserved_crosscore_flags.contains(&sop.flag_id);
                let bad_mode = sop.mode_id != expected_mode;
                if bad_flag || bad_mode {
                    let check_reach = SmtContext::new(contract).and_then(|mut ctx| {
                        ctx.bind_exec_domain(arch, k, &sop.active_loops)?;
                        let coords = execution_coordinates(contract);
                        ctx.check_single(z3, &BoolExpr::Lit(true), &sop.guard, &coords)
                    });
                    match check_reach {
                        Ok(SatOutcome::Unsat) => {}
                        Ok(SatOutcome::Sat(witness)) => {
                            let (rule, msg) = if arch
                                .reserved_crosscore_flags
                                .contains(&sop.flag_id)
                            {
                                (
                                    "RESERVED_FLAG_CONFLICT",
                                    format!(
                                        "Cross-core synchronization in {core_tag} uses hardware-reserved flag {}",
                                        sop.flag_id
                                    ),
                                )
                            } else if bad_flag {
                                (
                                    "ILLEGAL_SEMAPHORE_ID",
                                    format!(
                                        "Cross-core flag {} in {core_tag} violates [0, {}]",
                                        sop.flag_id, arch.max_crosscore_flag_id
                                    ),
                                )
                            } else {
                                (
                                    "MIX_CORE_ROLE_MISMATCH",
                                    format!(
                                        "Cross-core synchronization mode {} disagrees with {core_tag} core role",
                                        sop.mode_id
                                    ),
                                )
                            };
                            findings.push(
                                Finding::violation("sync", rule, msg, witness)
                                    .with_locations(mod_op_loc(k, sop.op_id, "primary", core_tag)),
                            );
                        }
                        Ok(SatOutcome::Unknown(e)) | Err(e) => unknowns.push(e),
                    }
                }
            }
        }
    }
    if !findings.is_empty() {
        return (findings, unknowns);
    }

    let keep_sync = |s: &LoweredSyncOp| {
        matches!(
            s.kind,
            SyncKind::Signal
                | SyncKind::Wait
                | SyncKind::UnresolvedPeerSignal
                | SyncKind::UnresolvedPeerWait
        ) || (s.kind == SyncKind::Barrier
            && (s.src_unit != s.dst_unit || issue_stall(arch, s.kind, &s.src_unit, &s.dst_unit)))
    };

    let mut aic_ops: Vec<&LoweredSyncOp> = aic_kernel
        .sync_ops
        .iter()
        .filter(|s| keep_sync(s))
        .collect();
    aic_ops.sort_by_key(|s| s.seq_order);
    while aic_ops
        .last()
        .is_some_and(|op| op.kind == SyncKind::Barrier && op.active_loops.is_empty())
    {
        aic_ops.pop();
    }
    let mut aiv_ops: Vec<&LoweredSyncOp> = aiv_kernel
        .sync_ops
        .iter()
        .filter(|s| keep_sync(s))
        .collect();
    aiv_ops.sort_by_key(|s| s.seq_order);
    while aiv_ops
        .last()
        .is_some_and(|op| op.kind == SyncKind::Barrier && op.active_loops.is_empty())
    {
        aiv_ops.pop();
    }

    let aic_sched: Vec<_> = aic_ops
        .iter()
        .map(|&op| GuardedEvent {
            seq_order: op.seq_order,
            active_loops: &op.active_loops,
            guard: &op.guard,
            slot_index: op.slot_index.as_ref(),
            event: op,
        })
        .collect();
    let aiv_sched: Vec<_> = aiv_ops
        .iter()
        .map(|&op| GuardedEvent {
            seq_order: op.seq_order,
            active_loops: &op.active_loops,
            guard: &op.guard,
            slot_index: op.slot_index.as_ref(),
            event: op,
        })
        .collect();

    let mut ctx = match SmtContext::new(contract) {
        Ok(c) => c,
        Err(e) => {
            unknowns.push(e);
            return (findings, unknowns);
        }
    };
    if let Err(e) = ctx.bind_exec_domain(arch, aic_kernel, &[]) {
        unknowns.push(e);
        return (findings, unknowns);
    }
    let coords = execution_coordinates(contract);
    let mut covered: BTreeSet<BoolExpr> = BTreeSet::new();
    let mut narrow_steps = 0usize;
    let mut deferred_unknown: Option<String> = None;

    let cc_cap = match arch.semaphores.get("crosscore_flag") {
        Some(sp) => sp.effective_arrival_capacity().max(1),
        None => 15,
    };

    let mut checked_ws_race = false;

    loop {
        let mut pt = match z3
            .probe(|z| ctx.check_single(z, &BoolExpr::Lit(true), &BoolExpr::Lit(true), &coords))
        {
            Ok(SatOutcome::Unsat) => {
                if let Some(msg) = deferred_unknown.take() {
                    unknowns.push(msg);
                }
                break;
            }
            Ok(SatOutcome::Sat(point)) => point,
            Ok(SatOutcome::Unknown(e)) => {
                unknowns.push(format!(
                    "Paired MIX synchronization coverage inconclusive: {e}"
                ));
                break;
            }
            Err(e) => {
                unknowns.push(e);
                break;
            }
        };

        let mut en_aic = Vec::new();
        let mut conds = BTreeSet::new();
        let mut pg_aic = 0usize;
        let res_aic = instantiate_schedule(
            &aic_sched,
            0,
            aic_kernel,
            contract,
            &mut pt,
            &mut ctx,
            z3,
            &mut en_aic,
            &mut conds,
            &mut pg_aic,
        );
        let mut en_aiv = Vec::new();
        let mut pg_aiv = 0usize;
        let res_aiv = match res_aic {
            Ok(()) => instantiate_schedule(
                &aiv_sched,
                0,
                aiv_kernel,
                contract,
                &mut pt,
                &mut ctx,
                z3,
                &mut en_aiv,
                &mut conds,
                &mut pg_aiv,
            ),
            Err(e) => Err(e),
        };

        match res_aiv {
            Ok(()) => {}
            Err(ScheduleError::Hard(msg)) => {
                unknowns.push(msg);
                break;
            }
            Err(
                ScheduleError::LoopTripsExceeded { message, .. }
                | ScheduleError::ProbedGuardsExceeded { message }
                | ScheduleError::BudgetExceeded { message },
            ) => {
                if deferred_unknown.is_none() {
                    deferred_unknown = Some(message);
                }
                if narrow_steps < 4 {
                    if let Some((lid, trips)) =
                        max_active_loop_at_point(&aic_sched, aic_kernel, contract, &pt)
                    {
                        if trips > 4 {
                            narrow_steps += 1;
                            ctx.add_constraint(BoolExpr::cmp(
                                CmpOp::Le,
                                aic_kernel.loops[lid].trip_count.clone(),
                                SymExpr::Const(4),
                            ));
                            continue;
                        }
                    }
                    if let Some((lid, trips)) =
                        max_active_loop_at_point(&aiv_sched, aiv_kernel, contract, &pt)
                    {
                        if trips > 4 {
                            narrow_steps += 1;
                            ctx.add_constraint(BoolExpr::cmp(
                                CmpOp::Le,
                                aiv_kernel.loops[lid].trip_count.clone(),
                                SymExpr::Const(4),
                            ));
                            continue;
                        }
                    }
                }
                if let Some(msg) = deferred_unknown.take() {
                    unknowns.push(msg);
                }
                break;
            }
        }

        let trace = conds.into_iter().fold(BoolExpr::Lit(true), BoolExpr::and);
        if !covered.insert(trace.clone()) || covered.len() > 64 {
            unknowns.push("Unproved paired MIX synchronization trace coverage".to_string());
            break;
        }

        let n_aic = en_aic.len();
        let n_tot = n_aic + en_aiv.len();
        let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut cc_sigs: BTreeMap<(u8, i64), Vec<usize>> = BTreeMap::new();
        let mut cc_waits: BTreeMap<(u8, i64), Vec<usize>> = BTreeMap::new();
        let mut intra_bad: Vec<(&str, String, Vec<IrOpLocation>)> = Vec::new();

        for (core_id, core_tag, k, offset, slice) in [
            (0u8, "aic", aic_kernel, 0usize, en_aic.as_slice()),
            (1u8, "aiv", aiv_kernel, n_aic, en_aiv.as_slice()),
        ] {
            let mut last_on_unit: BTreeMap<String, usize> = BTreeMap::new();
            let mut last_issue_stall: Option<usize> = None;
            let mut intra_sigs: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            let mut intra_waits: BTreeMap<String, Vec<usize>> = BTreeMap::new();

            for (local_i, (ev, slot)) in slice.iter().enumerate() {
                let gid = offset + local_i;
                if let Some(st) = last_issue_stall {
                    edges.insert((st, gid));
                }
                let is_wait_kind = matches!(ev.kind, SyncKind::Wait | SyncKind::UnresolvedPeerWait);
                if is_wait_kind && arch.issue_unit.as_deref() == Some(ev.dst_unit.as_str()) {
                    last_issue_stall = Some(gid);
                } else if issue_stall(arch, ev.kind, &ev.src_unit, &ev.dst_unit) {
                    last_issue_stall = Some(gid);
                }

                match ev.kind {
                    SyncKind::Signal => {
                        if let Some(prev) = last_on_unit.insert(ev.src_unit.clone(), gid) {
                            edges.insert((prev, gid));
                        }
                        let ch = match slot {
                            Some(v) => format!("{}[{v}]", ev.channel),
                            None => ev.channel.clone(),
                        };
                        intra_sigs.entry(ch).or_default().push(gid);
                    }
                    SyncKind::Wait => {
                        if let Some(prev) = last_on_unit.insert(ev.dst_unit.clone(), gid) {
                            edges.insert((prev, gid));
                        }
                        let ch = match slot {
                            Some(v) => format!("{}[{v}]", ev.channel),
                            None => ev.channel.clone(),
                        };
                        intra_waits.entry(ch).or_default().push(gid);
                    }
                    SyncKind::UnresolvedPeerSignal => {
                        if let Some(prev) = last_on_unit.insert(ev.src_unit.clone(), gid) {
                            edges.insert((prev, gid));
                        }
                        cc_sigs.entry((core_id, ev.flag_id)).or_default().push(gid);
                    }
                    SyncKind::UnresolvedPeerWait => {
                        if let Some(prev) = last_on_unit.insert(ev.dst_unit.clone(), gid) {
                            edges.insert((prev, gid));
                        }
                        let sender_core = 1 - core_id;
                        cc_waits
                            .entry((sender_core, ev.flag_id))
                            .or_default()
                            .push(gid);
                    }
                    SyncKind::Barrier => {
                        if let Some(&prev) = last_on_unit.get(&ev.src_unit) {
                            edges.insert((prev, gid));
                        }
                        if let Some(&prev) = last_on_unit.get(&ev.dst_unit) {
                            edges.insert((prev, gid));
                        }
                        last_on_unit.insert(ev.src_unit.clone(), gid);
                        last_on_unit.insert(ev.dst_unit.clone(), gid);
                    }
                    _ => {}
                }
            }

            let mut intra_chans: BTreeSet<String> = intra_sigs.keys().cloned().collect();
            intra_chans.extend(intra_waits.keys().cloned());
            for ch in intra_chans {
                let s_vec = intra_sigs.get(&ch).map_or(&[][..], Vec::as_slice);
                let w_vec = intra_waits.get(&ch).map_or(&[][..], Vec::as_slice);
                if s_vec.len() != w_vec.len() {
                    let first_gid = s_vec.first().or_else(|| w_vec.first()).copied();
                    let locs = match first_gid {
                        Some(g) => mod_op_loc(k, slice[g - offset].0.op_id, "primary", core_tag),
                        None => Vec::new(),
                    };
                    intra_bad.push((
                        "UNPAIRED_SEMAPHORE_OPERATION",
                        format!(
                            "Intra-core channel '{ch}' in {core_tag} has {} signals for {} waits",
                            s_vec.len(),
                            w_vec.len()
                        ),
                        locs,
                    ));
                }
                for (&sg, &wg) in s_vec.iter().zip(w_vec.iter()) {
                    edges.insert((sg, wg));
                }
            }
        }

        let mut all_cc_keys: BTreeSet<(u8, i64)> = cc_sigs.keys().copied().collect();
        all_cc_keys.extend(cc_waits.keys().copied());
        for key in &all_cc_keys {
            let s_vec = cc_sigs.get(key).map_or(&[][..], Vec::as_slice);
            let w_vec = cc_waits.get(key).map_or(&[][..], Vec::as_slice);
            let (src_lbl, dst_lbl) = if key.0 == 0 {
                ("aic", "aiv")
            } else {
                ("aiv", "aic")
            };
            if s_vec.len() != w_vec.len() {
                let mut locs = Vec::new();
                if let Some(&sg) = s_vec.first() {
                    let op_id = if sg < n_aic {
                        en_aic[sg].0.op_id
                    } else {
                        en_aiv[sg - n_aic].0.op_id
                    };
                    let k = if sg < n_aic { aic_kernel } else { aiv_kernel };
                    locs.extend(mod_op_loc(k, op_id, "producer", src_lbl));
                }
                if let Some(&wg) = w_vec.first() {
                    let op_id = if wg < n_aic {
                        en_aic[wg].0.op_id
                    } else {
                        en_aiv[wg - n_aic].0.op_id
                    };
                    let k = if wg < n_aic { aic_kernel } else { aiv_kernel };
                    locs.extend(mod_op_loc(k, op_id, "consumer", dst_lbl));
                }
                intra_bad.push((
                    "UNPAIRED_SEMAPHORE_OPERATION",
                    format!(
                        "Cross-core flag {} ({src_lbl} -> {dst_lbl}) has {} sync_block_set for {} sync_block_wait",
                        key.1,
                        s_vec.len(),
                        w_vec.len()
                    ),
                    locs,
                ));
            }
            for (&sg, &wg) in s_vec.iter().zip(w_vec.iter()) {
                edges.insert((sg, wg));
            }
        }

        let graph = DiGraphMap::<usize, ()>::from_edges(edges.iter().copied());
        let cyclic = petgraph::algo::is_cyclic_directed(&graph);
        if cyclic {
            let mut hb_smt = String::new();
            for node in 0..n_tot {
                hb_smt.push_str(&format!("(declare-const __jhb_{node} Int)\n"));
            }
            for &(u, v) in &edges {
                hb_smt.push_str(&format!("(assert (< __jhb_{u} __jhb_{v}))\n"));
            }
            let mut locs = Vec::new();
            if let Some((ev, _)) = en_aic.first() {
                locs.extend(mod_op_loc(aic_kernel, ev.op_id, "aic_blocked", "aic"));
            }
            if let Some((ev, _)) = en_aiv.first() {
                locs.extend(mod_op_loc(aiv_kernel, ev.op_id, "aiv_blocked", "aiv"));
            }
            let _ = crate::smt::verify_raw_smt2_unsat(z3, &hb_smt, 500, false);
            intra_bad.push((
                "SYNC_DEADLOCK_CYCLE",
                "Joint AIC + AIV cross-core synchronization graph contains a deadlock cycle"
                    .to_string(),
                locs,
            ));
        } else if n_tot > 0 {
            z3.record("paired_mix_dag_acyclic");
        }

        if !cyclic {
            let cap_usize = usize::try_from(cc_cap).expect("positive crosscore capacity");
            let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n_tot];
            for &(u, v) in &edges {
                rev_adj[v].push(u);
            }
            for key in &all_cc_keys {
                let s_vec = cc_sigs.get(key).map_or(&[][..], Vec::as_slice);
                let w_vec = cc_waits.get(key).map_or(&[][..], Vec::as_slice);
                if s_vec.len() != w_vec.len() || s_vec.len() <= cap_usize {
                    continue;
                }
                for idx_s in cap_usize..s_vec.len() {
                    let target_w = w_vec[idx_s - cap_usize];
                    let cur_s = s_vec[idx_s];
                    let mut seen_anc = vec![false; n_tot];
                    let mut q = VecDeque::new();
                    seen_anc[cur_s] = true;
                    q.push_back(cur_s);
                    let mut ordered = false;
                    while let Some(cur) = q.pop_front() {
                        if cur == target_w {
                            ordered = true;
                            break;
                        }
                        for &pr in &rev_adj[cur] {
                            if !seen_anc[pr] {
                                seen_anc[pr] = true;
                                q.push_back(pr);
                            }
                        }
                    }
                    if !ordered {
                        let (src_lbl, k, op_id) = if cur_s < n_aic {
                            ("aic", aic_kernel, en_aic[cur_s].0.op_id)
                        } else {
                            ("aiv", aiv_kernel, en_aiv[cur_s - n_aic].0.op_id)
                        };
                        intra_bad.push((
                            "SEMAPHORE_CAPACITY_OVERFLOW",
                            format!(
                                "Cross-core flag {} admits more than {} unconsumed signals before wait completion",
                                key.1, cc_cap
                            ),
                            mod_op_loc(k, op_id, "overflow_signal", src_lbl),
                        ));
                        break;
                    }
                }
            }
        }

        if !intra_bad.is_empty() {
            match trace_witness(&ctx, z3, &trace) {
                Ok(witness) => {
                    for (rule, msg, locs) in intra_bad {
                        findings.push(
                            Finding::violation("sync", rule, msg, witness.clone())
                                .with_locations(locs),
                        );
                    }
                }
                Err(e) => unknowns.push(e),
            }
            break;
        }

        if !checked_ws_race {
            checked_ws_race = true;
            let aic_ws: Vec<&LoweredMemOp> = aic_kernel
                .mem_ops
                .iter()
                .filter(|m| m.space == "gm" && m.buffer == "__hacc_workspace")
                .collect();
            let aiv_ws: Vec<&LoweredMemOp> = aiv_kernel
                .mem_ops
                .iter()
                .filter(|m| m.space == "gm" && m.buffer == "__hacc_workspace")
                .collect();

            if !aic_ws.is_empty() && !aiv_ws.is_empty() {
                let mut reach_mat = vec![vec![false; n_tot]; n_tot];
                let mut fwd_adj = vec![Vec::new(); n_tot];
                for &(u, v) in &edges {
                    fwd_adj[u].push(v);
                }
                for start in 0..n_tot {
                    let mut q = VecDeque::new();
                    reach_mat[start][start] = true;
                    q.push_back(start);
                    while let Some(c) = q.pop_front() {
                        for &nx in &fwd_adj[c] {
                            if !reach_mat[start][nx] {
                                reach_mat[start][nx] = true;
                                q.push_back(nx);
                            }
                        }
                    }
                }

                let ordered_cross_ws = |m_aic: &LoweredMemOp, m_aiv: &LoweredMemOp| -> bool {
                    if !m_aic.active_loops.is_empty() || !m_aiv.active_loops.is_empty() {
                        return false;
                    }
                    let mut aic_after_mem = Vec::new();
                    let mut aic_before_mem = Vec::new();
                    for (li, (ev, _)) in en_aic.iter().enumerate() {
                        let gid = li;
                        let sig_unit =
                            matches!(ev.kind, SyncKind::Signal | SyncKind::UnresolvedPeerSignal)
                                && ev.src_unit == m_aic.unit;
                        let bar_unit = ev.kind == SyncKind::Barrier
                            && (ev.src_unit == m_aic.unit || ev.dst_unit == m_aic.unit);
                        if (sig_unit || bar_unit) && ev.seq_order > m_aic.seq_order {
                            aic_after_mem.push(gid);
                        }
                        let wait_unit =
                            matches!(ev.kind, SyncKind::Wait | SyncKind::UnresolvedPeerWait)
                                && (ev.dst_unit == m_aic.unit
                                    || arch.issue_unit.as_deref() == Some(ev.dst_unit.as_str()));
                        if (wait_unit || bar_unit) && ev.seq_order < m_aic.seq_order {
                            aic_before_mem.push(gid);
                        }
                    }
                    let mut aiv_after_mem = Vec::new();
                    let mut aiv_before_mem = Vec::new();
                    for (li, (ev, _)) in en_aiv.iter().enumerate() {
                        let gid = n_aic + li;
                        let sig_unit =
                            matches!(ev.kind, SyncKind::Signal | SyncKind::UnresolvedPeerSignal)
                                && ev.src_unit == m_aiv.unit;
                        let bar_unit = ev.kind == SyncKind::Barrier
                            && (ev.src_unit == m_aiv.unit || ev.dst_unit == m_aiv.unit);
                        if (sig_unit || bar_unit) && ev.seq_order > m_aiv.seq_order {
                            aiv_after_mem.push(gid);
                        }
                        let wait_unit =
                            matches!(ev.kind, SyncKind::Wait | SyncKind::UnresolvedPeerWait)
                                && (ev.dst_unit == m_aiv.unit
                                    || arch.issue_unit.as_deref() == Some(ev.dst_unit.as_str()));
                        if (wait_unit || bar_unit) && ev.seq_order < m_aiv.seq_order {
                            aiv_before_mem.push(gid);
                        }
                    }
                    for &u in &aic_after_mem {
                        for &v in &aiv_before_mem {
                            if reach_mat[u][v] {
                                return true;
                            }
                        }
                    }
                    for &u in &aiv_after_mem {
                        for &v in &aic_before_mem {
                            if reach_mat[u][v] {
                                return true;
                            }
                        }
                    }
                    false
                };

                for m_aic in &aic_ws {
                    for m_aiv in &aiv_ws {
                        if m_aic.kind == MemKind::Read && m_aiv.kind == MemKind::Read {
                            continue;
                        }
                        if ordered_cross_ws(m_aic, m_aiv) {
                            continue;
                        }
                        let ws_check: Result<Option<BTreeMap<String, i64>>, String> = (|| {
                            let mut wctx = SmtContext::new(contract)?;
                            wctx.bind_exec_domain(arch, aiv_kernel, &m_aiv.active_loops)?;
                            for &lid in &m_aic.active_loops {
                                let lp = &aic_kernel.loops[lid];
                                wctx.declare_var(&lp.iv_name);
                            }
                            let overlap = BoolExpr::and(
                                BoolExpr::cmp(
                                    CmpOp::Lt,
                                    m_aic.physical_lo.clone(),
                                    m_aiv.physical_hi.clone(),
                                ),
                                BoolExpr::cmp(
                                    CmpOp::Lt,
                                    m_aiv.physical_lo.clone(),
                                    m_aic.physical_hi.clone(),
                                ),
                            );
                            let g_both = BoolExpr::and(m_aic.guard.clone(), m_aiv.guard.clone());
                            match wctx.check_single(z3, &g_both, &overlap, &coords)? {
                                SatOutcome::Unsat => Ok(None),
                                SatOutcome::Sat(w) => Ok(Some(w)),
                                SatOutcome::Unknown(r) => Err(format!(
                                    "Inconclusive cross-core workspace overlap check: {r}"
                                )),
                            }
                        })(
                        );
                        match ws_check {
                            Ok(None) => {}
                            Ok(Some(witness)) => {
                                let mut locs =
                                    mod_op_loc(aic_kernel, m_aic.op_id, "aic_access", "aic");
                                locs.extend(mod_op_loc(
                                    aiv_kernel,
                                    m_aiv.op_id,
                                    "aiv_access",
                                    "aiv",
                                ));
                                findings.push(
                                    Finding::violation(
                                        "sync",
                                        "CROSS_CORE_WORKSPACE_RACE",
                                        format!(
                                            "Unordered AIC ({}) {} and AIV ({}) {} overlap on shared per-block gm:__hacc_workspace",
                                            m_aic.unit,
                                            m_aic.kind.as_str(),
                                            m_aiv.unit,
                                            m_aiv.kind.as_str()
                                        ),
                                        witness,
                                    )
                                    .with_locations(locs)
                                    .with_contract_fields(vec![
                                        "workspace_bytes_per_block_expr".to_string(),
                                    ]),
                                );
                                break;
                            }
                            Err(e) => unknowns.push(e),
                        }
                    }
                    if !findings.is_empty() {
                        break;
                    }
                }
            }
        }

        ctx.add_constraint(BoolExpr::not(trace));
        if !findings.is_empty() {
            break;
        }
    }

    (findings, unknowns)
}
