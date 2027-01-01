use std::collections::{BTreeMap, BTreeSet};

use kverify_core::report::{AbiParamBinding, IrSiteRecord};

use crate::expr::{BoolExpr, SymExpr, ValueExpr};

pub type BlockId = usize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchRequirements {
    pub req_ntid: Option<(i64, i64, i64)>,
    pub max_ntid: Option<(i64, i64, i64)>,
    pub has_extern_dynamic_smem: bool,
    pub extern_dynamic_smem_align: i64,
    pub static_smem_bytes: i64,
}

impl LaunchRequirements {
    pub fn empty() -> Self {
        Self {
            req_ntid: None,
            max_ntid: None,
            has_extern_dynamic_smem: false,
            extern_dynamic_smem_align: 1,
            static_smem_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtrInfo {
    pub space: String,
    pub buffer: String,
    pub byte_offset: SymExpr,
    pub byte_len: Option<SymExpr>,
    pub elem_bytes: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhiNode {
    pub dst: String,
    pub incoming: Vec<(BlockId, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemKind {
    Read,
    Write,
    AtomicRmw,
}

impl MemKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemKind::Read => "read",
            MemKind::Write => "write",
            MemKind::AtomicRmw => "atomic_rmw",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncKind {
    AsyncCommit,
    AsyncWait,
    AsyncWaitAll,
    Signal,
    Wait,
    Barrier,
    Dcci,
    ProxyFence,
    UnresolvedPeerSignal,
    UnresolvedPeerWait,
}

impl SyncKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SyncKind::AsyncCommit => "async_commit",
            SyncKind::AsyncWait => "async_wait",
            SyncKind::AsyncWaitAll => "async_wait_all",
            SyncKind::Signal => "signal",
            SyncKind::Wait => "wait",
            SyncKind::Barrier => "barrier",
            SyncKind::Dcci => "dcci",
            SyncKind::ProxyFence => "proxy_fence",
            SyncKind::UnresolvedPeerSignal => "unresolved_peer_signal",
            SyncKind::UnresolvedPeerWait => "unresolved_peer_wait",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleKind {
    PoolAlloc,
    PoolRelinquishPermit,
    PoolDealloc,
    PoolAsyncRead,
    PoolAsyncWrite,
    PoolEngineWrite,
    PoolWaitRead,
    PoolWaitWrite,
    BarrierInit,
    BarrierExpectTx,
    BarrierCompleteTx,
    BarrierArrive,
    BarrierInvalidate,
    ClusterArrive,
    ClusterWait,
    ClusterSharedAccess,
    TmaTensorRead,
    TmaTensorWrite,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfgInst {
    AssignSym {
        dst: String,
        expr: SymExpr,
        uses: Vec<String>,
    },
    AssignBool {
        dst: String,
        expr: BoolExpr,
        uses: Vec<String>,
    },
    AssignPtr {
        dst: String,
        ptr: PtrInfo,
        uses: Vec<String>,
    },
    AssignVal {
        dst: String,
        val: ValueExpr,
        uses: Vec<String>,
    },
    OpaqueCompute {
        dst: Option<String>,
        mnemonic: String,
        uses: Vec<String>,
    },
    CastCheck {
        site: String,
        expr: SymExpr,
        bits: u32,
        signed: bool,
        inst_guard: BoolExpr,
        uses: Vec<String>,
    },
    MemAccess {
        op_id: usize,
        unit: String,
        kind: MemKind,
        space: String,
        buffer: String,
        logical_lo: SymExpr,
        logical_hi: SymExpr,
        physical_lo: SymExpr,
        physical_hi: SymExpr,
        alignment_req: i64,
        inst_guard: BoolExpr,
        dcci_covered: bool,
        proxy_fenced: bool,
        value_expr: Option<ValueExpr>,
        uses: Vec<String>,
        val_uses: Vec<String>,
    },
    SyncEvent {
        op_id: usize,
        kind: SyncKind,
        src_unit: String,
        dst_unit: String,
        channel: String,
        slot_index: Option<SymExpr>,
        sem_class: String,
        flag_id: i64,
        mode_id: i64,
        explicit_lag: i64,
        inst_guard: BoolExpr,
        uses: Vec<String>,
    },
    LifecycleEvent {
        op_id: usize,
        kind: LifecycleKind,
        unit: String,
        space: String,
        target: String,
        slot_index: Option<SymExpr>,
        byte_len: Option<SymExpr>,
        mode_id: i64,
        inst_guard: BoolExpr,
        uses: Vec<String>,
    },
    GlobalBarrier,
    UnsupportedEffect {
        reason: String,
    },
}

impl CfgInst {
    pub fn def_reg(&self) -> Option<&str> {
        match self {
            CfgInst::AssignSym { dst, .. }
            | CfgInst::AssignBool { dst, .. }
            | CfgInst::AssignPtr { dst, .. }
            | CfgInst::AssignVal { dst, .. } => Some(dst.as_str()),
            CfgInst::OpaqueCompute { dst, .. } => dst.as_deref(),
            _ => None,
        }
    }

    pub fn use_regs_for_mode(&self, keep_value_exprs: bool) -> Vec<String> {
        match self {
            CfgInst::AssignSym { uses, .. }
            | CfgInst::AssignBool { uses, .. }
            | CfgInst::AssignPtr { uses, .. }
            | CfgInst::AssignVal { uses, .. }
            | CfgInst::OpaqueCompute { uses, .. }
            | CfgInst::CastCheck { uses, .. }
            | CfgInst::SyncEvent { uses, .. }
            | CfgInst::LifecycleEvent { uses, .. } => uses.clone(),
            CfgInst::MemAccess { uses, val_uses, .. } => {
                if !keep_value_exprs {
                    uses.clone()
                } else {
                    let mut out = uses.clone();
                    for v in val_uses {
                        if !out.contains(v) {
                            out.push(v.clone());
                        }
                    }
                    out
                }
            }
            CfgInst::GlobalBarrier | CfgInst::UnsupportedEffect { .. } => Vec::new(),
        }
    }

    pub fn is_verification_root(&self) -> bool {
        matches!(
            self,
            CfgInst::OpaqueCompute { dst: None, .. }
                | CfgInst::CastCheck { .. }
                | CfgInst::MemAccess { .. }
                | CfgInst::SyncEvent { .. }
                | CfgInst::LifecycleEvent { .. }
                | CfgInst::GlobalBarrier
                | CfgInst::UnsupportedEffect { .. }
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Jump(BlockId),
    Branch {
        cond_reg: Option<String>,
        cond_expr: BoolExpr,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return,
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Terminator::Jump(t) => vec![*t],
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb == else_bb {
                    vec![*then_bb]
                } else {
                    vec![*then_bb, *else_bb]
                }
            }
            Terminator::Return => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredLoopHint {
    pub header: BlockId,
    pub body_blocks: BTreeSet<BlockId>,
    pub iv_var: String,
    pub lower_bound: SymExpr,
    pub upper_bound: SymExpr,
    pub step: SymExpr,
    pub parent_header: Option<BlockId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub id: BlockId,
    pub label: String,
    pub phis: Vec<PhiNode>,
    pub insts: Vec<CfgInst>,
    pub term: Terminator,
    pub preds: Vec<BlockId>,
    pub succs: Vec<BlockId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrLocationTable {
    pub op_sites: BTreeMap<usize, IrSiteRecord>,
    pub cast_sites: BTreeMap<String, IrSiteRecord>,
    pub val_sites: BTreeMap<String, IrSiteRecord>,
    pub unsupported_sites: BTreeMap<String, IrSiteRecord>,
}

impl IrLocationTable {
    pub fn empty() -> Self {
        Self {
            op_sites: BTreeMap::new(),
            cast_sites: BTreeMap::new(),
            val_sites: BTreeMap::new(),
            unsupported_sites: BTreeMap::new(),
        }
    }

    pub fn register_insts(&mut self, insts: &[CfgInst], site: &IrSiteRecord) {
        for inst in insts {
            match inst {
                CfgInst::MemAccess { op_id, .. }
                | CfgInst::SyncEvent { op_id, .. }
                | CfgInst::LifecycleEvent { op_id, .. } => {
                    self.op_sites.entry(*op_id).or_insert_with(|| site.clone());
                }
                CfgInst::CastCheck { site: csite, .. } => {
                    self.cast_sites
                        .entry(csite.clone())
                        .or_insert_with(|| site.clone());
                }
                CfgInst::AssignVal { dst, .. } => {
                    self.val_sites
                        .entry(dst.clone())
                        .or_insert_with(|| site.clone());
                }
                CfgInst::UnsupportedEffect { reason } => {
                    self.unsupported_sites
                        .entry(reason.clone())
                        .or_insert_with(|| site.clone());
                }
                CfgInst::OpaqueCompute {
                    dst: None,
                    mnemonic,
                    ..
                } => {
                    let reason = format!(
                        "Opaque side-effecting instruction '{}' in active slice",
                        mnemonic
                    );
                    self.unsupported_sites
                        .entry(reason)
                        .or_insert_with(|| site.clone());
                }
                _ => {}
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreRole {
    Single,
    MixAic,
    MixAiv,
}

impl CoreRole {
    pub fn as_module_tag(&self) -> Option<&'static str> {
        match self {
            CoreRole::Single => None,
            CoreRole::MixAic => Some("aic"),
            CoreRole::MixAiv => Some("aiv"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TmaTransferRecord {
    pub op_id: usize,
    pub tensor: String,
    pub is_write: bool,
    pub rank: usize,
    pub coords: Vec<SymExpr>,
    pub smem_buffer: Option<String>,
    pub smem_offset: Option<SymExpr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfgProgram {
    pub name: String,
    pub frontend: String,
    pub core_role: CoreRole,
    pub entry: BlockId,
    pub blocks: Vec<BasicBlock>,
    pub units_used: BTreeSet<String>,
    pub structured_loops: Vec<StructuredLoopHint>,
    pub abi_bindings: Vec<AbiParamBinding>,
    pub launch_reqs: LaunchRequirements,
    pub locations: IrLocationTable,
    pub sync_parities: BTreeMap<usize, SymExpr>,
    pub tma_transfers: Vec<TmaTransferRecord>,
}

impl CfgProgram {
    pub fn recompute_cfg_edges(&mut self) {
        let n = self.blocks.len();
        for b in &mut self.blocks {
            b.preds.clear();
            b.succs = b.term.successors();
        }
        for src in 0..n {
            let succs = self.blocks[src].succs.clone();
            for dst in succs {
                if dst < n && !self.blocks[dst].preds.contains(&src) {
                    self.blocks[dst].preds.push(src);
                }
            }
        }
    }
}
