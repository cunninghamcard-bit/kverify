use std::collections::{BTreeMap, BTreeSet};

use kverify_core::report::{AbiParamBinding, SliceStats};
use kverify_ir::cfg::{
    BlockId, CoreRole, IrLocationTable, LaunchRequirements, LifecycleKind, MemKind, SyncKind,
};
use kverify_ir::expr::{BoolExpr, SymExpr, ValueExpr};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopDimension {
    pub loop_idx: usize,
    pub header: BlockId,
    pub depth: usize,
    pub parent_loop: Option<usize>,
    pub iv_name: String,
    pub lower_bound: SymExpr,
    pub trip_count: SymExpr,
    pub step: i64,
    pub stage_modulus: i64,
    pub body_blocks: BTreeSet<BlockId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseTag {
    Prologue,
    LoopBody(usize),
    Epilogue,
    StraightLine,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredCastObligation {
    pub seq_order: usize,
    pub block_id: BlockId,
    pub site: String,
    pub expr: SymExpr,
    pub bits: u32,
    pub signed: bool,
    pub guard: BoolExpr,
    pub pre_peer_wait_guard: BoolExpr,
    pub active_loops: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredMemOp {
    pub seq_order: usize,
    pub op_id: usize,
    pub block_id: BlockId,
    pub phase: PhaseTag,
    pub active_loops: Vec<usize>,
    pub unit: String,
    pub kind: MemKind,
    pub space: String,
    pub buffer: String,
    pub logical_lo: SymExpr,
    pub logical_hi: SymExpr,
    pub physical_lo: SymExpr,
    pub physical_hi: SymExpr,
    pub alignment_req: i64,
    pub guard: BoolExpr,
    pub pre_peer_wait_guard: BoolExpr,
    pub dcci_covered: bool,
    pub proxy_fenced: bool,
    pub value_expr: Option<ValueExpr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredSyncOp {
    pub seq_order: usize,
    pub op_id: usize,
    pub block_id: BlockId,
    pub phase: PhaseTag,
    pub active_loops: Vec<usize>,
    pub kind: SyncKind,
    pub src_unit: String,
    pub dst_unit: String,
    pub channel: String,
    pub slot_index: Option<SymExpr>,
    pub sem_class: String,
    pub flag_id: i64,
    pub mode_id: i64,
    pub step_lag: i64,
    pub guard: BoolExpr,
    pub pre_peer_wait_guard: BoolExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredLifecycleOp {
    pub seq_order: usize,
    pub op_id: usize,
    pub block_id: BlockId,
    pub phase: PhaseTag,
    pub active_loops: Vec<usize>,
    pub kind: LifecycleKind,
    pub unit: String,
    pub space: String,
    pub target: String,
    pub slot_index: Option<SymExpr>,
    pub byte_len: Option<SymExpr>,
    pub mode_id: i64,
    pub guard: BoolExpr,
    pub pre_peer_wait_guard: BoolExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredValOp {
    pub seq_order: usize,
    pub block_id: BlockId,
    pub phase: PhaseTag,
    pub active_loops: Vec<usize>,
    pub dst: String,
    pub guard: BoolExpr,
    pub pre_peer_wait_guard: BoolExpr,
    pub value_expr: ValueExpr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredTmaTransfer {
    pub op_id: usize,
    pub block_id: BlockId,
    pub phase: PhaseTag,
    pub active_loops: Vec<usize>,
    pub guard: BoolExpr,
    pub tensor: String,
    pub is_write: bool,
    pub rank: usize,
    pub coords: Vec<SymExpr>,
    pub smem_buffer: Option<String>,
    pub smem_offset: Option<SymExpr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedKernel {
    pub name: String,
    pub frontend: String,
    pub core_role: CoreRole,
    pub units_used: BTreeSet<String>,
    pub abi_bindings: Vec<AbiParamBinding>,
    pub launch_reqs: LaunchRequirements,
    pub loops: Vec<LoopDimension>,
    pub prologue_peel_depth: i64,
    pub epilogue_drain_depth: i64,
    pub mem_ops: Vec<LoweredMemOp>,
    pub sync_ops: Vec<LoweredSyncOp>,
    pub sync_parities: BTreeMap<usize, SymExpr>,
    pub lifecycle_ops: Vec<LoweredLifecycleOp>,
    pub tma_transfers: Vec<LoweredTmaTransfer>,
    pub cast_obligations: Vec<LoweredCastObligation>,
    pub val_ops: Vec<LoweredValOp>,
    pub uses_global_barrier: bool,
    pub has_unresolved_peer_sync: bool,
    pub unsupported_reasons: Vec<String>,
    pub slice_stats: SliceStats,
    pub locations: IrLocationTable,
    pub f2i_sources: BTreeMap<String, ValueExpr>,
}
