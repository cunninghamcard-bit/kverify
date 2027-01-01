use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::report::sha256_hex;

#[derive(Debug, Error)]
pub enum ArchSpecError {
    #[error("Failed reading hardware spec '{path}': {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("TOML parse error in {ctx}: {message}")]
    Toml { ctx: String, message: String },
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionModel {
    #[serde(rename = "simt_warp_specialized")]
    SimtWarpSpecialized,
    #[serde(rename = "decoupled_aic_aiv_1to2")]
    DecoupledAicAiv1To2,
    #[serde(rename = "hybrid_simd_simt_1to2")]
    HybridSimdSimt1To2,
    #[serde(rename = "unified_core")]
    UnifiedCore,
}

impl ExecutionModel {
    pub fn requires_same_phase_guard_symmetry(&self) -> bool {
        match self {
            ExecutionModel::SimtWarpSpecialized => false,
            ExecutionModel::DecoupledAicAiv1To2
            | ExecutionModel::HybridSimdSimt1To2
            | ExecutionModel::UnifiedCore => true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SemaphoreProtocol {
    #[serde(rename = "counting")]
    Counting,
    #[serde(rename = "cross_core_counting")]
    CrossCoreCounting,
    #[serde(rename = "mbarrier_phase_tx")]
    MbarrierPhaseTx,
    #[serde(rename = "barrier_sync")]
    BarrierSync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapacityUnit {
    #[serde(rename = "per_arrival")]
    PerArrival,
    #[serde(rename = "per_group")]
    PerGroup,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SramPoolSpec {
    pub name: String,
    pub physical_bytes: i64,
    pub user_allocatable_bytes: i64,
    pub alignment_bytes: i64,
    pub dynamic_lifecycle: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemaphoreSpec {
    pub name: String,
    pub protocol: SemaphoreProtocol,
    pub capacity_unit: CapacityUnit,
    pub arrival_multiplier: i64,
    pub max_capacity: i64,
    pub max_id: i64,
}

impl SemaphoreSpec {
    pub fn effective_arrival_capacity(&self) -> i64 {
        match self.capacity_unit {
            CapacityUnit::PerArrival => self.max_capacity,
            CapacityUnit::PerGroup => self.max_capacity * self.arrival_multiplier,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoherenceRule {
    pub space: String,
    pub unit_a: String,
    pub unit_b: String,
    pub required_primitive: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorMapHardwareSpec {
    pub max_rank: usize,
    pub max_box_dim: i64,
    pub max_elem_stride: i64,
    pub global_align_bytes: i64,
    pub box_align_bytes: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApproxF32RelPpbSpec {
    pub rsqrt: i64,
    pub rcp: i64,
    pub ex2: i64,
    pub lg2: i64,
    pub div: i64,
}

impl ApproxF32RelPpbSpec {
    pub fn rel_ppb_for_op(&self, op: &str) -> Option<i64> {
        let low = op.to_ascii_lowercase();
        if low.starts_with("rsqrt_approx") {
            Some(self.rsqrt)
        } else if low.starts_with("rcp_approx") {
            Some(self.rcp)
        } else if low.starts_with("ex2_approx") {
            Some(self.ex2)
        } else if low.starts_with("lg2_approx") {
            Some(self.lg2)
        } else if low.starts_with("div_approx") || low.starts_with("div_full") {
            Some(self.div)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareSpec {
    pub arch_id: String,
    pub raw_sha256: String,
    pub vendor: String,
    pub execution_model: ExecutionModel,
    pub physical_cores: i64,
    pub sub_cores_per_core: i64,
    pub warp_threads: i64,
    pub warp_group_threads: i64,
    pub vector_repeat_bytes: i64,
    pub dma_min_granularity_bytes: i64,
    pub dcache_line_bytes: i64,
    pub units: Vec<String>,
    pub issue_unit: Option<String>,
    pub thread_parallel_units: BTreeSet<String>,
    pub compute_engine_units: BTreeSet<String>,
    pub async_dma_units: BTreeSet<String>,
    pub reserved_crosscore_flags: BTreeSet<i64>,
    pub max_crosscore_flag_id: i64,
    pub max_repeat_times: i64,
    pub max_cluster_ctas: i64,
    pub sram_pools: BTreeMap<String, SramPoolSpec>,
    pub semaphores: BTreeMap<String, SemaphoreSpec>,
    pub coherence_rules: Vec<CoherenceRule>,
    pub tensor_map: Option<TensorMapHardwareSpec>,
    pub approx_f32_rel_ppb: Option<ApproxF32RelPpbSpec>,
}

impl HardwareSpec {
    pub fn sram_alignment(&self, space: &str) -> Option<i64> {
        self.sram_pools.get(space).map(|p| p.alignment_bytes)
    }

    pub fn is_thread_parallel_unit(&self, unit: &str) -> bool {
        self.thread_parallel_units.contains(unit)
    }

    pub fn is_async_dma_unit(&self, unit: &str) -> bool {
        self.async_dma_units.contains(unit)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSramPool {
    physical_bytes: i64,
    user_allocatable_bytes: i64,
    alignment_bytes: i64,
    dynamic_lifecycle: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSemaphore {
    protocol: SemaphoreProtocol,
    capacity_unit: CapacityUnit,
    arrival_multiplier: i64,
    max_capacity: i64,
    max_id: i64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHardwareSpec {
    arch_id: String,
    vendor: String,
    execution_model: ExecutionModel,
    physical_cores: i64,
    sub_cores_per_core: i64,
    warp_threads: i64,
    warp_group_threads: i64,
    vector_repeat_bytes: i64,
    dma_min_granularity_bytes: i64,
    dcache_line_bytes: i64,
    units: Vec<String>,
    issue_unit: Option<String>,
    thread_parallel_units: Vec<String>,
    compute_engine_units: Vec<String>,
    async_dma_units: Vec<String>,
    reserved_crosscore_flags: Vec<i64>,
    max_crosscore_flag_id: i64,
    max_repeat_times: i64,
    max_cluster_ctas: i64,
    pub sram: BTreeMap<String, RawSramPool>,
    pub semaphores: BTreeMap<String, RawSemaphore>,
    pub coherence_rules: Vec<CoherenceRule>,
    pub tensor_map: Option<TensorMapHardwareSpec>,
    pub approx_f32_rel_ppb: Option<ApproxF32RelPpbSpec>,
}

pub fn parse_hardware_spec_str(text: &str, ctx: &str) -> Result<HardwareSpec, String> {
    let raw: RawHardwareSpec = toml::from_str(text).map_err(|e| {
        ArchSpecError::Toml {
            ctx: ctx.to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;

    if raw.vendor != "ascend" && raw.vendor != "cuda" {
        return Err(ArchSpecError::Validation(format!(
            "Unsupported vendor '{}' in {}",
            raw.vendor, ctx
        ))
        .to_string());
    }
    if raw.physical_cores < 1
        || raw.sub_cores_per_core < 1
        || raw.warp_threads < 1
        || raw.warp_group_threads < raw.warp_threads
        || raw.warp_group_threads % raw.warp_threads != 0
        || raw.vector_repeat_bytes < 0
        || raw.dma_min_granularity_bytes < 1
        || raw.dcache_line_bytes < 1
        || raw.max_repeat_times < 0
        || raw.max_crosscore_flag_id < -1
        || raw.units.is_empty()
        || raw.sram.is_empty()
        || raw.semaphores.is_empty()
    {
        return Err(ArchSpecError::Validation(format!(
            "Invalid hardware numeric bounds or empty resource table in {}",
            ctx
        ))
        .to_string());
    }
    if raw.max_cluster_ctas < 1 {
        return Err(
            ArchSpecError::Validation(format!("Invalid max_cluster_ctas in {}", ctx)).to_string(),
        );
    }
    let mut all_units = BTreeSet::new();
    for u in &raw.units {
        if u.trim().is_empty() || !all_units.insert(u.clone()) {
            return Err(ArchSpecError::Validation(format!(
                "Empty or duplicate unit '{}' in units of {}",
                u, ctx
            ))
            .to_string());
        }
    }

    let mut partition_covered = BTreeSet::new();
    match (&raw.execution_model, &raw.issue_unit) {
        (ExecutionModel::SimtWarpSpecialized, Some(iu)) => {
            return Err(ArchSpecError::Validation(format!(
                "Unexpected issue_unit '{}' on SIMT execution model in {}",
                iu, ctx
            ))
            .to_string());
        }
        (ExecutionModel::SimtWarpSpecialized, None) => {}
        (_, None) => {
            return Err(ArchSpecError::Validation(format!(
                "Missing issue_unit on decoupled execution model in {}",
                ctx
            ))
            .to_string());
        }
        (_, Some(iu)) => {
            if !all_units.contains(iu) {
                return Err(ArchSpecError::Validation(format!(
                    "issue_unit '{}' not declared in units of {}",
                    iu, ctx
                ))
                .to_string());
            }
            partition_covered.insert(iu.clone());
        }
    }

    let mut thread_parallel_units = BTreeSet::new();
    for u in raw.thread_parallel_units {
        if !all_units.contains(&u)
            || !thread_parallel_units.insert(u.clone())
            || !partition_covered.insert(u.clone())
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid, duplicate, or overlapping thread_parallel_unit '{}' in {}",
                u, ctx
            ))
            .to_string());
        }
    }
    if raw.execution_model == ExecutionModel::SimtWarpSpecialized
        && thread_parallel_units.is_empty()
    {
        return Err(ArchSpecError::Validation(format!(
            "Empty thread_parallel_units on SIMT execution model in {}",
            ctx
        ))
        .to_string());
    }

    let mut compute_engine_units = BTreeSet::new();
    for u in raw.compute_engine_units {
        if !all_units.contains(&u)
            || !compute_engine_units.insert(u.clone())
            || !partition_covered.insert(u.clone())
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid, duplicate, or overlapping compute_engine_unit '{}' in {}",
                u, ctx
            ))
            .to_string());
        }
    }

    let mut async_dma_units = BTreeSet::new();
    for u in raw.async_dma_units {
        if !all_units.contains(&u)
            || !async_dma_units.insert(u.clone())
            || !partition_covered.insert(u.clone())
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid, duplicate, or overlapping async_dma_unit '{}' in {}",
                u, ctx
            ))
            .to_string());
        }
    }

    if partition_covered != all_units {
        return Err(ArchSpecError::Validation(format!(
            "Unit classification sets do not form an exact partition of units in {}",
            ctx
        ))
        .to_string());
    }

    let reserved_crosscore_flags: BTreeSet<i64> =
        raw.reserved_crosscore_flags.into_iter().collect();

    let mut sram_pools = BTreeMap::new();
    for (pool_name, pt) in raw.sram {
        if pt.physical_bytes < 1
            || pt.user_allocatable_bytes < 0
            || pt.user_allocatable_bytes > pt.physical_bytes
            || pt.alignment_bytes < 1
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid SRAM pool specification in {}.sram.{}",
                ctx, pool_name
            ))
            .to_string());
        }
        sram_pools.insert(
            pool_name.clone(),
            SramPoolSpec {
                name: pool_name,
                physical_bytes: pt.physical_bytes,
                user_allocatable_bytes: pt.user_allocatable_bytes,
                alignment_bytes: pt.alignment_bytes,
                dynamic_lifecycle: pt.dynamic_lifecycle,
            },
        );
    }

    let mut semaphores = BTreeMap::new();
    for (sem_name, st) in raw.semaphores {
        if st.max_capacity < 1
            || st.arrival_multiplier < 1
            || st.max_id < 0
            || st.max_capacity.checked_mul(st.arrival_multiplier).is_none()
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid semaphore capacity, arrival_multiplier, or max_id in {}.semaphores.{}",
                ctx, sem_name
            ))
            .to_string());
        }
        semaphores.insert(
            sem_name.clone(),
            SemaphoreSpec {
                name: sem_name,
                protocol: st.protocol,
                capacity_unit: st.capacity_unit,
                arrival_multiplier: st.arrival_multiplier,
                max_capacity: st.max_capacity,
                max_id: st.max_id,
            },
        );
    }

    for rule in &raw.coherence_rules {
        if (rule.space != "gm" && !sram_pools.contains_key(&rule.space))
            || !raw.units.contains(&rule.unit_a)
            || !raw.units.contains(&rule.unit_b)
            || rule.required_primitive.trim().is_empty()
        {
            return Err(ArchSpecError::Validation(format!(
                "Invalid coherence_rules entry in {}",
                ctx
            ))
            .to_string());
        }
    }
    let coherence_rules = raw.coherence_rules;
    if let Some(ref tm) = raw.tensor_map {
        if tm.max_rank == 0
            || tm.max_box_dim < 1
            || tm.max_elem_stride < 1
            || tm.global_align_bytes < 1
            || tm.box_align_bytes < 1
        {
            return Err(
                ArchSpecError::Validation(format!("Invalid tensor_map bounds in {}", ctx))
                    .to_string(),
            );
        }
    }
    if let Some(ref ap) = raw.approx_f32_rel_ppb {
        if ap.rsqrt < 1 || ap.rcp < 1 || ap.ex2 < 1 || ap.lg2 < 1 || ap.div < 1 {
            return Err(ArchSpecError::Validation(format!(
                "Invalid approx_f32_rel_ppb bounds in {}",
                ctx
            ))
            .to_string());
        }
    }

    Ok(HardwareSpec {
        arch_id: raw.arch_id,
        raw_sha256: sha256_hex(text.as_bytes()),
        vendor: raw.vendor,
        execution_model: raw.execution_model,
        physical_cores: raw.physical_cores,
        sub_cores_per_core: raw.sub_cores_per_core,
        warp_threads: raw.warp_threads,
        warp_group_threads: raw.warp_group_threads,
        vector_repeat_bytes: raw.vector_repeat_bytes,
        dma_min_granularity_bytes: raw.dma_min_granularity_bytes,
        dcache_line_bytes: raw.dcache_line_bytes,
        units: raw.units,
        issue_unit: raw.issue_unit,
        thread_parallel_units,
        compute_engine_units,
        async_dma_units,
        reserved_crosscore_flags,
        max_crosscore_flag_id: raw.max_crosscore_flag_id,
        max_repeat_times: raw.max_repeat_times,
        max_cluster_ctas: raw.max_cluster_ctas,
        sram_pools,
        semaphores,
        coherence_rules,
        tensor_map: raw.tensor_map,
        approx_f32_rel_ppb: raw.approx_f32_rel_ppb,
    })
}

pub fn load_hardware_spec(path: &Path) -> Result<HardwareSpec, String> {
    let text = fs::read_to_string(path).map_err(|e| {
        ArchSpecError::Io {
            path: path.display().to_string(),
            source: e,
        }
        .to_string()
    })?;
    parse_hardware_spec_str(&text, &path.display().to_string())
}

fn builtin_arch_toml(arch_id: &str) -> Option<&'static str> {
    match arch_id {
        "ascend_dav_c220" => Some(include_str!("../../../archs/ascend_dav_c220.toml")),
        "ascend_dav_c220_hivm" => Some(include_str!("../../../archs/ascend_dav_c220_hivm.toml")),
        "ascend_dav_c310" => Some(include_str!("../../../archs/ascend_dav_c310.toml")),
        "ascend_dav_m200" => Some(include_str!("../../../archs/ascend_dav_m200.toml")),
        "cuda_sm80" => Some(include_str!("../../../archs/cuda_sm80.toml")),
        "cuda_sm90a" => Some(include_str!("../../../archs/cuda_sm90a.toml")),
        "cuda_sm100a" => Some(include_str!("../../../archs/cuda_sm100a.toml")),
        "cuda_sm120" => Some(include_str!("../../../archs/cuda_sm120.toml")),
        _ => None,
    }
}

pub fn resolve_arch_spec(
    arch_or_path: &str,
    archs_dir: Option<&Path>,
) -> Result<HardwareSpec, String> {
    let direct = Path::new(arch_or_path);
    if direct.is_file() {
        return load_hardware_spec(direct);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = archs_dir {
        candidates.push(dir.join(format!("{}.toml", arch_or_path)));
    }
    if let Ok(env_dir) = std::env::var("KVERIFY_ARCHS_DIR") {
        candidates.push(PathBuf::from(env_dir).join(format!("{}.toml", arch_or_path)));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut anc = exe.parent();
        while let Some(p) = anc {
            let candidate = p.join("archs").join(format!("{}.toml", arch_or_path));
            if candidate.is_file() {
                return load_hardware_spec(&candidate);
            }
            anc = p.parent();
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut anc: Option<&Path> = Some(cwd.as_path());
        while let Some(p) = anc {
            candidates.push(p.join("archs").join(format!("{}.toml", arch_or_path)));
            anc = p.parent();
        }
    }
    for cand in candidates {
        if cand.is_file() {
            return load_hardware_spec(&cand);
        }
    }
    if let Some(embedded) = builtin_arch_toml(arch_or_path) {
        return parse_hardware_spec_str(embedded, &format!("builtin:{}.toml", arch_or_path));
    }
    Err(format!(
        "Hardware architecture specification '{}' not found",
        arch_or_path
    ))
}
