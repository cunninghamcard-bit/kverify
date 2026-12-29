use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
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
    pub max_capacity: i64,
    pub max_id: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoherenceRule {
    pub space: String,
    pub unit_a: String,
    pub unit_b: String,
    pub required_primitive: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareSpec {
    pub arch_id: String,
    pub vendor: String,
    pub execution_model: ExecutionModel,
    pub physical_cores: i64,
    pub sub_cores_per_core: i64,
    pub warp_threads: i64,
    pub vector_repeat_bytes: i64,
    pub dma_min_granularity_bytes: i64,
    pub dcache_line_bytes: i64,
    pub units: Vec<String>,
    pub thread_parallel_units: BTreeSet<String>,
    pub async_dma_units: BTreeSet<String>,
    pub reserved_crosscore_flags: BTreeSet<i64>,
    pub max_crosscore_flag_id: i64,
    pub max_repeat_times: i64,
    pub max_cluster_ctas: i64,
    pub sram_pools: BTreeMap<String, SramPoolSpec>,
    pub semaphores: BTreeMap<String, SemaphoreSpec>,
    pub coherence_rules: Vec<CoherenceRule>,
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
    vector_repeat_bytes: i64,
    dma_min_granularity_bytes: i64,
    dcache_line_bytes: i64,
    units: Vec<String>,
    thread_parallel_units: Vec<String>,
    async_dma_units: Vec<String>,
    reserved_crosscore_flags: Vec<i64>,
    max_crosscore_flag_id: i64,
    max_repeat_times: i64,
    max_cluster_ctas: i64,
    sram: BTreeMap<String, RawSramPool>,
    semaphores: BTreeMap<String, RawSemaphore>,
    coherence_rules: Option<Vec<CoherenceRule>>,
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
        || raw.vector_repeat_bytes < 0
        || raw.dma_min_granularity_bytes < 1
        || raw.dcache_line_bytes < 1
    {
        return Err(ArchSpecError::Validation(format!(
            "Invalid hardware numeric bounds in {}",
            ctx
        ))
        .to_string());
    }
    if raw.max_cluster_ctas < 1 {
        return Err(
            ArchSpecError::Validation(format!("Invalid max_cluster_ctas in {}", ctx)).to_string(),
        );
    }

    let mut thread_parallel_units = BTreeSet::new();
    for u in raw.thread_parallel_units {
        if !raw.units.contains(&u) {
            return Err(ArchSpecError::Validation(format!(
                "thread_parallel_unit '{}' not declared in units of {}",
                u, ctx
            ))
            .to_string());
        }
        thread_parallel_units.insert(u);
    }

    let mut async_dma_units = BTreeSet::new();
    for u in raw.async_dma_units {
        if !raw.units.contains(&u) {
            return Err(ArchSpecError::Validation(format!(
                "async_dma_unit '{}' not declared in units of {}",
                u, ctx
            ))
            .to_string());
        }
        async_dma_units.insert(u);
    }

    let reserved_crosscore_flags: BTreeSet<i64> =
        raw.reserved_crosscore_flags.into_iter().collect();

    let mut sram_pools = BTreeMap::new();
    for (pool_name, pt) in raw.sram {
        if pt.user_allocatable_bytes > pt.physical_bytes || pt.alignment_bytes < 1 {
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
        if st.max_capacity < 1 {
            return Err(ArchSpecError::Validation(format!(
                "Invalid semaphore capacity in {}.semaphores.{}",
                ctx, sem_name
            ))
            .to_string());
        }
        semaphores.insert(
            sem_name.clone(),
            SemaphoreSpec {
                name: sem_name,
                max_capacity: st.max_capacity,
                max_id: st.max_id,
            },
        );
    }

    let coherence_rules = match raw.coherence_rules {
        Some(rules) => rules,
        None => Vec::new(),
    };

    Ok(HardwareSpec {
        arch_id: raw.arch_id,
        vendor: raw.vendor,
        execution_model: raw.execution_model,
        physical_cores: raw.physical_cores,
        sub_cores_per_core: raw.sub_cores_per_core,
        warp_threads: raw.warp_threads,
        vector_repeat_bytes: raw.vector_repeat_bytes,
        dma_min_granularity_bytes: raw.dma_min_granularity_bytes,
        dcache_line_bytes: raw.dcache_line_bytes,
        units: raw.units,
        thread_parallel_units,
        async_dma_units,
        reserved_crosscore_flags,
        max_crosscore_flag_id: raw.max_crosscore_flag_id,
        max_repeat_times: raw.max_repeat_times,
        max_cluster_ctas: raw.max_cluster_ctas,
        sram_pools,
        semaphores,
        coherence_rules,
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
