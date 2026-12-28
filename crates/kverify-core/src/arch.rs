use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::toml_parser::{parse_toml, TomlVal};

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

#[derive(Debug, Clone, PartialEq, Eq)]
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
    pub execution_model: String,
    pub physical_cores: i64,
    pub sub_cores_per_core: i64,
    pub warp_threads: i64,
    pub vector_repeat_bytes: i64,
    pub dma_min_granularity_bytes: i64,
    pub dcache_line_bytes: i64,
    pub units: Vec<String>,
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
}

fn req_key<'a>(
    tbl: &'a BTreeMap<String, TomlVal>,
    key: &str,
    ctx: &str,
) -> Result<&'a TomlVal, String> {
    tbl.get(key)
        .ok_or_else(|| format!("Missing required TOML key '{}' in {}", key, ctx))
}

fn check_allowed_keys(
    tbl: &BTreeMap<String, TomlVal>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), String> {
    for k in tbl.keys() {
        if !allowed.iter().any(|a| *a == k.as_str()) {
            return Err(format!("Unknown TOML key '{}' in {}", k, ctx));
        }
    }
    Ok(())
}

pub fn parse_hardware_spec_str(text: &str, ctx: &str) -> Result<HardwareSpec, String> {
    let root = parse_toml(text)?;
    check_allowed_keys(
        &root,
        &[
            "arch_id",
            "vendor",
            "execution_model",
            "physical_cores",
            "sub_cores_per_core",
            "warp_threads",
            "vector_repeat_bytes",
            "dma_min_granularity_bytes",
            "dcache_line_bytes",
            "units",
            "reserved_crosscore_flags",
            "max_crosscore_flag_id",
            "max_repeat_times",
            "max_cluster_ctas",
            "sram",
            "semaphores",
            "coherence_rules",
        ],
        ctx,
    )?;

    let arch_id = req_key(&root, "arch_id", ctx)?.as_str()?.to_string();
    let vendor = req_key(&root, "vendor", ctx)?.as_str()?.to_string();
    if vendor != "ascend" && vendor != "cuda" {
        return Err(format!("Unsupported vendor '{}' in {}", vendor, ctx));
    }
    let execution_model = req_key(&root, "execution_model", ctx)?.as_str()?.to_string();
    let physical_cores = req_key(&root, "physical_cores", ctx)?.as_int()?;
    let sub_cores_per_core = req_key(&root, "sub_cores_per_core", ctx)?.as_int()?;
    let warp_threads = req_key(&root, "warp_threads", ctx)?.as_int()?;
    let vector_repeat_bytes = req_key(&root, "vector_repeat_bytes", ctx)?.as_int()?;
    let dma_min_granularity_bytes = req_key(&root, "dma_min_granularity_bytes", ctx)?.as_int()?;
    let dcache_line_bytes = req_key(&root, "dcache_line_bytes", ctx)?.as_int()?;
    if physical_cores < 1
        || sub_cores_per_core < 1
        || warp_threads < 1
        || vector_repeat_bytes < 0
        || dma_min_granularity_bytes < 1
    {
        return Err(format!("Invalid hardware numeric bounds in {}", ctx));
    }

    let units_arr = req_key(&root, "units", ctx)?.as_arr()?;
    let mut units = Vec::with_capacity(units_arr.len());
    for u in units_arr {
        units.push(u.as_str()?.to_string());
    }

    let flags_arr = req_key(&root, "reserved_crosscore_flags", ctx)?.as_arr()?;
    let mut reserved_crosscore_flags = BTreeSet::new();
    for f in flags_arr {
        reserved_crosscore_flags.insert(f.as_int()?);
    }

    let max_crosscore_flag_id = req_key(&root, "max_crosscore_flag_id", ctx)?.as_int()?;
    let max_repeat_times = req_key(&root, "max_repeat_times", ctx)?.as_int()?;
    let max_cluster_ctas = req_key(&root, "max_cluster_ctas", ctx)?.as_int()?;
    if max_cluster_ctas < 1 {
        return Err(format!("Invalid max_cluster_ctas in {}", ctx));
    }

    let sram_tbl = req_key(&root, "sram", ctx)?.as_table()?;
    let mut sram_pools = BTreeMap::new();
    for (pool_name, pool_val) in sram_tbl {
        let p_ctx = format!("{}.sram.{}", ctx, pool_name);
        let pt = pool_val.as_table()?;
        check_allowed_keys(
            pt,
            &[
                "physical_bytes",
                "user_allocatable_bytes",
                "alignment_bytes",
                "dynamic_lifecycle",
            ],
            &p_ctx,
        )?;
        let physical_bytes = req_key(pt, "physical_bytes", &p_ctx)?.as_int()?;
        let user_allocatable_bytes = req_key(pt, "user_allocatable_bytes", &p_ctx)?.as_int()?;
        let alignment_bytes = req_key(pt, "alignment_bytes", &p_ctx)?.as_int()?;
        let dynamic_lifecycle = req_key(pt, "dynamic_lifecycle", &p_ctx)?.as_bool()?;
        if user_allocatable_bytes > physical_bytes || alignment_bytes < 1 {
            return Err(format!("Invalid SRAM pool specification in {}", p_ctx));
        }
        sram_pools.insert(
            pool_name.clone(),
            SramPoolSpec {
                name: pool_name.clone(),
                physical_bytes,
                user_allocatable_bytes,
                alignment_bytes,
                dynamic_lifecycle,
            },
        );
    }

    let sem_tbl = req_key(&root, "semaphores", ctx)?.as_table()?;
    let mut semaphores = BTreeMap::new();
    for (sem_name, sem_val) in sem_tbl {
        let s_ctx = format!("{}.semaphores.{}", ctx, sem_name);
        let st = sem_val.as_table()?;
        check_allowed_keys(st, &["max_capacity", "max_id"], &s_ctx)?;
        let max_capacity = req_key(st, "max_capacity", &s_ctx)?.as_int()?;
        let max_id = req_key(st, "max_id", &s_ctx)?.as_int()?;
        if max_capacity < 1 {
            return Err(format!("Invalid semaphore capacity in {}", s_ctx));
        }
        semaphores.insert(
            sem_name.clone(),
            SemaphoreSpec {
                name: sem_name.clone(),
                max_capacity,
                max_id,
            },
        );
    }

    let mut coherence_rules = Vec::new();
    if let Some(cr_val) = root.get("coherence_rules") {
        for (idx, item) in cr_val.as_arr()?.iter().enumerate() {
            let c_ctx = format!("{}.coherence_rules[{}]", ctx, idx);
            let ct = item.as_table()?;
            check_allowed_keys(
                ct,
                &["space", "unit_a", "unit_b", "required_primitive"],
                &c_ctx,
            )?;
            coherence_rules.push(CoherenceRule {
                space: req_key(ct, "space", &c_ctx)?.as_str()?.to_string(),
                unit_a: req_key(ct, "unit_a", &c_ctx)?.as_str()?.to_string(),
                unit_b: req_key(ct, "unit_b", &c_ctx)?.as_str()?.to_string(),
                required_primitive: req_key(ct, "required_primitive", &c_ctx)?
                    .as_str()?
                    .to_string(),
            });
        }
    }

    Ok(HardwareSpec {
        arch_id,
        vendor,
        execution_model,
        physical_cores,
        sub_cores_per_core,
        warp_threads,
        vector_repeat_bytes,
        dma_min_granularity_bytes,
        dcache_line_bytes,
        units,
        reserved_crosscore_flags,
        max_crosscore_flag_id,
        max_repeat_times,
        max_cluster_ctas,
        sram_pools,
        semaphores,
        coherence_rules,
    })
}

pub fn load_hardware_spec(path: &Path) -> Result<HardwareSpec, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading hardware spec '{}': {}", path.display(), e))?;
    parse_hardware_spec_str(&text, &path.display().to_string())
}

pub fn resolve_arch_spec(arch_or_path: &str, archs_dir: Option<&Path>) -> Result<HardwareSpec, String> {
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
    Err(format!(
        "Hardware architecture specification '{}' not found",
        arch_or_path
    ))
}
