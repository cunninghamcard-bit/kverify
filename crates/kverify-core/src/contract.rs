use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Map;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContractError {
    #[error("Failed reading contract '{path}': {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("JSON parse error in {ctx}: {message}")]
    Json { ctx: String, message: String },
    #[error("{0}")]
    Validation(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verdict {
    #[serde(rename = "PROVED")]
    Proved,
    #[serde(rename = "REFUTED")]
    Refuted,
    #[serde(rename = "UNKNOWN")]
    Unknown,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Proved => "PROVED",
            Verdict::Refuted => "REFUTED",
            Verdict::Unknown => "UNKNOWN",
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self {
            Verdict::Proved => 0,
            Verdict::Refuted => 1,
            Verdict::Unknown => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbiIntType {
    pub bits: u32,
    pub signed: bool,
}

impl AbiIntType {
    pub fn parse(spec: &str, ctx: &str) -> Result<Self, String> {
        let mut chars = spec.chars();
        let signed = match chars.next() {
            Some('i') => true,
            Some('u') => false,
            _ => {
                return Err(format!(
                    "Invalid ABI integer type '{}' in {} (expected i<bits> or u<bits>)",
                    spec, ctx
                ));
            }
        };
        let rest = chars.as_str();
        if rest.is_empty() || rest.starts_with('0') || !rest.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!(
                "Invalid ABI integer bitwidth '{}' in {}",
                spec, ctx
            ));
        }
        let bits = rest
            .parse::<u32>()
            .map_err(|_| format!("Out-of-range ABI integer bitwidth '{}' in {}", spec, ctx))?;
        if !(1..=64).contains(&bits) {
            return Err(format!(
                "ABI integer bitwidth {} in {} must lie in [1, 64]",
                bits, ctx
            ));
        }
        Ok(AbiIntType { bits, signed })
    }

    pub fn min_i128(&self) -> i128 {
        if self.signed {
            -(1i128 << (self.bits - 1))
        } else {
            0
        }
    }

    pub fn max_i128(&self) -> i128 {
        if self.signed {
            (1i128 << (self.bits - 1)) - 1
        } else {
            (1i128 << self.bits) - 1
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatValueDomain {
    Finite,
    NonNegativeFinite,
    PositiveFinite,
    LogProb,
    MaskedLogit,
}

impl FloatValueDomain {
    pub fn parse(spec: &str, ctx: &str) -> Result<Self, String> {
        match spec {
            "finite" => Ok(FloatValueDomain::Finite),
            "nonneg_finite" => Ok(FloatValueDomain::NonNegativeFinite),
            "positive_finite" => Ok(FloatValueDomain::PositiveFinite),
            "log_prob" => Ok(FloatValueDomain::LogProb),
            "masked_logit" => Ok(FloatValueDomain::MaskedLogit),
            _ => Err(format!(
                "Invalid float value_domain '{}' in {} (expected finite, nonneg_finite, positive_finite, log_prob, or masked_logit)",
                spec, ctx
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchAxisSpec {
    pub expr: String,
    pub abi_type: Option<AbiIntType>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchGridSpec {
    pub x: LaunchAxisSpec,
    pub y: Option<LaunchAxisSpec>,
    pub z: Option<LaunchAxisSpec>,
    pub ntid_x: Option<i64>,
    pub ntid_y: Option<i64>,
    pub ntid_z: Option<i64>,
    pub cluster_ctas: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarBinding {
    pub name: String,
    pub expr: String,
    pub abi_type: Option<AbiIntType>,
    pub value_domain: Option<FloatValueDomain>,
    pub max_abs_f32_bits: Option<u32>,
}

impl ScalarBinding {
    pub fn max_abs_f32(&self) -> Option<f32> {
        self.max_abs_f32_bits.map(f32::from_bits)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymDimBound {
    pub name: String,
    pub min_val: i64,
    pub max_val: i64,
    pub divisible_by: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexValueDomain {
    pub min_expr: String,
    pub max_exclusive_dim: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorBinding {
    pub name: String,
    pub access: String,
    pub elem_bytes: i64,
    pub total_elements_expr: String,
    pub logical_slice_bytes_per_block_expr: Option<String>,
    pub updated_slice_bytes_expr: Option<String>,
    pub must_read: Option<bool>,
    pub index_domain: Option<IndexValueDomain>,
    pub value_domain: Option<FloatValueDomain>,
    pub max_abs_f32_bits: Option<u32>,
}

impl TensorBinding {
    pub fn max_abs_f32(&self) -> Option<f32> {
        self.max_abs_f32_bits.map(f32::from_bits)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelContract {
    pub kernel_name: String,
    pub dim_order: Vec<String>,
    pub dims: BTreeMap<String, SymDimBound>,
    pub scalar_order: Vec<String>,
    pub scalar_bindings: BTreeMap<String, ScalarBinding>,
    pub block_dim_expr: String,
    pub launch_grid: Option<LaunchGridSpec>,
    pub threads_per_block: i64,
    pub tensor_order: Vec<String>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl KernelContract {
    pub fn has_nd_grid(&self) -> bool {
        self.launch_grid
            .as_ref()
            .is_some_and(|g| g.y.is_some() || g.z.is_some())
    }

    pub fn grid_x_expr(&self) -> &str {
        match &self.launch_grid {
            Some(g) => g.x.expr.as_str(),
            None => self.block_dim_expr.as_str(),
        }
    }

    pub fn grid_y_expr(&self) -> Option<&str> {
        self.launch_grid
            .as_ref()
            .and_then(|g| g.y.as_ref().map(|a| a.expr.as_str()))
    }

    pub fn grid_z_expr(&self) -> Option<&str> {
        self.launch_grid
            .as_ref()
            .and_then(|g| g.z.as_ref().map(|a| a.expr.as_str()))
    }

    pub fn scalar_expr(&self, key: &str) -> Option<&str> {
        self.scalar_bindings.get(key).map(|b| b.expr.as_str())
    }

    pub fn cluster_ctas(&self) -> i64 {
        self.launch_grid
            .as_ref()
            .and_then(|g| g.cluster_ctas)
            .map_or(1, |c| c.max(1))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTypedLaunchAxis {
    expr: String,
    abi_type: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawLaunchAxis {
    Expr(String),
    Typed(RawTypedLaunchAxis),
}

impl RawLaunchAxis {
    fn into_spec(self, ctx: &str) -> Result<LaunchAxisSpec, String> {
        match self {
            RawLaunchAxis::Expr(expr) => {
                if expr.trim().is_empty() {
                    return Err(format!("Empty launch axis expression in {}", ctx));
                }
                Ok(LaunchAxisSpec {
                    expr,
                    abi_type: None,
                })
            }
            RawLaunchAxis::Typed(t) => {
                if t.expr.trim().is_empty() {
                    return Err(format!("Empty launch axis expression in {}", ctx));
                }
                let abi_type = match t.abi_type {
                    None => None,
                    Some(s) => Some(AbiIntType::parse(&s, &format!("{}.abi_type", ctx))?),
                };
                Ok(LaunchAxisSpec {
                    expr: t.expr,
                    abi_type,
                })
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLaunchGrid {
    x: RawLaunchAxis,
    y: Option<RawLaunchAxis>,
    z: Option<RawLaunchAxis>,
    ntid_x: Option<i64>,
    ntid_y: Option<i64>,
    ntid_z: Option<i64>,
    cluster_ctas: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDimBound {
    min: i64,
    max: i64,
    divisible_by: i64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTypedScalarBinding {
    expr: String,
    abi_type: Option<String>,
    value_domain: Option<String>,
    max_abs: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawScalarBinding {
    Expr(String),
    Typed(RawTypedScalarBinding),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensorBinding {
    access: String,
    elem_bytes: i64,
    total_elements_expr: String,
    logical_slice_bytes_per_block_expr: Option<String>,
    updated_slice_bytes_expr: Option<String>,
    must_read: Option<bool>,
    index_domain: Option<IndexValueDomain>,
    value_domain: Option<String>,
    max_abs: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContract {
    kernel_name: String,
    dims: Map<String, serde_json::Value>,
    scalar_bindings: Option<Map<String, serde_json::Value>>,
    block_dim_expr: String,
    launch_grid: Option<RawLaunchGrid>,
    threads_per_block: i64,
    tensors: Map<String, serde_json::Value>,
}

fn parse_opt_max_abs(raw_val: Option<f64>, ctx: &str) -> Result<Option<u32>, String> {
    match raw_val {
        None => Ok(None),
        Some(v) => {
            if !v.is_finite() || v <= 0.0 || v > f64::from(f32::MAX) {
                return Err(format!(
                    "Invalid max_abs '{}' in {} (must lie in (0, {}])",
                    v,
                    ctx,
                    f32::MAX
                ));
            }
            let f = v as f32;
            if !f.is_finite() || f <= 0.0 {
                return Err(format!("Out-of-range f32 max_abs '{}' in {}", v, ctx));
            }
            Ok(Some(f.to_bits()))
        }
    }
}

fn check_opt_pos_int(val: Option<i64>, key: &str, ctx: &str) -> Result<Option<i64>, String> {
    match val {
        None => Ok(None),
        Some(n) => {
            if n < 1 {
                return Err(format!("{} must be >= 1 in {}", key, ctx));
            }
            Ok(Some(n))
        }
    }
}

fn is_reserved_launch_key(key: &str) -> bool {
    matches!(
        key,
        "grid_x" | "grid_y" | "grid_z" | "ntid_x" | "ntid_y" | "ntid_z"
    )
}

pub fn parse_contract_str(text: &str, ctx: &str) -> Result<KernelContract, String> {
    let raw: RawContract = serde_json::from_str(text).map_err(|e| {
        ContractError::Json {
            ctx: ctx.to_string(),
            message: e.to_string(),
        }
        .to_string()
    })?;

    if raw.block_dim_expr.trim().is_empty() {
        return Err(ContractError::Validation(format!(
            "block_dim_expr must not be empty in {}",
            ctx
        ))
        .to_string());
    }
    if raw.threads_per_block < 1 {
        return Err(ContractError::Validation(format!(
            "threads_per_block must be >= 1 in {}",
            ctx
        ))
        .to_string());
    }

    let launch_grid = match raw.launch_grid {
        None => None,
        Some(lg) => {
            let lg_ctx = format!("{}.launch_grid", ctx);
            let x = lg.x.into_spec(&format!("{}.x", lg_ctx))?;
            let y = match lg.y {
                None => None,
                Some(yv) => Some(yv.into_spec(&format!("{}.y", lg_ctx))?),
            };
            let z = match lg.z {
                None => None,
                Some(zv) => Some(zv.into_spec(&format!("{}.z", lg_ctx))?),
            };
            if y.is_none() && z.is_none() && x.expr.trim() != raw.block_dim_expr.trim() {
                return Err(format!(
                    "1D launch_grid.x ('{}') must match block_dim_expr ('{}') in {}",
                    x.expr, raw.block_dim_expr, lg_ctx
                ));
            }
            let ntid_x = check_opt_pos_int(lg.ntid_x, "ntid_x", &lg_ctx)?;
            let ntid_y = check_opt_pos_int(lg.ntid_y, "ntid_y", &lg_ctx)?;
            let ntid_z = check_opt_pos_int(lg.ntid_z, "ntid_z", &lg_ctx)?;
            let cluster_ctas = check_opt_pos_int(lg.cluster_ctas, "cluster_ctas", &lg_ctx)?;
            if ntid_x.is_some() || ntid_y.is_some() || ntid_z.is_some() {
                let nx = ntid_x.map_or(1, |v| v);
                let ny = ntid_y.map_or(1, |v| v);
                let nz = ntid_z.map_or(1, |v| v);
                let prod = nx
                    .checked_mul(ny)
                    .and_then(|p| p.checked_mul(nz))
                    .ok_or_else(|| format!("ntid product overflow in {}", lg_ctx))?;
                if raw.threads_per_block % prod != 0 {
                    return Err(format!(
                        "threads_per_block ({}) is not divisible by launch_grid ntid product ({}) in {}",
                        raw.threads_per_block, prod, lg_ctx
                    ));
                }
                if ntid_x.is_some()
                    && ntid_y.is_some()
                    && ntid_z.is_some()
                    && prod != raw.threads_per_block
                {
                    return Err(format!(
                        "Explicit 3D ntid product ({}) must equal threads_per_block ({}) in {}",
                        prod, raw.threads_per_block, lg_ctx
                    ));
                }
            }
            Some(LaunchGridSpec {
                x,
                y,
                z,
                ntid_x,
                ntid_y,
                ntid_z,
                cluster_ctas,
            })
        }
    };

    let mut dim_order = Vec::with_capacity(raw.dims.len());
    let mut dims = BTreeMap::new();
    for (d_name, d_val) in raw.dims {
        let d_ctx = format!("{}.dims.{}", ctx, d_name);
        let db: RawDimBound = serde_json::from_value(d_val).map_err(|e| {
            ContractError::Json {
                ctx: d_ctx.clone(),
                message: e.to_string(),
            }
            .to_string()
        })?;
        if db.min < 0 || db.max < db.min || db.divisible_by < 1 {
            return Err(format!("Invalid dimension bound in {}", d_ctx));
        }
        dim_order.push(d_name.clone());
        dims.insert(
            d_name.clone(),
            SymDimBound {
                name: d_name,
                min_val: db.min,
                max_val: db.max,
                divisible_by: db.divisible_by,
            },
        );
    }

    let mut scalar_order = Vec::new();
    let mut scalar_bindings = BTreeMap::new();
    if let Some(sb_map) = raw.scalar_bindings {
        for (s_name, s_val) in sb_map {
            if is_reserved_launch_key(&s_name) {
                return Err(format!(
                    "Launch geometry key '{}' in {} must be declared under launch_grid, not scalar_bindings",
                    s_name, ctx
                ));
            }
            let s_ctx = format!("{}.scalar_bindings.{}", ctx, s_name);
            let parsed_sb: RawScalarBinding = serde_json::from_value(s_val).map_err(|e| {
                ContractError::Json {
                    ctx: s_ctx.clone(),
                    message: e.to_string(),
                }
                .to_string()
            })?;
            let binding = match parsed_sb {
                RawScalarBinding::Expr(expr) => {
                    if expr.trim().is_empty() {
                        return Err(format!("Empty scalar binding expression in {}", s_ctx));
                    }
                    ScalarBinding {
                        name: s_name.clone(),
                        expr,
                        abi_type: None,
                        value_domain: None,
                        max_abs_f32_bits: None,
                    }
                }
                RawScalarBinding::Typed(t) => {
                    if t.expr.trim().is_empty() {
                        return Err(format!("Empty scalar binding expression in {}", s_ctx));
                    }
                    let abi_type = match t.abi_type {
                        None => None,
                        Some(s) => Some(AbiIntType::parse(&s, &format!("{}.abi_type", s_ctx))?),
                    };
                    let value_domain = match t.value_domain {
                        None => None,
                        Some(s) => Some(FloatValueDomain::parse(
                            &s,
                            &format!("{}.value_domain", s_ctx),
                        )?),
                    };
                    let max_abs_f32_bits =
                        parse_opt_max_abs(t.max_abs, &format!("{}.max_abs", s_ctx))?;
                    ScalarBinding {
                        name: s_name.clone(),
                        expr: t.expr,
                        abi_type,
                        value_domain,
                        max_abs_f32_bits,
                    }
                }
            };
            scalar_order.push(s_name.clone());
            scalar_bindings.insert(s_name, binding);
        }
    }

    let mut tensor_order = Vec::with_capacity(raw.tensors.len());
    let mut tensors = BTreeMap::new();
    for (t_name, t_val) in raw.tensors {
        let t_ctx = format!("{}.tensors.{}", ctx, t_name);
        let rt: RawTensorBinding = serde_json::from_value(t_val).map_err(|e| {
            ContractError::Json {
                ctx: t_ctx.clone(),
                message: e.to_string(),
            }
            .to_string()
        })?;
        if rt.access != "read_only" && rt.access != "write_only" && rt.access != "read_write" {
            return Err(format!(
                "Invalid tensor access '{}' in {}",
                rt.access, t_ctx
            ));
        }
        if rt.elem_bytes < 1 {
            return Err(format!("Invalid elem_bytes in {}", t_ctx));
        }
        if let Some(ref u) = rt.updated_slice_bytes_expr {
            if u.trim().is_empty() {
                return Err(format!("Empty updated_slice_bytes_expr in {}", t_ctx));
            }
        }
        let value_domain = match rt.value_domain {
            None => None,
            Some(s) => Some(FloatValueDomain::parse(
                &s,
                &format!("{}.value_domain", t_ctx),
            )?),
        };
        let max_abs_f32_bits = parse_opt_max_abs(rt.max_abs, &format!("{}.max_abs", t_ctx))?;
        tensor_order.push(t_name.clone());
        tensors.insert(
            t_name.clone(),
            TensorBinding {
                name: t_name,
                access: rt.access,
                elem_bytes: rt.elem_bytes,
                total_elements_expr: rt.total_elements_expr,
                logical_slice_bytes_per_block_expr: rt.logical_slice_bytes_per_block_expr,
                updated_slice_bytes_expr: rt.updated_slice_bytes_expr,
                must_read: rt.must_read,
                index_domain: rt.index_domain,
                value_domain,
                max_abs_f32_bits,
            },
        );
    }

    Ok(KernelContract {
        kernel_name: raw.kernel_name,
        dim_order,
        dims,
        scalar_order,
        scalar_bindings,
        block_dim_expr: raw.block_dim_expr,
        launch_grid,
        threads_per_block: raw.threads_per_block,
        tensor_order,
        tensors,
    })
}

pub fn load_contract(path: &Path) -> Result<KernelContract, String> {
    let text = fs::read_to_string(path).map_err(|e| {
        ContractError::Io {
            path: path.display().to_string(),
            source: e,
        }
        .to_string()
    })?;
    parse_contract_str(&text, &path.display().to_string())
}
