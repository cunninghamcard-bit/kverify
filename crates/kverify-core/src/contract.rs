use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::json_codec::{obj_check_keys, obj_get, obj_req, parse_json, JsonVal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Proved,
    Refuted,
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
            return Err(format!("Invalid ABI integer bitwidth '{}' in {}", spec, ctx));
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymDimBound {
    pub name: String,
    pub min_val: i64,
    pub max_val: i64,
    pub divisible_by: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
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

fn parse_launch_axis(val: &JsonVal, ctx: &str) -> Result<LaunchAxisSpec, String> {
    match val {
        JsonVal::Str(s) => {
            if s.trim().is_empty() {
                return Err(format!("Empty launch axis expression in {}", ctx));
            }
            Ok(LaunchAxisSpec {
                expr: s.clone(),
                abi_type: None,
            })
        }
        JsonVal::Obj(entries) => {
            obj_check_keys(entries, &["expr", "abi_type"], ctx)?;
            let expr = obj_req(entries, "expr", ctx)?.as_str()?.to_string();
            if expr.trim().is_empty() {
                return Err(format!("Empty launch axis expression in {}", ctx));
            }
            let abi_type = match obj_get(entries, "abi_type") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(AbiIntType::parse(
                    v.as_str()?,
                    &format!("{}.abi_type", ctx),
                )?),
            };
            Ok(LaunchAxisSpec { expr, abi_type })
        }
        _ => Err(format!(
            "Launch axis in {} must be an expression string or typed axis object",
            ctx
        )),
    }
}

fn parse_opt_pos_int(
    entries: &[(String, JsonVal)],
    key: &str,
    ctx: &str,
) -> Result<Option<i64>, String> {
    match obj_get(entries, key) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(v) => {
            let n = v.as_int()?;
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
    let root = parse_json(text)?;
    let obj = root.as_obj()?;
    obj_check_keys(
        obj,
        &[
            "kernel_name",
            "dims",
            "scalar_bindings",
            "block_dim_expr",
            "launch_grid",
            "threads_per_block",
            "tensors",
        ],
        ctx,
    )?;

    let kernel_name = obj_req(obj, "kernel_name", ctx)?.as_str()?.to_string();
    let block_dim_expr = obj_req(obj, "block_dim_expr", ctx)?.as_str()?.to_string();
    if block_dim_expr.trim().is_empty() {
        return Err(format!("block_dim_expr must not be empty in {}", ctx));
    }
    let threads_per_block = obj_req(obj, "threads_per_block", ctx)?.as_int()?;
    if threads_per_block < 1 {
        return Err(format!("threads_per_block must be >= 1 in {}", ctx));
    }

    let launch_grid = match obj_get(obj, "launch_grid") {
        None | Some(JsonVal::Null) => None,
        Some(lg_val) => {
            let lg_ctx = format!("{}.launch_grid", ctx);
            let lg_obj = lg_val.as_obj()?;
            obj_check_keys(
                lg_obj,
                &["x", "y", "z", "ntid_x", "ntid_y", "ntid_z", "cluster_ctas"],
                &lg_ctx,
            )?;
            let x = parse_launch_axis(obj_req(lg_obj, "x", &lg_ctx)?, &format!("{}.x", lg_ctx))?;
            let y = match obj_get(lg_obj, "y") {
                None | Some(JsonVal::Null) => None,
                Some(yv) => Some(parse_launch_axis(yv, &format!("{}.y", lg_ctx))?),
            };
            let z = match obj_get(lg_obj, "z") {
                None | Some(JsonVal::Null) => None,
                Some(zv) => Some(parse_launch_axis(zv, &format!("{}.z", lg_ctx))?),
            };
            if y.is_none() && z.is_none() && x.expr.trim() != block_dim_expr.trim() {
                return Err(format!(
                    "1D launch_grid.x ('{}') must match block_dim_expr ('{}') in {}",
                    x.expr, block_dim_expr, lg_ctx
                ));
            }
            let ntid_x = parse_opt_pos_int(lg_obj, "ntid_x", &lg_ctx)?;
            let ntid_y = parse_opt_pos_int(lg_obj, "ntid_y", &lg_ctx)?;
            let ntid_z = parse_opt_pos_int(lg_obj, "ntid_z", &lg_ctx)?;
            let cluster_ctas = parse_opt_pos_int(lg_obj, "cluster_ctas", &lg_ctx)?;
            if ntid_x.is_some() || ntid_y.is_some() || ntid_z.is_some() {
                let nx = ntid_x.map_or(1, |v| v);
                let ny = ntid_y.map_or(1, |v| v);
                let nz = ntid_z.map_or(1, |v| v);
                let prod = nx
                    .checked_mul(ny)
                    .and_then(|p| p.checked_mul(nz))
                    .ok_or_else(|| format!("ntid product overflow in {}", lg_ctx))?;
                if threads_per_block % prod != 0 {
                    return Err(format!(
                        "threads_per_block ({}) is not divisible by launch_grid ntid product ({}) in {}",
                        threads_per_block, prod, lg_ctx
                    ));
                }
                if ntid_x.is_some()
                    && ntid_y.is_some()
                    && ntid_z.is_some()
                    && prod != threads_per_block
                {
                    return Err(format!(
                        "Explicit 3D ntid product ({}) must equal threads_per_block ({}) in {}",
                        prod, threads_per_block, lg_ctx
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

    let dims_entries = obj_req(obj, "dims", ctx)?.as_obj()?;
    let mut dim_order = Vec::with_capacity(dims_entries.len());
    let mut dims = BTreeMap::new();
    for (d_name, d_val) in dims_entries {
        let d_ctx = format!("{}.dims.{}", ctx, d_name);
        let d_obj = d_val.as_obj()?;
        obj_check_keys(d_obj, &["min", "max", "divisible_by"], &d_ctx)?;
        let min_val = obj_req(d_obj, "min", &d_ctx)?.as_int()?;
        let max_val = obj_req(d_obj, "max", &d_ctx)?.as_int()?;
        let divisible_by = obj_req(d_obj, "divisible_by", &d_ctx)?.as_int()?;
        if min_val < 0 || max_val < min_val || divisible_by < 1 {
            return Err(format!("Invalid dimension bound in {}", d_ctx));
        }
        dim_order.push(d_name.clone());
        dims.insert(
            d_name.clone(),
            SymDimBound {
                name: d_name.clone(),
                min_val,
                max_val,
                divisible_by,
            },
        );
    }

    let mut scalar_order = Vec::new();
    let mut scalar_bindings = BTreeMap::new();
    if let Some(sb_val) = obj_get(obj, "scalar_bindings") {
        if !matches!(sb_val, JsonVal::Null) {
            for (s_name, s_val) in sb_val.as_obj()? {
                if is_reserved_launch_key(s_name) {
                    return Err(format!(
                        "Launch geometry key '{}' in {} must be declared under launch_grid, not scalar_bindings",
                        s_name, ctx
                    ));
                }
                let s_ctx = format!("{}.scalar_bindings.{}", ctx, s_name);
                let binding = match s_val {
                    JsonVal::Str(s) => {
                        if s.trim().is_empty() {
                            return Err(format!("Empty scalar binding expression in {}", s_ctx));
                        }
                        ScalarBinding {
                            name: s_name.clone(),
                            expr: s.clone(),
                            abi_type: None,
                            value_domain: None,
                        }
                    }
                    JsonVal::Obj(s_obj) => {
                        obj_check_keys(s_obj, &["expr", "abi_type", "value_domain"], &s_ctx)?;
                        let expr = obj_req(s_obj, "expr", &s_ctx)?.as_str()?.to_string();
                        if expr.trim().is_empty() {
                            return Err(format!("Empty scalar binding expression in {}", s_ctx));
                        }
                        let abi_type = match obj_get(s_obj, "abi_type") {
                            None | Some(JsonVal::Null) => None,
                            Some(v) => Some(AbiIntType::parse(
                                v.as_str()?,
                                &format!("{}.abi_type", s_ctx),
                            )?),
                        };
                        let value_domain = match obj_get(s_obj, "value_domain") {
                            None | Some(JsonVal::Null) => None,
                            Some(v) => Some(FloatValueDomain::parse(
                                v.as_str()?,
                                &format!("{}.value_domain", s_ctx),
                            )?),
                        };
                        ScalarBinding {
                            name: s_name.clone(),
                            expr,
                            abi_type,
                            value_domain,
                        }
                    }
                    _ => {
                        return Err(format!(
                            "Scalar binding '{}' in {} must be an expression string or typed binding object",
                            s_name, ctx
                        ));
                    }
                };
                scalar_order.push(s_name.clone());
                scalar_bindings.insert(s_name.clone(), binding);
            }
        }
    }

    let tensors_entries = obj_req(obj, "tensors", ctx)?.as_obj()?;
    let mut tensor_order = Vec::with_capacity(tensors_entries.len());
    let mut tensors = BTreeMap::new();
    for (t_name, t_val) in tensors_entries {
        let t_ctx = format!("{}.tensors.{}", ctx, t_name);
        let t_obj = t_val.as_obj()?;
        obj_check_keys(
            t_obj,
            &[
                "access",
                "elem_bytes",
                "total_elements_expr",
                "logical_slice_bytes_per_block_expr",
                "updated_slice_bytes_expr",
                "must_read",
                "index_domain",
                "value_domain",
            ],
            &t_ctx,
        )?;
        let access = obj_req(t_obj, "access", &t_ctx)?.as_str()?.to_string();
        if access != "read_only" && access != "write_only" && access != "read_write" {
            return Err(format!("Invalid tensor access '{}' in {}", access, t_ctx));
        }
        let elem_bytes = obj_req(t_obj, "elem_bytes", &t_ctx)?.as_int()?;
        if elem_bytes < 1 {
            return Err(format!("Invalid elem_bytes in {}", t_ctx));
        }
        let total_elements_expr = obj_req(t_obj, "total_elements_expr", &t_ctx)?
            .as_str()?
            .to_string();

        let logical_slice_bytes_per_block_expr =
            match obj_get(t_obj, "logical_slice_bytes_per_block_expr") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(v.as_str()?.to_string()),
            };

        let updated_slice_bytes_expr = match obj_get(t_obj, "updated_slice_bytes_expr") {
            None | Some(JsonVal::Null) => None,
            Some(v) => {
                let s = v.as_str()?.to_string();
                if s.trim().is_empty() {
                    return Err(format!("Empty updated_slice_bytes_expr in {}", t_ctx));
                }
                Some(s)
            }
        };

        let must_read = match obj_get(t_obj, "must_read") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Bool(b)) => Some(*b),
            Some(_) => return Err(format!("must_read must be a boolean in {}", t_ctx)),
        };

        let index_domain = match obj_get(t_obj, "index_domain") {
            None | Some(JsonVal::Null) => None,
            Some(dom_v) => {
                let dom_ctx = format!("{}.index_domain", t_ctx);
                let dom_obj = dom_v.as_obj()?;
                obj_check_keys(dom_obj, &["min_expr", "max_exclusive_dim"], &dom_ctx)?;
                Some(IndexValueDomain {
                    min_expr: obj_req(dom_obj, "min_expr", &dom_ctx)?.as_str()?.to_string(),
                    max_exclusive_dim: obj_req(dom_obj, "max_exclusive_dim", &dom_ctx)?
                        .as_str()?
                        .to_string(),
                })
            }
        };

        let value_domain = match obj_get(t_obj, "value_domain") {
            None | Some(JsonVal::Null) => None,
            Some(vd) => Some(FloatValueDomain::parse(
                vd.as_str()?,
                &format!("{}.value_domain", t_ctx),
            )?),
        };

        tensor_order.push(t_name.clone());
        tensors.insert(
            t_name.clone(),
            TensorBinding {
                name: t_name.clone(),
                access,
                elem_bytes,
                total_elements_expr,
                logical_slice_bytes_per_block_expr,
                updated_slice_bytes_expr,
                must_read,
                index_domain,
                value_domain,
            },
        );
    }

    Ok(KernelContract {
        kernel_name,
        dim_order,
        dims,
        scalar_order,
        scalar_bindings,
        block_dim_expr,
        launch_grid,
        threads_per_block,
        tensor_order,
        tensors,
    })
}

pub fn load_contract(path: &Path) -> Result<KernelContract, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading contract '{}': {}", path.display(), e))?;
    parse_contract_str(&text, &path.display().to_string())
}
