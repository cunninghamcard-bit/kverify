use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::marker::PhantomData;
use std::path::Path;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApproxSemantics {
    #[serde(rename = "independent_error_band")]
    IndependentErrorBand,
    #[serde(rename = "shared_deterministic")]
    SharedDeterministic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RacePolicy {
    #[serde(rename = "strict")]
    Strict,
    #[serde(rename = "allow_identical_aligned_writes")]
    AllowIdenticalAlignedWrites,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbiBindingMode {
    #[serde(rename = "typed")]
    Typed,
    #[serde(rename = "raw_bytes")]
    RawBytes,
    #[serde(rename = "strict_explicit")]
    StrictExplicit,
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
pub enum FloatScalarValue {
    ConstantBits(u32),
    Symbol(String),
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
    pub min_abs_f32_bits: Option<u32>,
    pub raw_bits: Option<u64>,
}

impl ScalarBinding {
    pub fn max_abs_f32(&self) -> Option<f32> {
        self.max_abs_f32_bits.map(f32::from_bits)
    }

    pub fn min_abs_f32(&self) -> Option<f32> {
        self.min_abs_f32_bits.map(f32::from_bits)
    }

    pub fn has_float_constraints(&self) -> bool {
        self.value_domain.is_some()
            || self.max_abs_f32_bits.is_some()
            || self.min_abs_f32_bits.is_some()
    }

    pub fn resolve_f32_value(
        &self,
        dims: &BTreeMap<String, SymDimBound>,
        ctx: &str,
    ) -> Result<FloatScalarValue, String> {
        if let Some(rb) = self.raw_bits {
            if rb > u64::from(u32::MAX) {
                return Err(format!(
                    "raw_bits 0x{:x} exceeds 32-bit float width in {}",
                    rb, ctx
                ));
            }
            let bits = rb as u32;
            validate_f32_bits_in_domain(
                bits,
                self.value_domain,
                self.min_abs_f32_bits,
                self.max_abs_f32_bits,
                ctx,
            )?;
            return Ok(FloatScalarValue::ConstantBits(bits));
        }
        let tok = self.expr.trim();
        if (tok.starts_with("0f") || tok.starts_with("0F")) && tok.len() == 10 {
            let bits = u32::from_str_radix(&tok[2..], 16)
                .map_err(|_| format!("Invalid hex float literal '{}' in {}", tok, ctx))?;
            validate_f32_bits_in_domain(
                bits,
                self.value_domain,
                self.min_abs_f32_bits,
                self.max_abs_f32_bits,
                ctx,
            )?;
            return Ok(FloatScalarValue::ConstantBits(bits));
        }
        if tok.eq_ignore_ascii_case("inf") || tok.eq_ignore_ascii_case("+inf") {
            let bits = f32::INFINITY.to_bits();
            validate_f32_bits_in_domain(
                bits,
                self.value_domain,
                self.min_abs_f32_bits,
                self.max_abs_f32_bits,
                ctx,
            )?;
            return Ok(FloatScalarValue::ConstantBits(bits));
        }
        if tok.eq_ignore_ascii_case("-inf") {
            let bits = f32::NEG_INFINITY.to_bits();
            validate_f32_bits_in_domain(
                bits,
                self.value_domain,
                self.min_abs_f32_bits,
                self.max_abs_f32_bits,
                ctx,
            )?;
            return Ok(FloatScalarValue::ConstantBits(bits));
        }
        if is_symbolic_ident(tok) {
            if dims.contains_key(tok) {
                return Err(format!(
                    "Float scalar binding '{}' cannot reference integer dimension '{}' in {}",
                    self.name, tok, ctx
                ));
            }
            validate_f32_symbolic_domain_nonempty(
                self.value_domain,
                self.min_abs_f32_bits,
                self.max_abs_f32_bits,
                ctx,
            )?;
            return Ok(FloatScalarValue::Symbol(tok.to_string()));
        }
        let parsed = tok
            .parse::<f32>()
            .map_err(|_| format!("Invalid float scalar expression '{}' in {}", self.expr, ctx))?;
        if !parsed.is_finite() {
            return Err(format!(
                "Float scalar literal '{}' overflows finite f32 range in {}",
                self.expr, ctx
            ));
        }
        if decimal_token_has_nonzero_digit(tok) && parsed == 0.0 {
            return Err(format!(
                "Non-zero float scalar literal '{}' underflows f32 subnormal precision in {}",
                self.expr, ctx
            ));
        }
        let bits = parsed.to_bits();
        validate_f32_bits_in_domain(
            bits,
            self.value_domain,
            self.min_abs_f32_bits,
            self.max_abs_f32_bits,
            ctx,
        )?;
        Ok(FloatScalarValue::ConstantBits(bits))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymDimBound {
    pub name: String,
    pub min_val: i64,
    pub max_val: i64,
    pub divisible_by: i64,
}

impl SymDimBound {
    pub fn first_valid_point(&self) -> Option<i64> {
        let min_i = i128::from(self.min_val);
        let max_i = i128::from(self.max_val);
        let div_i = i128::from(self.divisible_by);
        if div_i < 1 || max_i < min_i {
            return None;
        }
        let rem = min_i.rem_euclid(div_i);
        let first = if rem == 0 {
            min_i
        } else {
            min_i + (div_i - rem)
        };
        if first <= max_i {
            i64::try_from(first).ok()
        } else {
            None
        }
    }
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
    pub min_abs_f32_bits: Option<u32>,
    pub param_index: Option<usize>,
    pub param_offset: Option<i64>,
    pub tma_box_bytes_expr: Option<String>,
}

impl TensorBinding {
    pub fn max_abs_f32(&self) -> Option<f32> {
        self.max_abs_f32_bits.map(f32::from_bits)
    }

    pub fn min_abs_f32(&self) -> Option<f32> {
        self.min_abs_f32_bits.map(f32::from_bits)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContractProvenance {
    pub build_id: String,
    pub source_sha256: Option<String>,
    pub ir_sha256: Option<String>,
    pub compiler: Option<String>,
    pub compile_options: Vec<String>,
    pub signature: Vec<String>,
    pub specialization_constants: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservedTensorLayout {
    pub dtype: String,
    pub elem_bytes: i64,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub storage_offset_elems: i64,
    pub total_storage_elems: i64,
    pub alias_group: Option<String>,
    pub access: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservedScalarValue {
    pub dtype: String,
    pub int_value: Option<i64>,
    pub raw_bits_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservedTmaDescriptor {
    pub elem_bytes: i64,
    pub global_dims: Vec<i64>,
    pub global_strides_bytes: Vec<i64>,
    pub box_dims: Vec<i64>,
    pub elem_strides: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObservedLaunchRecord {
    pub build_id: String,
    pub grid: [i64; 3],
    pub block: [i64; 3],
    pub dynamic_shared_mem_bytes: Option<i64>,
    pub tensors: BTreeMap<String, ObservedTensorLayout>,
    pub scalars: BTreeMap<String, ObservedScalarValue>,
    pub tma_descriptors: BTreeMap<String, ObservedTmaDescriptor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputToleranceSpec {
    pub atol_bits: u64,
    pub rtol_bits: u64,
    pub symmetric: bool,
}

impl OutputToleranceSpec {
    pub fn atol(&self) -> f64 {
        f64::from_bits(self.atol_bits)
    }

    pub fn rtol(&self) -> f64 {
        f64::from_bits(self.rtol_bits)
    }

    pub fn is_nonzero(&self) -> bool {
        self.atol() > 0.0 || self.rtol() > 0.0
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
    pub approx_semantics: Option<ApproxSemantics>,
    pub race_policy: Option<RacePolicy>,
    pub abi_mode: Option<AbiBindingMode>,
    pub dynamic_shared_mem_bytes_expr: Option<String>,
    pub provenance: Option<ContractProvenance>,
    pub observed_launches: Vec<ObservedLaunchRecord>,
    pub output_tolerances: BTreeMap<String, OutputToleranceSpec>,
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

    pub fn cluster_ctas(&self) -> Option<i64> {
        self.launch_grid.as_ref().and_then(|g| g.cluster_ctas)
    }
}

#[derive(Debug)]
struct OrderedEntries<V>(Vec<(String, V)>);

impl<'de, V> Deserialize<'de> for OrderedEntries<V>
where
    V: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedMapVisitor<V>(PhantomData<V>);

        impl<'de, V> Visitor<'de> for OrderedMapVisitor<V>
        where
            V: Deserialize<'de>,
        {
            type Value = OrderedEntries<V>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object with unique keys")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                let mut seen = BTreeSet::new();
                while let Some((k, v)) = access.next_entry::<String, V>()? {
                    if !seen.insert(k.clone()) {
                        return Err(de::Error::custom(format!("duplicate JSON key '{}'", k)));
                    }
                    entries.push((k, v));
                }
                Ok(OrderedEntries(entries))
            }
        }

        deserializer.deserialize_map(OrderedMapVisitor(PhantomData))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTypedLaunchAxis {
    expr: String,
    abi_type: Option<String>,
}

#[derive(Debug)]
enum RawLaunchAxis {
    Expr(String),
    Typed(RawTypedLaunchAxis),
}

impl<'de> Deserialize<'de> for RawLaunchAxis {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AxisVisitor;

        impl<'de> Visitor<'de> for AxisVisitor {
            type Value = RawLaunchAxis;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string expression or typed launch axis object")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawLaunchAxis::Expr(v.to_string()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawLaunchAxis::Expr(v))
            }

            fn visit_map<M>(self, map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let typed =
                    RawTypedLaunchAxis::deserialize(de::value::MapAccessDeserializer::new(map))?;
                Ok(RawLaunchAxis::Typed(typed))
            }
        }

        deserializer.deserialize_any(AxisVisitor)
    }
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
    max_abs: Option<serde_json::Number>,
    min_abs: Option<serde_json::Number>,
    raw_bits: Option<String>,
}

#[derive(Debug)]
enum RawScalarBinding {
    Expr(String),
    Typed(RawTypedScalarBinding),
}

impl<'de> Deserialize<'de> for RawScalarBinding {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ScalarVisitor;

        impl<'de> Visitor<'de> for ScalarVisitor {
            type Value = RawScalarBinding;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string expression or typed scalar binding object")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawScalarBinding::Expr(v.to_string()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(RawScalarBinding::Expr(v))
            }

            fn visit_map<M>(self, map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let typed =
                    RawTypedScalarBinding::deserialize(de::value::MapAccessDeserializer::new(map))?;
                Ok(RawScalarBinding::Typed(typed))
            }
        }

        deserializer.deserialize_any(ScalarVisitor)
    }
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
    max_abs: Option<serde_json::Number>,
    min_abs: Option<serde_json::Number>,
    param_index: Option<usize>,
    param_offset: Option<i64>,
    tma_box_bytes_expr: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContractProvenance {
    build_id: String,
    source_sha256: Option<String>,
    ir_sha256: Option<String>,
    compiler: Option<String>,
    compile_options: Option<Vec<String>>,
    signature: Option<Vec<String>>,
    specialization_constants: Option<OrderedEntries<serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawObservedTensorLayout {
    dtype: String,
    elem_bytes: i64,
    shape: Vec<i64>,
    strides: Vec<i64>,
    storage_offset_elems: i64,
    total_storage_elems: i64,
    alias_group: Option<String>,
    access: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawObservedScalarValue {
    dtype: String,
    int_value: Option<i64>,
    raw_bits_hex: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawObservedTmaDescriptor {
    elem_bytes: i64,
    global_dims: Vec<i64>,
    global_strides_bytes: Vec<i64>,
    box_dims: Vec<i64>,
    elem_strides: Vec<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawObservedLaunchRecord {
    build_id: String,
    grid: [i64; 3],
    block: [i64; 3],
    dynamic_shared_mem_bytes: Option<i64>,
    tensors: OrderedEntries<RawObservedTensorLayout>,
    scalars: Option<OrderedEntries<RawObservedScalarValue>>,
    tma_descriptors: Option<OrderedEntries<RawObservedTmaDescriptor>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOutputToleranceSpec {
    atol: serde_json::Number,
    rtol: serde_json::Number,
    symmetric: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLaunchTraceBundle {
    kernel_name: String,
    provenance: RawContractProvenance,
    observed_launches: Vec<RawObservedLaunchRecord>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawContract {
    kernel_name: String,
    dims: OrderedEntries<RawDimBound>,
    scalar_bindings: Option<OrderedEntries<RawScalarBinding>>,
    block_dim_expr: String,
    launch_grid: Option<RawLaunchGrid>,
    threads_per_block: i64,
    tensors: OrderedEntries<RawTensorBinding>,
    approx_semantics: Option<ApproxSemantics>,
    race_policy: Option<RacePolicy>,
    abi_mode: Option<AbiBindingMode>,
    dynamic_shared_mem_bytes_expr: Option<String>,
    provenance: Option<RawContractProvenance>,
    observed_launches: Option<Vec<RawObservedLaunchRecord>>,
    output_tolerances: Option<OrderedEntries<RawOutputToleranceSpec>>,
}

fn validate_sha256_opt(opt: &Option<String>, ctx: &str) -> Result<(), String> {
    if let Some(ref s) = opt {
        if s.len() != 64 || !s.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!(
                "Invalid 64-character hex SHA-256 digest '{}' in {}",
                s, ctx
            ));
        }
    }
    Ok(())
}

fn parse_provenance(raw: RawContractProvenance, ctx: &str) -> Result<ContractProvenance, String> {
    let p_ctx = format!("{}.provenance", ctx);
    if raw.build_id.trim().is_empty() {
        return Err(format!("Empty provenance build_id in {}", p_ctx));
    }
    validate_sha256_opt(&raw.source_sha256, &format!("{}.source_sha256", p_ctx))?;
    validate_sha256_opt(&raw.ir_sha256, &format!("{}.ir_sha256", p_ctx))?;
    let compile_options = match raw.compile_options {
        Some(v) => v,
        None => Vec::new(),
    };
    let signature = match raw.signature {
        Some(v) => v,
        None => Vec::new(),
    };
    let mut specialization_constants = BTreeMap::new();
    if let Some(sc) = raw.specialization_constants {
        for (k, v) in sc.0 {
            if k.trim().is_empty() {
                return Err(format!("Empty specialization constant name in {}", p_ctx));
            }
            specialization_constants.insert(k, v);
        }
    }
    Ok(ContractProvenance {
        build_id: raw.build_id,
        source_sha256: raw.source_sha256,
        ir_sha256: raw.ir_sha256,
        compiler: raw.compiler,
        compile_options,
        signature,
        specialization_constants,
    })
}

fn parse_observed_launch(
    raw: RawObservedLaunchRecord,
    expected_build_id: Option<&str>,
    ctx: &str,
) -> Result<ObservedLaunchRecord, String> {
    if raw.build_id.trim().is_empty() {
        return Err(format!("Empty build_id in {}", ctx));
    }
    if let Some(exp) = expected_build_id {
        if raw.build_id != exp {
            return Err(format!(
                "Observed launch build_id '{}' does not match provenance build_id '{}' in {}",
                raw.build_id, exp, ctx
            ));
        }
    }
    for (ax, &g) in ["x", "y", "z"].iter().zip(raw.grid.iter()) {
        if g < 1 {
            return Err(format!(
                "Observed launch grid.{} ({}) must be >= 1 in {}",
                ax, g, ctx
            ));
        }
    }
    for (ax, &b) in ["x", "y", "z"].iter().zip(raw.block.iter()) {
        if b < 1 {
            return Err(format!(
                "Observed launch block.{} ({}) must be >= 1 in {}",
                ax, b, ctx
            ));
        }
    }
    if let Some(smem) = raw.dynamic_shared_mem_bytes {
        if smem < 0 {
            return Err(format!("Negative dynamic_shared_mem_bytes in {}", ctx));
        }
    }
    let mut tensors = BTreeMap::new();
    for (tname, rt) in raw.tensors.0 {
        let t_ctx = format!("{}.tensors.{}", ctx, tname);
        if rt.dtype.trim().is_empty() {
            return Err(format!("Empty dtype in {}", t_ctx));
        }
        if rt.elem_bytes < 1 {
            return Err(format!("Invalid elem_bytes in {}", t_ctx));
        }
        if rt.shape.len() != rt.strides.len() {
            return Err(format!(
                "Mismatched shape rank ({}) and strides rank ({}) in {}",
                rt.shape.len(),
                rt.strides.len(),
                t_ctx
            ));
        }
        if rt.shape.iter().any(|&d| d < 0) {
            return Err(format!("Negative dimension in shape of {}", t_ctx));
        }
        if rt.storage_offset_elems < 0 || rt.total_storage_elems < 0 {
            return Err(format!("Negative storage extent in {}", t_ctx));
        }
        if let Some(ref acc) = rt.access {
            if acc != "read_only" && acc != "write_only" && acc != "read_write" {
                return Err(format!(
                    "Invalid observed tensor access '{}' in {}",
                    acc, t_ctx
                ));
            }
        }
        tensors.insert(
            tname,
            ObservedTensorLayout {
                dtype: rt.dtype,
                elem_bytes: rt.elem_bytes,
                shape: rt.shape,
                strides: rt.strides,
                storage_offset_elems: rt.storage_offset_elems,
                total_storage_elems: rt.total_storage_elems,
                alias_group: rt.alias_group,
                access: rt.access,
            },
        );
    }
    let mut scalars = BTreeMap::new();
    if let Some(raw_sc) = raw.scalars {
        for (sname, rs) in raw_sc.0 {
            let s_ctx = format!("{}.scalars.{}", ctx, sname);
            if rs.dtype.trim().is_empty() {
                return Err(format!("Empty scalar dtype in {}", s_ctx));
            }
            if rs.int_value.is_none() && rs.raw_bits_hex.is_none() {
                return Err(format!(
                    "Observed scalar must record int_value or raw_bits_hex in {}",
                    s_ctx
                ));
            }
            let _ = parse_opt_raw_bits(rs.raw_bits_hex.clone(), &s_ctx)?;
            scalars.insert(
                sname,
                ObservedScalarValue {
                    dtype: rs.dtype,
                    int_value: rs.int_value,
                    raw_bits_hex: rs.raw_bits_hex,
                },
            );
        }
    }
    let mut tma_descriptors = BTreeMap::new();
    if let Some(raw_tma) = raw.tma_descriptors {
        for (dname, rd) in raw_tma.0 {
            let d_ctx = format!("{}.tma_descriptors.{}", ctx, dname);
            if rd.elem_bytes < 1
                || rd.global_dims.is_empty()
                || rd.global_dims.len() != rd.box_dims.len()
                || rd.global_dims.len() != rd.elem_strides.len()
            {
                return Err(format!(
                    "Invalid TMA descriptor rank or elem_bytes in {}",
                    d_ctx
                ));
            }
            tma_descriptors.insert(
                dname,
                ObservedTmaDescriptor {
                    elem_bytes: rd.elem_bytes,
                    global_dims: rd.global_dims,
                    global_strides_bytes: rd.global_strides_bytes,
                    box_dims: rd.box_dims,
                    elem_strides: rd.elem_strides,
                },
            );
        }
    }
    Ok(ObservedLaunchRecord {
        build_id: raw.build_id,
        grid: raw.grid,
        block: raw.block,
        dynamic_shared_mem_bytes: raw.dynamic_shared_mem_bytes,
        tensors,
        scalars,
        tma_descriptors,
    })
}

fn parse_nonneg_finite_f64_bits(num: &serde_json::Number, ctx: &str) -> Result<u64, String> {
    let tok = num.as_str().trim();
    if tok.starts_with('-') {
        return Err(format!("Tolerance '{}' must be >= 0 in {}", tok, ctx));
    }
    let val = tok
        .parse::<f64>()
        .map_err(|_| format!("Invalid tolerance '{}' in {}", tok, ctx))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!(
            "Tolerance '{}' must be finite and >= 0 in {}",
            tok, ctx
        ));
    }
    let canonical = if val == 0.0 { 0.0f64 } else { val };
    Ok(canonical.to_bits())
}

fn is_symbolic_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !s.eq_ignore_ascii_case("inf")
        && !s.eq_ignore_ascii_case("nan")
        && !s.eq_ignore_ascii_case("infinity")
}

fn decimal_token_has_nonzero_digit(raw: &str) -> bool {
    let sig = match raw.find(['e', 'E']) {
        Some(idx) => &raw[..idx],
        None => raw,
    };
    sig.bytes().any(|b| (b'1'..=b'9').contains(&b))
}

fn parse_opt_raw_bits(raw: Option<String>, ctx: &str) -> Result<Option<u64>, String> {
    match raw {
        None => Ok(None),
        Some(s) => {
            let trimmed = s.trim();
            let hex = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .ok_or_else(|| format!("raw_bits '{}' must start with 0x in {}", s, ctx))?;
            if hex.is_empty() || hex.len() > 16 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(format!("Invalid hex raw_bits '{}' in {}", s, ctx));
            }
            let val = u64::from_str_radix(hex, 16)
                .map_err(|_| format!("Invalid hex raw_bits '{}' in {}", s, ctx))?;
            Ok(Some(val))
        }
    }
}

fn parse_opt_max_abs(
    raw_val: Option<serde_json::Number>,
    ctx: &str,
) -> Result<Option<u32>, String> {
    match raw_val {
        None => Ok(None),
        Some(num) => {
            let token = num.as_str().trim();
            if token.starts_with('-') || !decimal_token_has_nonzero_digit(token) {
                return Err(format!(
                    "Invalid max_abs '{}' in {} (must be strictly positive)",
                    token, ctx
                ));
            }
            let f = token
                .parse::<f32>()
                .map_err(|_| format!("Invalid decimal max_abs '{}' in {}", token, ctx))?;
            if !f.is_finite() || f <= 0.0 {
                return Err(format!(
                    "Out-of-range f32 max_abs '{}' in {} (must round in single-step RNE to finite (0, {}])",
                    token,
                    ctx,
                    f32::MAX
                ));
            }
            Ok(Some(f.to_bits()))
        }
    }
}

fn parse_opt_min_abs(
    raw_val: Option<serde_json::Number>,
    ctx: &str,
) -> Result<Option<u32>, String> {
    match raw_val {
        None => Ok(None),
        Some(num) => {
            let token = num.as_str().trim();
            if token.starts_with('-') {
                return Err(format!(
                    "Invalid min_abs '{}' in {} (must be >= 0)",
                    token, ctx
                ));
            }
            if !decimal_token_has_nonzero_digit(token) {
                return Ok(Some(0.0f32.to_bits()));
            }
            let f = token
                .parse::<f32>()
                .map_err(|_| format!("Invalid decimal min_abs '{}' in {}", token, ctx))?;
            if !f.is_finite() {
                return Err(format!("Out-of-range f32 min_abs '{}' in {}", token, ctx));
            }
            if f == 0.0 {
                return Err(format!(
                    "Non-zero min_abs '{}' underflows f32 subnormal precision in {}",
                    token, ctx
                ));
            }
            Ok(Some(f.to_bits()))
        }
    }
}

fn validate_min_max_abs_pair(
    domain: Option<FloatValueDomain>,
    min_bits: Option<u32>,
    max_bits: Option<u32>,
    ctx: &str,
) -> Result<(), String> {
    if let (Some(nb), Some(mb)) = (min_bits, max_bits) {
        let min_v = f32::from_bits(nb);
        let max_v = f32::from_bits(mb);
        if min_v > max_v {
            return Err(format!(
                "Empty float magnitude interval in {}: min_abs ({:e}) > max_abs ({:e})",
                ctx, min_v, max_v
            ));
        }
    }
    validate_f32_symbolic_domain_nonempty(domain, min_bits, max_bits, ctx)
}

fn validate_f32_symbolic_domain_nonempty(
    domain: Option<FloatValueDomain>,
    min_bits: Option<u32>,
    max_bits: Option<u32>,
    ctx: &str,
) -> Result<(), String> {
    if let (Some(nb), Some(mb)) = (min_bits, max_bits) {
        if f32::from_bits(nb) > f32::from_bits(mb) {
            return Err(format!("Contradictory float bounds in {}", ctx));
        }
    }
    if matches!(domain, Some(FloatValueDomain::PositiveFinite)) {
        if let Some(mb) = max_bits {
            if f32::from_bits(mb) <= 0.0 {
                return Err(format!("Empty positive_finite domain in {}", ctx));
            }
        }
    }
    Ok(())
}

fn validate_f32_bits_in_domain(
    bits: u32,
    domain: Option<FloatValueDomain>,
    min_bits: Option<u32>,
    max_bits: Option<u32>,
    ctx: &str,
) -> Result<(), String> {
    let v = f32::from_bits(bits);
    if v.is_nan() && domain.is_some() {
        return Err(format!("NaN constant violates value_domain in {}", ctx));
    }
    if let Some(dom) = domain {
        let ok = match dom {
            FloatValueDomain::Finite => v.is_finite(),
            FloatValueDomain::NonNegativeFinite => v.is_finite() && v >= 0.0,
            FloatValueDomain::PositiveFinite => v.is_finite() && v > 0.0,
            FloatValueDomain::LogProb => v.is_finite() && v <= 0.0,
            FloatValueDomain::MaskedLogit => {
                if v == f32::NEG_INFINITY {
                    true
                } else if v.is_finite() {
                    if max_bits.is_some() {
                        true
                    } else {
                        v <= 0.0
                    }
                } else {
                    false
                }
            }
        };
        if !ok {
            return Err(format!(
                "Constant float {:e} (0x{:08x}) violates {:?} in {}",
                v, bits, dom, ctx
            ));
        }
    }
    if v.is_finite() {
        if let Some(mb) = max_bits {
            let max_v = f32::from_bits(mb);
            if v.abs() > max_v {
                return Err(format!(
                    "Constant float {:e} (0x{:08x}) exceeds max_abs {:e} (0x{:08x}) in {}",
                    v, bits, max_v, mb, ctx
                ));
            }
        }
        if let Some(nb) = min_bits {
            let min_v = f32::from_bits(nb);
            if v.abs() < min_v {
                return Err(format!(
                    "Constant float {:e} (0x{:08x}) is below min_abs {:e} (0x{:08x}) in {}",
                    v, bits, min_v, nb, ctx
                ));
            }
        }
    } else if max_bits.is_some() && !matches!(domain, Some(FloatValueDomain::MaskedLogit)) {
        return Err(format!(
            "Non-finite constant float 0x{:08x} violates finite max_abs in {}",
            bits, ctx
        ));
    }
    Ok(())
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

fn binding_identifier(key: String) -> Result<String, String> {
    if let Some((param, offset)) = key.split_once('+') {
        if param == "tiling" && offset.parse::<u32>().is_ok() {
            return Ok(format!("tiling_byte_{offset}"));
        }
        let n = param
            .strip_prefix("param_")
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| format!("Invalid ABI selector {key}"))?;
        let byte = offset
            .parse::<u32>()
            .map_err(|_| format!("Invalid ABI offset {offset}"))?;
        if key != format!("param_{n}+{byte}") {
            return Err(format!("Invalid ABI selector {key}"));
        }
        return Ok(format!("param_{n}_byte_{byte}"));
    }
    if key.contains("_byte_") && (key.starts_with("param_") || key.starts_with("tiling_")) {
        return Err("Reserved ABI selector namespace".into());
    }
    Ok(key)
}

fn validate_name(key: &str) -> Result<(), String> {
    if !key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        || !key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        || [
            "model_add",
            "pb2bv",
            "int_to_bv",
            "ubv_to_int",
            "unsupported",
        ]
        .iter()
        .any(|m| key.contains(m))
        || matches!(
            key,
            "true" | "false" | "let" | "as" | "exists" | "forall" | "match" | "par" | "_"
        )
    {
        return Err(format!("Invalid contract identifier {key:?}"));
    }
    Ok(())
}

fn is_reserved_prover_coord(key: &str) -> bool {
    matches!(
        key,
        "failing_side"
            | "threads_per_block"
            | "reqntid_product"
            | "maxntid_product"
            | "shared_mem_bytes"
            | "cluster_ctas"
            | "reduction_lanes"
            | "ex2_lower_bound_bits"
            | "seq_order"
    ) || key.starts_with("launch_grid_")
        || key.starts_with("__")
        || key.starts_with("iv_")
        || key.starts_with("block_idx")
        || key.starts_with("block_dim")
        || key.starts_with("sub_block_idx")
        || key.starts_with("tid")
        || key.starts_with("ctaid_")
        || key.starts_with("cta_")
        || key.starts_with("ntid_")
        || key.starts_with("step")
        || key.starts_with("lane_id")
        || key.starts_with("warp_id")
        || matches!(key, "b1" | "b2" | "sb1" | "sb2")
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
    if let Some(ref dsm) = raw.dynamic_shared_mem_bytes_expr {
        if dsm.trim().is_empty() {
            return Err(format!(
                "dynamic_shared_mem_bytes_expr must not be empty in {}",
                ctx
            ));
        }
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

    let mut dim_order = Vec::with_capacity(raw.dims.0.len());
    let mut dims = BTreeMap::new();
    for (d_name, db) in raw.dims.0 {
        let d_ctx = format!("{}.dims.{}", ctx, d_name);
        validate_name(&d_name)?;
        if is_reserved_prover_coord(&d_name) {
            return Err(format!(
                "Dimension '{}' in {} collides with reserved prover execution coordinate",
                d_name, d_ctx
            ));
        }
        if db.min < 0 || db.max < db.min || db.divisible_by < 1 {
            return Err(format!("Invalid dimension bound in {}", d_ctx));
        }
        let bound = SymDimBound {
            name: d_name.clone(),
            min_val: db.min,
            max_val: db.max,
            divisible_by: db.divisible_by,
        };
        if bound.first_valid_point().is_none() {
            return Err(format!(
                "Empty dimension domain in {}: no multiple of {} lies in [{}, {}]",
                d_ctx, bound.divisible_by, bound.min_val, bound.max_val
            ));
        }
        dim_order.push(d_name.clone());
        dims.insert(d_name, bound);
    }

    let mut scalar_order = Vec::new();
    let mut scalar_bindings = BTreeMap::new();
    if let Some(sb_entries) = raw.scalar_bindings {
        for (s_name, parsed_sb) in sb_entries.0 {
            let s_name = binding_identifier(s_name)?;
            validate_name(&s_name)?;
            if is_reserved_launch_key(&s_name) {
                return Err(format!(
                    "Launch geometry key '{}' in {} must be declared under launch_grid, not scalar_bindings",
                    s_name, ctx
                ));
            }
            if is_reserved_prover_coord(&s_name) {
                return Err(format!(
                    "Scalar binding '{}' in {} collides with reserved prover execution coordinate",
                    s_name, ctx
                ));
            }
            if dims.contains_key(&s_name) {
                return Err(format!(
                    "Scalar binding '{}' in {} collides with declared dimension name",
                    s_name, ctx
                ));
            }
            let s_ctx = format!("{}.scalar_bindings.{}", ctx, s_name);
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
                        min_abs_f32_bits: None,
                        raw_bits: None,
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
                    let min_abs_f32_bits =
                        parse_opt_min_abs(t.min_abs, &format!("{}.min_abs", s_ctx))?;
                    let raw_bits = parse_opt_raw_bits(t.raw_bits, &format!("{}.raw_bits", s_ctx))?;
                    if abi_type.is_some()
                        && (value_domain.is_some()
                            || max_abs_f32_bits.is_some()
                            || min_abs_f32_bits.is_some())
                    {
                        return Err(format!(
                            "Scalar binding '{}' in {} cannot mix integer abi_type with float domain bounds",
                            s_name, s_ctx
                        ));
                    }
                    let sb = ScalarBinding {
                        name: s_name.clone(),
                        expr: t.expr,
                        abi_type,
                        value_domain,
                        max_abs_f32_bits,
                        min_abs_f32_bits,
                        raw_bits,
                    };
                    if sb.has_float_constraints() {
                        validate_min_max_abs_pair(
                            sb.value_domain,
                            sb.min_abs_f32_bits,
                            sb.max_abs_f32_bits,
                            &s_ctx,
                        )?;
                        let _ = sb.resolve_f32_value(&dims, &s_ctx)?;
                    }
                    sb
                }
            };
            scalar_order.push(s_name.clone());
            scalar_bindings.insert(s_name, binding);
        }
    }

    let mut tensor_order = Vec::with_capacity(raw.tensors.0.len());
    let mut tensors = BTreeMap::new();
    let mut seen_param_slots: BTreeSet<(usize, i64)> = BTreeSet::new();
    for (t_name, rt) in raw.tensors.0 {
        let t_name = binding_identifier(t_name)?;
        validate_name(&t_name)?;
        let t_ctx = format!("{}.tensors.{}", ctx, t_name);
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
        if let Some(ref b) = rt.tma_box_bytes_expr {
            if b.trim().is_empty() {
                return Err(format!("Empty tma_box_bytes_expr in {}", t_ctx));
            }
        }
        if let Some(po) = rt.param_offset {
            if po < 0 {
                return Err(format!("Negative param_offset in {}", t_ctx));
            }
        }
        if let Some(pi) = rt.param_index {
            let slot_off = match rt.param_offset {
                Some(po) => po,
                None => 0,
            };
            if !seen_param_slots.insert((pi, slot_off)) {
                return Err(format!(
                    "Duplicate tensor ABI parameter slot ({}, {}) in {}",
                    pi, slot_off, t_ctx
                ));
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
        let min_abs_f32_bits = parse_opt_min_abs(rt.min_abs, &format!("{}.min_abs", t_ctx))?;
        validate_min_max_abs_pair(value_domain, min_abs_f32_bits, max_abs_f32_bits, &t_ctx)?;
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
                min_abs_f32_bits,
                param_index: rt.param_index,
                param_offset: rt.param_offset,
                tma_box_bytes_expr: rt.tma_box_bytes_expr,
            },
        );
    }

    let provenance = match raw.provenance {
        Some(rp) => Some(parse_provenance(rp, ctx)?),
        None => None,
    };
    let exp_bid = provenance.as_ref().map(|p| p.build_id.as_str());
    let mut observed_launches = Vec::new();
    if let Some(raw_obs) = raw.observed_launches {
        for (idx, ro) in raw_obs.into_iter().enumerate() {
            observed_launches.push(parse_observed_launch(
                ro,
                exp_bid,
                &format!("{}.observed_launches[{}]", ctx, idx),
            )?);
        }
    }
    let mut output_tolerances = BTreeMap::new();
    if let Some(raw_tols) = raw.output_tolerances {
        for (tname, rtol_spec) in raw_tols.0 {
            let tol_ctx = format!("{}.output_tolerances.{}", ctx, tname);
            let Some(tb) = tensors.get(&tname) else {
                return Err(format!("Unknown output tensor '{}' in {}", tname, tol_ctx));
            };
            if tb.access == "read_only" {
                return Err(format!(
                    "Output tolerance specified for read_only tensor '{}' in {}",
                    tname, tol_ctx
                ));
            }
            let atol_bits =
                parse_nonneg_finite_f64_bits(&rtol_spec.atol, &format!("{}.atol", tol_ctx))?;
            let rtol_bits =
                parse_nonneg_finite_f64_bits(&rtol_spec.rtol, &format!("{}.rtol", tol_ctx))?;
            let symmetric = match rtol_spec.symmetric {
                Some(b) => b,
                None => false,
            };
            output_tolerances.insert(
                tname,
                OutputToleranceSpec {
                    atol_bits,
                    rtol_bits,
                    symmetric,
                },
            );
        }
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
        approx_semantics: raw.approx_semantics,
        race_policy: raw.race_policy,
        abi_mode: raw.abi_mode,
        dynamic_shared_mem_bytes_expr: raw.dynamic_shared_mem_bytes_expr,
        provenance,
        observed_launches,
        output_tolerances,
    })
}

pub fn bind_observed_launch_to_point_contract_json(
    trace_json: &str,
    launch_index: usize,
) -> Result<String, String> {
    let raw: RawLaunchTraceBundle = serde_json::from_str(trace_json)
        .map_err(|e| format!("JSON parse error in launch trace: {}", e))?;
    if raw.kernel_name.trim().is_empty() {
        return Err("Empty kernel_name in launch trace".to_string());
    }
    let prov = parse_provenance(raw.provenance, "trace")?;
    if raw.observed_launches.is_empty() {
        return Err("Launch trace contains zero observed_launches".to_string());
    }
    if launch_index >= raw.observed_launches.len() {
        return Err(format!(
            "Requested launch_index {} out of range (recorded {})",
            launch_index,
            raw.observed_launches.len()
        ));
    }
    let mut parsed_launches = Vec::with_capacity(raw.observed_launches.len());
    for (idx, rl) in raw.observed_launches.into_iter().enumerate() {
        parsed_launches.push(parse_observed_launch(
            rl,
            Some(prov.build_id.as_str()),
            &format!("trace.observed_launches[{}]", idx),
        )?);
    }
    let obs = &parsed_launches[launch_index];
    let mut alias_groups: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for (tname, tl) in &obs.tensors {
        let acc = match tl.access.as_deref() {
            Some(a) => a,
            None => {
                return Err(format!(
                    "Observed tensor '{}' must declare explicit access ('read_only', 'write_only', or 'read_write') to synthesize point contract",
                    tname
                ));
            }
        };
        if let Some(ref ag) = tl.alias_group {
            alias_groups
                .entry(ag.as_str())
                .or_default()
                .push((tname.as_str(), acc));
        }
    }
    for (ag, members) in alias_groups {
        if members.len() > 1 && members.iter().any(|(_, acc)| *acc != "read_only") {
            let names: Vec<&str> = members.iter().map(|(n, _)| *n).collect();
            return Err(format!(
                "Observed writable storage alias group '{}' shared across tensors {:?} violates disjoint-buffer contract assumption",
                ag, names
            ));
        }
    }
    let total_blocks = obs.grid[0]
        .checked_mul(obs.grid[1])
        .and_then(|v| v.checked_mul(obs.grid[2]))
        .ok_or_else(|| "Overflow computing observed total launch blocks".to_string())?;
    let total_threads = obs.block[0]
        .checked_mul(obs.block[1])
        .and_then(|v| v.checked_mul(obs.block[2]))
        .ok_or_else(|| "Overflow computing observed threads_per_block".to_string())?;

    let mut scalar_map = serde_json::Map::new();
    for (sname, sv) in &obs.scalars {
        let is_fp = matches!(
            sv.dtype.as_str(),
            "f16" | "bf16" | "f32" | "f64" | "float16" | "bfloat16" | "float32" | "float64"
        );
        if is_fp {
            let Some(ref hex) = sv.raw_bits_hex else {
                return Err(format!(
                    "Observed floating-point scalar '{}' requires raw_bits_hex",
                    sname
                ));
            };
            let mut obj = serde_json::Map::new();
            obj.insert(
                "expr".to_string(),
                serde_json::Value::String("0".to_string()),
            );
            obj.insert(
                "raw_bits".to_string(),
                serde_json::Value::String(hex.clone()),
            );
            scalar_map.insert(sname.clone(), serde_json::Value::Object(obj));
        } else if let Some(iv) = sv.int_value {
            scalar_map.insert(sname.clone(), serde_json::Value::String(iv.to_string()));
        } else if let Some(ref hex) = sv.raw_bits_hex {
            let mut obj = serde_json::Map::new();
            obj.insert(
                "expr".to_string(),
                serde_json::Value::String("0".to_string()),
            );
            obj.insert(
                "raw_bits".to_string(),
                serde_json::Value::String(hex.clone()),
            );
            scalar_map.insert(sname.clone(), serde_json::Value::Object(obj));
        }
    }

    let mut tensors_map = serde_json::Map::new();
    for (tname, tl) in &obs.tensors {
        let acc = match tl.access.as_deref() {
            Some(a) => a,
            None => "read_write",
        };
        let mut tobj = serde_json::Map::new();
        tobj.insert(
            "access".to_string(),
            serde_json::Value::String(acc.to_string()),
        );
        tobj.insert("elem_bytes".to_string(), serde_json::json!(tl.elem_bytes));
        tobj.insert(
            "total_elements_expr".to_string(),
            serde_json::Value::String(tl.total_storage_elems.to_string()),
        );
        if let Some(td) = obs.tma_descriptors.get(tname) {
            let mut box_elems = 1i64;
            for &bd in &td.box_dims {
                box_elems = box_elems
                    .checked_mul(bd)
                    .ok_or_else(|| format!("Overflow in TMA box volume for '{}'", tname))?;
            }
            let box_bytes = box_elems
                .checked_mul(td.elem_bytes)
                .ok_or_else(|| format!("Overflow in TMA box bytes for '{}'", tname))?;
            tobj.insert(
                "tma_box_bytes_expr".to_string(),
                serde_json::Value::String(box_bytes.to_string()),
            );
        }
        tensors_map.insert(tname.clone(), serde_json::Value::Object(tobj));
    }

    let mut grid_obj = serde_json::Map::new();
    grid_obj.insert(
        "x".to_string(),
        serde_json::Value::String(obs.grid[0].to_string()),
    );
    if obs.grid[1] > 1 || obs.grid[2] > 1 {
        grid_obj.insert(
            "y".to_string(),
            serde_json::Value::String(obs.grid[1].to_string()),
        );
    }
    if obs.grid[2] > 1 {
        grid_obj.insert(
            "z".to_string(),
            serde_json::Value::String(obs.grid[2].to_string()),
        );
    }
    grid_obj.insert("ntid_x".to_string(), serde_json::json!(obs.block[0]));
    grid_obj.insert("ntid_y".to_string(), serde_json::json!(obs.block[1]));
    grid_obj.insert("ntid_z".to_string(), serde_json::json!(obs.block[2]));

    let mut root = serde_json::Map::new();
    root.insert(
        "kernel_name".to_string(),
        serde_json::Value::String(raw.kernel_name),
    );
    root.insert(
        "dims".to_string(),
        serde_json::Value::Object(serde_json::Map::new()),
    );
    root.insert(
        "scalar_bindings".to_string(),
        serde_json::Value::Object(scalar_map),
    );
    root.insert(
        "block_dim_expr".to_string(),
        serde_json::Value::String(total_blocks.to_string()),
    );
    root.insert(
        "launch_grid".to_string(),
        serde_json::Value::Object(grid_obj),
    );
    root.insert(
        "threads_per_block".to_string(),
        serde_json::json!(total_threads),
    );
    if let Some(smem) = obs.dynamic_shared_mem_bytes {
        root.insert(
            "dynamic_shared_mem_bytes_expr".to_string(),
            serde_json::Value::String(smem.to_string()),
        );
    }
    root.insert(
        "tensors".to_string(),
        serde_json::Value::Object(tensors_map),
    );
    root.insert(
        "provenance".to_string(),
        serde_json::to_value(&prov).map_err(|e| e.to_string())?,
    );
    root.insert(
        "observed_launches".to_string(),
        serde_json::to_value(vec![obs.clone()]).map_err(|e| e.to_string())?,
    );

    let out = serde_json::to_string_pretty(&serde_json::Value::Object(root))
        .map_err(|e| e.to_string())?;
    let _ = parse_contract_str(&out, "synthesized_point_contract")?;
    Ok(out)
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
