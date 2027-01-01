use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract::Verdict;

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ArtifactIdentity {
    pub ir_sha256: String,
    pub baseline_ir_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_ir_sha256: Option<String>,
    pub contract_sha256: String,
    pub arch_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ObligationStatus {
    #[serde(rename = "violated")]
    Violated,
    #[serde(rename = "inconclusive")]
    Inconclusive,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceLocation {
    pub file: String,
    pub line: u32,
    pub col: Option<u32>,
    pub origin: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct IrSiteRecord {
    pub ir_line: usize,
    pub ir_col: Option<usize>,
    pub opcode: String,
    pub source: Option<SourceLocation>,
    pub inlined_at: Vec<SourceLocation>,
}

impl IrSiteRecord {
    pub fn into_location(&self, role: &str) -> IrOpLocation {
        IrOpLocation {
            role: role.to_string(),
            module: None,
            ir_line: self.ir_line,
            ir_col: self.ir_col,
            opcode: self.opcode.clone(),
            source: self.source.clone(),
            inlined_at: self.inlined_at.clone(),
        }
    }

    pub fn into_module_location(&self, role: &str, module: &str) -> IrOpLocation {
        IrOpLocation {
            role: role.to_string(),
            module: Some(module.to_string()),
            ir_line: self.ir_line,
            ir_col: self.ir_col,
            opcode: self.opcode.clone(),
            source: self.source.clone(),
            inlined_at: self.inlined_at.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct IrOpLocation {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    pub ir_line: usize,
    pub ir_col: Option<usize>,
    pub opcode: String,
    pub source: Option<SourceLocation>,
    pub inlined_at: Vec<SourceLocation>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StorageInputWitness {
    pub symbol: String,
    pub tensor: String,
    pub byte_offset: i64,
    pub storage_format: String,
    pub storage_bit_width: u32,
    pub storage_bits_hex: String,
    pub little_endian_bytes_hex: String,
    pub eval_f32_bits_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbiParamBinding {
    pub param_index: usize,
    pub param_symbol: String,
    pub byte_offset: i64,
    pub byte_width: i64,
    pub ir_type: String,
    pub binding_kind: String,
    pub contract_target: String,
    pub access: Option<String>,
    pub binding_source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Finding {
    pub category: String,
    pub rule_id: String,
    pub status: ObligationStatus,
    pub message: String,
    pub locations: Vec<IrOpLocation>,
    pub contract_fields: Vec<String>,
    pub storage_inputs: Vec<StorageInputWitness>,
    pub witness: BTreeMap<String, i64>,
}

impl Finding {
    pub fn violation(
        category: impl Into<String>,
        rule_id: impl Into<String>,
        message: impl Into<String>,
        witness: BTreeMap<String, i64>,
    ) -> Self {
        Self {
            category: category.into(),
            rule_id: rule_id.into(),
            status: ObligationStatus::Violated,
            message: message.into(),
            locations: Vec::new(),
            contract_fields: Vec::new(),
            storage_inputs: Vec::new(),
            witness,
        }
    }

    pub fn inconclusive(
        category: impl Into<String>,
        rule_id: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            category: category.into(),
            rule_id: rule_id.into(),
            status: ObligationStatus::Inconclusive,
            message: message.into(),
            locations: Vec::new(),
            contract_fields: Vec::new(),
            storage_inputs: Vec::new(),
            witness: BTreeMap::new(),
        }
    }

    pub fn with_locations(mut self, mut locations: Vec<IrOpLocation>) -> Self {
        if locations.len() == 2
            && locations[0].role == "conflicting"
            && locations[1].role == "conflicting"
            && locations[1] < locations[0]
        {
            locations.swap(0, 1);
        }
        self.locations = locations;
        self
    }

    pub fn with_contract_fields(mut self, fields: Vec<String>) -> Self {
        self.contract_fields = fields;
        self
    }

    pub fn with_storage_inputs(mut self, inputs: Vec<StorageInputWitness>) -> Self {
        self.storage_inputs = inputs;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CriticalShape {
    pub bucket: String,
    pub rationale: String,
    pub dims: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SliceStats {
    pub total_insts: usize,
    pub retained_insts: usize,
    pub pruned_compute_insts: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerificationReport {
    pub kernel_name: String,
    pub arch_id: String,
    pub frontend: String,
    pub artifacts: ArtifactIdentity,
    pub verdict: Verdict,
    pub exit_code: i32,
    pub elapsed_ms: f64,
    pub slice_stats: SliceStats,
    pub abi_bindings: Vec<AbiParamBinding>,
    pub findings: Vec<Finding>,
    pub critical_shapes: Vec<CriticalShape>,
}

#[derive(Serialize)]
struct CriticalShapesEnvelope<'a> {
    kernel_name: &'a str,
    arch_id: &'a str,
    critical_shapes: &'a [CriticalShape],
}

impl VerificationReport {
    pub fn to_json_string(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize verification report")
    }

    pub fn critical_shapes_json_string(&self) -> String {
        format_critical_shapes_json(&self.kernel_name, &self.arch_id, &self.critical_shapes)
    }
}

pub fn format_critical_shapes_json(
    kernel_name: &str,
    arch_id: &str,
    critical_shapes: &[CriticalShape],
) -> String {
    let env = CriticalShapesEnvelope {
        kernel_name,
        arch_id,
        critical_shapes,
    };
    serde_json::to_string_pretty(&env).expect("serialize critical shapes")
}
