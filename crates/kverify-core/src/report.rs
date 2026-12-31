use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::contract::Verdict;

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
    pub message: String,
    pub witness: BTreeMap<String, i64>,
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
