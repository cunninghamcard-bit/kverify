use std::collections::BTreeMap;

use crate::contract::Verdict;
use crate::json_codec::{to_json_pretty, JsonVal};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub category: String,
    pub rule_id: String,
    pub message: String,
    pub witness: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CriticalShape {
    pub bucket: String,
    pub rationale: String,
    pub dims: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceStats {
    pub total_insts: usize,
    pub retained_insts: usize,
    pub pruned_compute_insts: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerificationReport {
    pub kernel_name: String,
    pub arch_id: String,
    pub frontend: String,
    pub verdict: Verdict,
    pub exit_code: i32,
    pub elapsed_ms: f64,
    pub slice_stats: SliceStats,
    pub findings: Vec<Finding>,
    pub critical_shapes: Vec<CriticalShape>,
}

impl VerificationReport {
    pub fn to_json_val(&self) -> JsonVal {
        let findings_arr: Vec<JsonVal> = self
            .findings
            .iter()
            .map(|f| {
                let w_entries: Vec<(String, JsonVal)> = f
                    .witness
                    .iter()
                    .map(|(k, v)| (k.clone(), JsonVal::Int(*v)))
                    .collect();
                JsonVal::Obj(vec![
                    ("category".to_string(), JsonVal::Str(f.category.clone())),
                    ("rule_id".to_string(), JsonVal::Str(f.rule_id.clone())),
                    ("message".to_string(), JsonVal::Str(f.message.clone())),
                    ("witness".to_string(), JsonVal::Obj(w_entries)),
                ])
            })
            .collect();

        let shapes_arr: Vec<JsonVal> = self
            .critical_shapes
            .iter()
            .map(|cs| {
                let d_entries: Vec<(String, JsonVal)> = cs
                    .dims
                    .iter()
                    .map(|(k, v)| (k.clone(), JsonVal::Int(*v)))
                    .collect();
                JsonVal::Obj(vec![
                    ("bucket".to_string(), JsonVal::Str(cs.bucket.clone())),
                    ("rationale".to_string(), JsonVal::Str(cs.rationale.clone())),
                    ("dims".to_string(), JsonVal::Obj(d_entries)),
                ])
            })
            .collect();

        let stats_obj = JsonVal::Obj(vec![
            (
                "total_insts".to_string(),
                JsonVal::Int(self.slice_stats.total_insts as i64),
            ),
            (
                "retained_insts".to_string(),
                JsonVal::Int(self.slice_stats.retained_insts as i64),
            ),
            (
                "pruned_compute_insts".to_string(),
                JsonVal::Int(self.slice_stats.pruned_compute_insts as i64),
            ),
        ]);

        JsonVal::Obj(vec![
            (
                "kernel_name".to_string(),
                JsonVal::Str(self.kernel_name.clone()),
            ),
            ("arch_id".to_string(), JsonVal::Str(self.arch_id.clone())),
            ("frontend".to_string(), JsonVal::Str(self.frontend.clone())),
            (
                "verdict".to_string(),
                JsonVal::Str(self.verdict.as_str().to_string()),
            ),
            (
                "exit_code".to_string(),
                JsonVal::Int(self.exit_code as i64),
            ),
            ("elapsed_ms".to_string(), JsonVal::Float(self.elapsed_ms)),
            ("slice_stats".to_string(), stats_obj),
            ("findings".to_string(), JsonVal::Arr(findings_arr)),
            ("critical_shapes".to_string(), JsonVal::Arr(shapes_arr)),
        ])
    }

    pub fn to_json_string(&self) -> String {
        to_json_pretty(&self.to_json_val(), 0)
    }

    pub fn critical_shapes_json_string(&self) -> String {
        let shapes_arr: Vec<JsonVal> = self
            .critical_shapes
            .iter()
            .map(|cs| {
                let d_entries: Vec<(String, JsonVal)> = cs
                    .dims
                    .iter()
                    .map(|(k, v)| (k.clone(), JsonVal::Int(*v)))
                    .collect();
                JsonVal::Obj(vec![
                    ("bucket".to_string(), JsonVal::Str(cs.bucket.clone())),
                    ("rationale".to_string(), JsonVal::Str(cs.rationale.clone())),
                    ("dims".to_string(), JsonVal::Obj(d_entries)),
                ])
            })
            .collect();
        let wrapper = JsonVal::Obj(vec![
            (
                "kernel_name".to_string(),
                JsonVal::Str(self.kernel_name.clone()),
            ),
            ("arch_id".to_string(), JsonVal::Str(self.arch_id.clone())),
            ("critical_shapes".to_string(), JsonVal::Arr(shapes_arr)),
        ]);
        to_json_pretty(&wrapper, 0)
    }
}
