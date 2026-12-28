use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use kverify_core::arch::resolve_arch_spec;
use kverify_core::contract::{load_contract, Verdict};
use kverify_core::report::{CriticalShape, Finding, SliceStats, VerificationReport};
use kverify_frontends::lift_ir_file;
use kverify_middle::scev::analyze_program;

use crate::shapes::synthesize_critical_shapes;
use crate::smt::Z3Process;
use crate::verify_equiv::verify_schedule_isomorphism;
use crate::verify_mem::verify_memory_safety;
use crate::verify_num::verify_numerical_domain;
use crate::verify_sync::verify_synchronization;

pub fn verify_ir_file(
    ir_path: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    let t0 = Instant::now();
    let contract = load_contract(contract_path)?;
    let arch = resolve_arch_spec(arch_or_path, archs_dir)?;
    let raw_cfg = lift_ir_file(ir_path, &contract, &arch)?;
    let kernel = analyze_program(&raw_cfg, false);

    let has_unsupported = !kernel.unsupported_reasons.is_empty();
    let mut z3 = Z3Process::spawn(dump_smt2.is_some())?;
    let (mem_findings, mem_unknowns) = verify_memory_safety(&kernel, &contract, &arch, &mut z3);
    if !has_unsupported && !mem_findings.is_empty() {
        z3.has_refutation = true;
    }
    let (sync_findings, sync_unknowns) =
        verify_synchronization(&kernel, &contract, &arch, &mut z3);
    if !has_unsupported && !sync_findings.is_empty() {
        z3.has_refutation = true;
    }
    let (num_findings, num_unknowns) =
        verify_numerical_domain(&raw_cfg, &kernel, &contract, &arch, &mut z3);

    let is_non_monotone_completeness_rule = |rule_id: &str| -> bool {
        matches!(
            rule_id,
            "DEAD_CONTRACT_INPUT"
                | "OUTPUT_COVERAGE_GAP"
                | "UNPAIRED_SEMAPHORE_OPERATION"
                | "POOL_LIFETIME_VIOLATION"
                | "BARRIER_PHASE_IMBALANCE"
        )
    };

    let mut all_findings = Vec::new();
    for f in mem_findings
        .into_iter()
        .chain(sync_findings.into_iter())
        .chain(num_findings.into_iter())
    {
        if has_unsupported && is_non_monotone_completeness_rule(&f.rule_id) {
            continue;
        }
        all_findings.push(f);
    }

    for r in &kernel.unsupported_reasons {
        all_findings.push(Finding {
            category: "unsupported".to_string(),
            rule_id: "UNSUPPORTED_IR_CONSTRUCT".to_string(),
            message: r.clone(),
            witness: BTreeMap::new(),
        });
    }

    let mut all_unknowns = Vec::new();
    if !has_unsupported {
        all_unknowns.extend(mem_unknowns);
        all_unknowns.extend(sync_unknowns);
        all_unknowns.extend(num_unknowns);
    }

    let mut dedup_unknowns: Vec<String> = Vec::new();
    for ur in &all_unknowns {
        if !dedup_unknowns.contains(ur) {
            dedup_unknowns.push(ur.clone());
        }
    }
    for ur in &dedup_unknowns {
        all_findings.push(Finding {
            category: "solver".to_string(),
            rule_id: "SOLVER_INCONCLUSIVE".to_string(),
            message: ur.clone(),
            witness: BTreeMap::new(),
        });
    }

    let has_concrete_refutation = all_findings.iter().any(|f| {
        f.rule_id != "SOLVER_INCONCLUSIVE" && f.rule_id != "UNSUPPORTED_IR_CONSTRUCT"
    });

    let (verdict, shapes) = if has_concrete_refutation {
        (Verdict::Refuted, Vec::new())
    } else if has_unsupported || !all_unknowns.is_empty() {
        (Verdict::Unknown, Vec::new())
    } else {
        z3.record_transcript = false;
        let syn = synthesize_critical_shapes(&kernel, &contract, &arch, &mut z3);
        (Verdict::Proved, syn)
    };

    if let Some(cert_path) = dump_smt2 {
        let joined = z3.transcript.join("\n");
        fs::write(cert_path, joined).map_err(|e| {
            format!(
                "Failed writing SMT2 certificate '{}': {}",
                cert_path.display(),
                e
            )
        })?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(VerificationReport {
        kernel_name: kernel.name,
        arch_id: arch.arch_id,
        frontend: kernel.frontend,
        verdict,
        exit_code: verdict.exit_code(),
        elapsed_ms,
        slice_stats: kernel.slice_stats,
        findings: all_findings,
        critical_shapes: shapes,
    })
}

pub fn synthesize_only_file(
    ir_path: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
) -> Result<(String, String, Vec<CriticalShape>), String> {
    let contract = load_contract(contract_path)?;
    let arch = resolve_arch_spec(arch_or_path, archs_dir)?;
    let raw_cfg = lift_ir_file(ir_path, &contract, &arch)?;
    let kernel = analyze_program(&raw_cfg, false);
    let mut z3 = Z3Process::spawn(false)?;
    let shapes = synthesize_critical_shapes(&kernel, &contract, &arch, &mut z3);
    Ok((kernel.name, arch.arch_id, shapes))
}

pub fn verify_equivalence_files(
    baseline_ir: &Path,
    candidate_ir: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
) -> Result<VerificationReport, String> {
    let t0 = Instant::now();
    let contract = load_contract(contract_path)?;
    let arch = resolve_arch_spec(arch_or_path, archs_dir)?;

    let cand_safety = verify_ir_file(candidate_ir, contract_path, arch_or_path, archs_dir, None)?;
    if cand_safety.verdict != Verdict::Proved {
        return Ok(cand_safety);
    }

    let base_cfg = lift_ir_file(baseline_ir, &contract, &arch)?;
    let cand_cfg = lift_ir_file(candidate_ir, &contract, &arch)?;
    let base_k = analyze_program(&base_cfg, true);
    let cand_k = analyze_program(&cand_cfg, true);

    if !base_k.unsupported_reasons.is_empty() {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let findings = base_k
            .unsupported_reasons
            .iter()
            .map(|r| Finding {
                category: "unsupported".to_string(),
                rule_id: "UNSUPPORTED_IR_CONSTRUCT".to_string(),
                message: r.clone(),
                witness: BTreeMap::new(),
            })
            .collect();
        return Ok(VerificationReport {
            kernel_name: cand_k.name,
            arch_id: arch.arch_id,
            frontend: cand_k.frontend,
            verdict: Verdict::Unknown,
            exit_code: Verdict::Unknown.exit_code(),
            elapsed_ms,
            slice_stats: SliceStats {
                total_insts: cand_k.slice_stats.total_insts,
                retained_insts: cand_k.slice_stats.retained_insts,
                pruned_compute_insts: cand_k.slice_stats.pruned_compute_insts,
            },
            findings,
            critical_shapes: Vec::new(),
        });
    }

    let mut z3 = Z3Process::spawn(false)?;
    let (iso_findings, iso_unknowns) =
        verify_schedule_isomorphism(&base_k, &cand_k, &contract, &arch, &mut z3);

    let mut findings = iso_findings;
    let (verdict, shapes) = if !findings.is_empty() {
        (Verdict::Refuted, Vec::new())
    } else if !iso_unknowns.is_empty() {
        for ur in iso_unknowns {
            findings.push(Finding {
                category: "equivalence".to_string(),
                rule_id: "EQUIVALENCE_INCONCLUSIVE".to_string(),
                message: ur,
                witness: BTreeMap::new(),
            });
        }
        (Verdict::Unknown, Vec::new())
    } else {
        (Verdict::Proved, cand_safety.critical_shapes)
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(VerificationReport {
        kernel_name: cand_k.name,
        arch_id: arch.arch_id,
        frontend: cand_k.frontend,
        verdict,
        exit_code: verdict.exit_code(),
        elapsed_ms,
        slice_stats: cand_safety.slice_stats,
        findings,
        critical_shapes: shapes,
    })
}
