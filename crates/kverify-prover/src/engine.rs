use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use kverify_core::arch::{resolve_arch_spec, HardwareSpec};
use kverify_core::contract::{load_contract, AbiBindingMode, KernelContract, Verdict};
use kverify_core::report::{
    sha256_hex, AbiParamBinding, ArtifactIdentity, CriticalShape, Finding, SliceStats,
    VerificationReport,
};
use kverify_frontends::lift_ir_file;
use kverify_ir::cfg::{CfgProgram, CoreRole};
use kverify_middle::model::AnalyzedKernel;
use kverify_middle::scev::analyze_program;

use crate::shapes::synthesize_critical_shapes;
use crate::smt::{SatOutcome, SmtContext, Z3Process};
use crate::verify_equiv::verify_schedule_isomorphism;
use crate::verify_mem::{verify_memory_safety, verify_memory_safety_paired};
use crate::verify_num::verify_numerical_domain;
use crate::verify_sync::{verify_paired_mix_synchronization, verify_synchronization};

pub struct CheckedViolation(Finding);
pub struct CheckedSeparation(Finding);

pub enum Outcome<W> {
    Proved,
    Refuted(Vec<W>),
    Inconclusive(Vec<Finding>),
}

pub type SafetyOutcome = Outcome<CheckedViolation>;
pub type EquivOutcome = Outcome<CheckedSeparation>;

struct PreparedSide {
    raw_cfg: CfgProgram,
    division_witness: Option<BTreeMap<String, i64>>,
    safety_kernel: AnalyzedKernel,
    val_kernel: AnalyzedKernel,
    abi_bindings: Vec<AbiParamBinding>,
    static_failure: bool,
}

fn read_file_sha256(path: &Path) -> Result<String, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("Failed reading '{}': {}", path.display(), e))?;
    Ok(sha256_hex(&bytes))
}

fn infer_inconclusive_contract_fields(msg: &str) -> Vec<String> {
    if let Some(rest) = msg.strip_prefix("Missing index_domain contract on indirect tensor '") {
        if let Some((tname, _)) = rest.split_once('\'') {
            return vec![format!("tensors.{tname}.index_domain")];
        }
    }
    if let Some(rest) = msg.strip_prefix("Missing tile volume for ") {
        let tname = rest.trim();
        if !tname.is_empty() {
            return vec![format!("tensors.{tname}.tma_box_bytes_expr")];
        }
    }
    if let Some(rest) = msg.strip_prefix("Missing transaction size for ") {
        let tname = rest.trim();
        if !tname.is_empty() {
            return vec![format!("tensors.{tname}.tma_descriptor")];
        }
    }
    if msg.contains("__hacc_workspace") {
        return vec!["workspace_bytes_per_block_expr".to_string()];
    }
    if msg.contains("dynamic_shared_mem_bytes_expr") {
        return vec!["dynamic_shared_mem_bytes_expr".to_string()];
    }
    Vec::new()
}

fn analyze_with_contract(
    cfg: &CfgProgram,
    keep_values: bool,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> Result<AnalyzedKernel, String> {
    let mut ctx = SmtContext::new(contract)?;
    ctx.bind_launch_domain(arch)?;
    z3.obligation_group = "scev";
    Ok(analyze_program(
        cfg,
        keep_values,
        &mut |iv, guard, violation| {
            ctx.declare_var(iv);
            let failures = z3.failed_static;
            let result = z3.probe(|z3| ctx.check_single(z3, guard, violation, &[]));
            if matches!(result, Ok(SatOutcome::Unsat)) && z3.failed_static == failures {
                true
            } else {
                z3.record("inconclusive");
                false
            }
        },
    ))
}

fn prepare_side(
    ir_path: &Path,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> Result<PreparedSide, String> {
    let (mut raw_cfg, division_witness) =
        kverify_frontends::lift_ir_file_with_witness(ir_path, contract, arch)?;

    let abi_bindings = raw_cfg.abi_bindings.clone();
    let failures = z3.failed_static;
    let mut safety_kernel = analyze_with_contract(&raw_cfg, false, contract, arch, z3)?;
    z3.obligation_group = "memory_versions";
    let independent =
        crate::verify_sync::independent_loop_writes(&safety_kernel, contract, arch, z3);
    kverify_middle::scev::version_global_reads(&mut raw_cfg, contract, &independent);
    let val_kernel = analyze_with_contract(&raw_cfg, true, contract, arch, z3)?;
    safety_kernel.f2i_sources = val_kernel.f2i_sources.clone();
    Ok(PreparedSide {
        static_failure: z3.failed_static != failures,
        division_witness,
        raw_cfg,
        safety_kernel,
        val_kernel,
        abi_bindings,
    })
}

fn is_non_monotone_completeness_rule(rule_id: &str) -> bool {
    matches!(
        rule_id,
        "DEAD_CONTRACT_INPUT"
            | "OUTPUT_COVERAGE_GAP"
            | "UNPAIRED_SEMAPHORE_OPERATION"
            | "POOL_LIFETIME_VIOLATION"
            | "BARRIER_PHASE_IMBALANCE"
    )
}

fn unverified_opaque_witness_reason(
    witness: &BTreeMap<String, i64>,
    rule_id: &str,
) -> Option<String> {
    for key in witness.keys() {
        if key.starts_with("__f2i_") {
            return Some(format!("Unverified floating conversion in {rule_id}"));
        }
        if key.starts_with("__ub_int_") {
            return Some(format!("Unverified on-chip integer load in {rule_id}"));
        }
        if key.starts_with("__loop_sel_") {
            return Some(format!(
                "Unverified data-dependent loop selection in {rule_id}"
            ));
        }
        if key.starts_with("__bitcast_int_") || key.starts_with("__while_int_") {
            return Some(format!("Unverified opaque integer value in {rule_id}"));
        }
    }
    None
}

fn is_mandatory_deterministic_violation(rule_id: &str) -> bool {
    matches!(
        rule_id,
        "GM_OUT_OF_BOUNDS"
            | "SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION"
            | "GM_ALIGNMENT_VIOLATION"
            | "READ_ONLY_INPUT_MUTATION"
            | "NARROW_INTEGER_OVERFLOW"
            | "INTEGER_DIVIDE_BY_ZERO"
            | "LAUNCH_ABI_OVERFLOW"
            | "LAUNCH_ABI_ZERO_DIMENSION"
            | "LAUNCH_ABI_INVALID_THREADS"
            | "RESERVED_FLAG_CONFLICT"
            | "ILLEGAL_SEMAPHORE_ID"
            | "TMA_DESCRIPTOR_VIOLATION"
            | "MIX_CORE_ROLE_MISMATCH"
            | "MIX_ABI_SIGNATURE_MISMATCH"
    )
}

fn run_safety_prover(
    side: &PreparedSide,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (SafetyOutcome, Vec<Finding>) {
    let before = z3.failed_static;
    let has_unsupported = !side.safety_kernel.unsupported_reasons.is_empty()
        || !side.val_kernel.unsupported_reasons.is_empty();
    z3.obligation_group = "num";
    z3.record(&format!("scope val_ops {}", side.val_kernel.val_ops.len()));
    let (num_findings, num_unknowns, f2i_bounds) =
        verify_numerical_domain(&side.raw_cfg, &side.val_kernel, contract, arch, z3);
    z3.obligation_group = "mem";
    z3.record(&format!(
        "scope mem_ops {}",
        side.safety_kernel.mem_ops.len()
    ));
    if z3.record_transcript {
        let k = &side.safety_kernel;
        z3.record(&format!(
            "access_domain loops={:?} casts={:?} operations={:?}",
            k.loops, k.cast_obligations, k.mem_ops
        ));
        z3.record(&format!(
            "execution_events sync={:?} lifecycle={:?}",
            k.sync_ops, k.lifecycle_ops
        ));
    }
    let (mem_findings, mut mem_unknowns) = verify_memory_safety(
        &side.safety_kernel,
        contract,
        arch,
        &f2i_bounds,
        z3,
        side.division_witness.as_ref(),
    );
    z3.obligation_group = "sync";
    z3.record(&format!(
        "scope sync_ops {}",
        side.safety_kernel.sync_ops.len()
    ));
    let (sync_findings, sync_unknowns) =
        verify_synchronization(&side.safety_kernel, contract, arch, z3);
    let mut concrete_violations: Vec<CheckedViolation> = Vec::new();
    let mut report_findings: Vec<Finding> = Vec::new();

    for f in mem_findings
        .into_iter()
        .chain(sync_findings.into_iter())
        .chain(num_findings.into_iter())
    {
        if let Some(opaque_reason) = unverified_opaque_witness_reason(&f.witness, &f.rule_id) {
            mem_unknowns.push(opaque_reason);
            continue;
        }
        if (has_unsupported || side.safety_kernel.has_unresolved_peer_sync)
            && is_non_monotone_completeness_rule(&f.rule_id)
        {
            continue;
        }
        if contract
            .dim_order
            .iter()
            .any(|d| !f.witness.contains_key(d))
        {
            mem_unknowns.push(format!("Incomplete dimension assignment for {}", f.rule_id));
            continue;
        }
        report_findings.push(f.clone());
        concrete_violations.push(CheckedViolation(f));
    }

    if side.static_failure || z3.failed_static > before {
        mem_unknowns.push("Static exclusion lacks an independent UNSAT result".into());
    }
    let mut inc_findings: Vec<Finding> = Vec::new();
    for r in side
        .safety_kernel
        .unsupported_reasons
        .iter()
        .chain(&side.val_kernel.unsupported_reasons)
        .collect::<std::collections::BTreeSet<_>>()
    {
        let mut locs = Vec::new();
        if let Some(sr) = side
            .safety_kernel
            .locations
            .unsupported_sites
            .get(r.as_str())
            .or_else(|| side.val_kernel.locations.unsupported_sites.get(r.as_str()))
        {
            locs.push(sr.into_location("primary"));
        }
        let f = Finding::inconclusive("unsupported", "UNSUPPORTED_IR_CONSTRUCT", r.clone())
            .with_locations(locs);
        report_findings.push(f.clone());
        inc_findings.push(f);
    }

    if !has_unsupported {
        let mut dedup_unknowns: Vec<String> = Vec::new();
        for ur in mem_unknowns
            .into_iter()
            .chain(sync_unknowns.into_iter())
            .chain(num_unknowns.into_iter())
        {
            if !dedup_unknowns.contains(&ur) {
                dedup_unknowns.push(ur);
            }
        }
        for ur in dedup_unknowns {
            let cfields = infer_inconclusive_contract_fields(&ur);
            let f = Finding::inconclusive("solver", "SOLVER_INCONCLUSIVE", ur)
                .with_contract_fields(cfields);
            report_findings.push(f.clone());
            inc_findings.push(f);
        }
    }

    let outcome = if !concrete_violations.is_empty() {
        Outcome::Refuted(concrete_violations)
    } else if !inc_findings.is_empty() {
        Outcome::Inconclusive(inc_findings)
    } else {
        Outcome::Proved
    };
    z3.obligation_group = "safety";
    for finding in &report_findings {
        z3.record(&format!(
            "{} {}",
            if matches!(finding.category.as_str(), "solver" | "unsupported") {
                "inconclusive"
            } else {
                "counterexample"
            },
            finding.rule_id
        ));
    }
    (outcome, report_findings)
}

fn stamp_finding_module(mut f: Finding, module_tag: &str) -> Finding {
    for loc in &mut f.locations {
        if loc.module.is_none() {
            loc.module = Some(module_tag.to_string());
        }
    }
    f
}

fn check_paired_mix_abi(
    aic_abi: &[AbiParamBinding],
    aiv_abi: &[AbiParamBinding],
    contract: &KernelContract,
) -> Option<String> {
    if aic_abi.len() != aiv_abi.len() {
        return Some(format!(
            "AIC entry parameter count ({}) disagrees with AIV entry parameter count ({})",
            aic_abi.len(),
            aiv_abi.len()
        ));
    }
    for (ba, bv) in aic_abi.iter().zip(aiv_abi.iter()) {
        if ba.param_index != bv.param_index
            || ba.byte_width != bv.byte_width
            || ba.binding_kind != bv.binding_kind
            || ba.contract_target != bv.contract_target
            || ba.ir_type != bv.ir_type
        {
            return Some(format!(
                "AIC and AIV parameter #{} bindings diverge ('{}' : '{}' vs '{}' : '{}')",
                ba.param_index, ba.contract_target, ba.ir_type, bv.contract_target, bv.ir_type
            ));
        }
    }
    if let Some(ref prov) = contract.provenance {
        if !prov.signature.is_empty() {
            let non_hacc_count = aic_abi
                .iter()
                .filter(|b| !b.binding_kind.starts_with("hacc_"))
                .count();
            if prov.signature.len() != non_hacc_count && prov.signature.len() != aic_abi.len() {
                return Some(format!(
                    "Contract provenance.signature arity ({}) disagrees with paired MIX ABI ({} user args, {} total args)",
                    prov.signature.len(),
                    non_hacc_count,
                    aic_abi.len()
                ));
            }
        }
    }
    None
}

fn run_paired_mix_prover(
    primary_side: &PreparedSide,
    peer_side: &PreparedSide,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (SafetyOutcome, Vec<Finding>) {
    let default_witness = match SmtContext::new(contract) {
        Ok(c) => c.default_dim_point(),
        Err(e) => {
            let f = Finding::inconclusive("solver", "SOLVER_INCONCLUSIVE", e);
            return (Outcome::Inconclusive(vec![f.clone()]), vec![f]);
        }
    };

    let (aic_side, aiv_side) = match (
        primary_side.safety_kernel.core_role,
        peer_side.safety_kernel.core_role,
    ) {
        (CoreRole::MixAic, CoreRole::MixAiv) => (primary_side, peer_side),
        (CoreRole::MixAiv, CoreRole::MixAic) => (peer_side, primary_side),
        (r_a, r_b) => {
            let f = Finding::violation(
                "abi",
                "MIX_CORE_ROLE_MISMATCH",
                format!(
                    "Paired verification requires complementary MixAic + MixAiv modules (got {:?} and {:?})",
                    r_a, r_b
                ),
                default_witness,
            );
            return (Outcome::Refuted(vec![CheckedViolation(f.clone())]), vec![f]);
        }
    };

    if let Some(abi_err) =
        check_paired_mix_abi(&aic_side.abi_bindings, &aiv_side.abi_bindings, contract)
    {
        let mut cfields = Vec::new();
        if contract.provenance.is_some() {
            cfields.push("provenance.signature".to_string());
        }
        let f = Finding::violation(
            "abi",
            "MIX_ABI_SIGNATURE_MISMATCH",
            abi_err,
            default_witness,
        )
        .with_contract_fields(cfields);
        return (Outcome::Refuted(vec![CheckedViolation(f.clone())]), vec![f]);
    }

    let before = z3.failed_static;
    let mut aic_safety_k = aic_side.safety_kernel.clone();
    aic_safety_k.has_unresolved_peer_sync = false;
    let mut aic_val_k = aic_side.val_kernel.clone();
    aic_val_k.has_unresolved_peer_sync = false;

    let mut aiv_safety_k = aiv_side.safety_kernel.clone();
    aiv_safety_k.has_unresolved_peer_sync = false;
    let mut aiv_val_k = aiv_side.val_kernel.clone();
    aiv_val_k.has_unresolved_peer_sync = false;

    let has_unsupported = !aic_safety_k.unsupported_reasons.is_empty()
        || !aic_val_k.unsupported_reasons.is_empty()
        || !aiv_safety_k.unsupported_reasons.is_empty()
        || !aiv_val_k.unsupported_reasons.is_empty();

    z3.obligation_group = "num_aic";
    let (aic_num_f, aic_num_u, aic_f2i) =
        verify_numerical_domain(&aic_side.raw_cfg, &aic_val_k, contract, arch, z3);
    z3.obligation_group = "num_aiv";
    let (aiv_num_f, aiv_num_u, aiv_f2i) =
        verify_numerical_domain(&aiv_side.raw_cfg, &aiv_val_k, contract, arch, z3);

    z3.obligation_group = "mem_aic";
    let (aic_mem_f, mut all_unknowns) = verify_memory_safety_paired(
        &aic_safety_k,
        Some(&aiv_safety_k),
        contract,
        arch,
        &aic_f2i,
        z3,
        aic_side.division_witness.as_ref(),
    );
    z3.obligation_group = "mem_aiv";
    let (aiv_mem_f, aiv_mem_u) = verify_memory_safety_paired(
        &aiv_safety_k,
        Some(&aic_safety_k),
        contract,
        arch,
        &aiv_f2i,
        z3,
        aiv_side.division_witness.as_ref(),
    );

    z3.obligation_group = "sync_aic";
    let (aic_sync_f, aic_sync_u) = verify_synchronization(&aic_safety_k, contract, arch, z3);
    z3.obligation_group = "sync_aiv";
    let (aiv_sync_f, aiv_sync_u) = verify_synchronization(&aiv_safety_k, contract, arch, z3);
    z3.obligation_group = "sync_crosscore";
    let (pair_sync_f, pair_sync_u) =
        verify_paired_mix_synchronization(&aic_safety_k, &aiv_safety_k, contract, arch, z3);

    all_unknowns.extend(aiv_mem_u);
    all_unknowns.extend(aic_sync_u);
    all_unknowns.extend(aiv_sync_u);
    all_unknowns.extend(pair_sync_u);
    all_unknowns.extend(aic_num_u);
    all_unknowns.extend(aiv_num_u);

    let tagged_findings = aic_mem_f
        .into_iter()
        .chain(aic_sync_f)
        .chain(aic_num_f)
        .map(|f| stamp_finding_module(f, "aic"))
        .chain(
            aiv_mem_f
                .into_iter()
                .chain(aiv_sync_f)
                .chain(aiv_num_f)
                .map(|f| stamp_finding_module(f, "aiv")),
        )
        .chain(pair_sync_f);

    let mut concrete_violations: Vec<CheckedViolation> = Vec::new();
    let mut report_findings: Vec<Finding> = Vec::new();

    for f in tagged_findings {
        if let Some(opaque_reason) = unverified_opaque_witness_reason(&f.witness, &f.rule_id) {
            all_unknowns.push(opaque_reason);
            continue;
        }
        if has_unsupported && is_non_monotone_completeness_rule(&f.rule_id) {
            continue;
        }
        if contract
            .dim_order
            .iter()
            .any(|d| !f.witness.contains_key(d))
        {
            all_unknowns.push(format!("Incomplete dimension assignment for {}", f.rule_id));
            continue;
        }
        report_findings.push(f.clone());
        concrete_violations.push(CheckedViolation(f));
    }

    if aic_side.static_failure || aiv_side.static_failure || z3.failed_static > before {
        all_unknowns.push("Static exclusion lacks an independent UNSAT result".into());
    }

    let mut inc_findings: Vec<Finding> = Vec::new();
    for (mod_tag, side) in [("aic", aic_side), ("aiv", aiv_side)] {
        for r in side
            .safety_kernel
            .unsupported_reasons
            .iter()
            .chain(&side.val_kernel.unsupported_reasons)
            .collect::<std::collections::BTreeSet<_>>()
        {
            let mut locs = Vec::new();
            if let Some(sr) = side
                .safety_kernel
                .locations
                .unsupported_sites
                .get(r.as_str())
                .or_else(|| side.val_kernel.locations.unsupported_sites.get(r.as_str()))
            {
                locs.push(sr.into_module_location("primary", mod_tag));
            }
            let f = Finding::inconclusive("unsupported", "UNSUPPORTED_IR_CONSTRUCT", r.clone())
                .with_locations(locs);
            report_findings.push(f.clone());
            inc_findings.push(f);
        }
    }

    if !has_unsupported {
        let mut dedup_unknowns: Vec<String> = Vec::new();
        for ur in all_unknowns {
            if !dedup_unknowns.contains(&ur) {
                dedup_unknowns.push(ur);
            }
        }
        for ur in dedup_unknowns {
            let cfields = infer_inconclusive_contract_fields(&ur);
            let f = Finding::inconclusive("solver", "SOLVER_INCONCLUSIVE", ur)
                .with_contract_fields(cfields);
            report_findings.push(f.clone());
            inc_findings.push(f);
        }
    }

    let outcome = if !concrete_violations.is_empty() {
        Outcome::Refuted(concrete_violations)
    } else if !inc_findings.is_empty() {
        Outcome::Inconclusive(inc_findings)
    } else {
        Outcome::Proved
    };
    z3.obligation_group = "safety";
    for finding in &report_findings {
        z3.record(&format!(
            "{} {}",
            if matches!(finding.category.as_str(), "solver" | "unsupported") {
                "inconclusive"
            } else {
                "counterexample"
            },
            finding.rule_id
        ));
    }
    (outcome, report_findings)
}

pub fn verify_ir_file(
    ir_path: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    verify_ir_files(
        ir_path,
        None,
        contract_path,
        arch_or_path,
        archs_dir,
        dump_smt2,
    )
}

const PROVER_STACK_BYTES: usize = 32 * 1024 * 1024;

fn run_on_prover_stack<T, F>(f: F) -> Result<T, String>
where
    T: Send,
    F: FnOnce() -> Result<T, String> + Send,
{
    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .stack_size(PROVER_STACK_BYTES)
            .spawn_scoped(s, f)
            .map_err(|e| format!("Failed spawning prover worker thread: {}", e))?;
        match handle.join() {
            Ok(res) => res,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    })
}

pub fn verify_ir_files(
    ir_path: &Path,
    peer_ir_path: Option<&Path>,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    run_on_prover_stack(|| {
        verify_ir_files_inner(
            ir_path,
            peer_ir_path,
            contract_path,
            arch_or_path,
            archs_dir,
            dump_smt2,
        )
    })
}

fn verify_ir_files_inner(
    ir_path: &Path,
    peer_ir_path: Option<&Path>,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    let t0 = Instant::now();
    let ir_sha256 = read_file_sha256(ir_path)?;
    let peer_ir_sha256 = match peer_ir_path {
        Some(pp) => Some(read_file_sha256(pp)?),
        None => None,
    };
    let contract_sha256 = read_file_sha256(contract_path)?;
    let contract = load_contract(contract_path)?;
    let _ = SmtContext::new(&contract)?;
    let arch = resolve_arch_spec(arch_or_path, archs_dir)?;
    let mut z3 = Z3Process::spawn(dump_smt2.is_some())?;
    let side = prepare_side(ir_path, &contract, &arch, &mut z3)?;
    let peer_side_opt = match peer_ir_path {
        Some(pp) => Some(prepare_side(pp, &contract, &arch, &mut z3)?),
        None => None,
    };
    let (outcome, all_findings) = match peer_side_opt.as_ref() {
        Some(peer_side) => run_paired_mix_prover(&side, peer_side, &contract, &arch, &mut z3),
        None => run_safety_prover(&side, &contract, &arch, &mut z3),
    };

    let (verdict, shapes) = match outcome {
        Outcome::Refuted(_) => (Verdict::Refuted, Vec::new()),
        Outcome::Inconclusive(_) => (Verdict::Unknown, Vec::new()),
        Outcome::Proved => {
            let mut shape_z3 = Z3Process::spawn(false)?;
            let syn =
                synthesize_critical_shapes(&side.safety_kernel, &contract, &arch, &mut shape_z3);
            (Verdict::Proved, syn)
        }
    };

    if let Some(cert_path) = dump_smt2 {
        let mut cert_text = z3.export_certificate();
        for f in &all_findings {
            cert_text.push_str(&format!(
                "\n; finding {:?} witness {:?}\n",
                f.rule_id, f.witness
            ));
        }
        fs::write(cert_path, cert_text).map_err(|e| {
            format!(
                "Failed writing SMT2 certificate '{}': {}",
                cert_path.display(),
                e
            )
        })?;
    }

    let slice_stats = match peer_side_opt.as_ref() {
        Some(ps) => SliceStats {
            total_insts: side.safety_kernel.slice_stats.total_insts
                + ps.safety_kernel.slice_stats.total_insts,
            retained_insts: side.safety_kernel.slice_stats.retained_insts
                + ps.safety_kernel.slice_stats.retained_insts,
            pruned_compute_insts: side.safety_kernel.slice_stats.pruned_compute_insts
                + ps.safety_kernel.slice_stats.pruned_compute_insts,
        },
        None => side.safety_kernel.slice_stats,
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let artifacts = ArtifactIdentity {
        ir_sha256,
        peer_ir_sha256,
        baseline_ir_sha256: None,
        contract_sha256,
        arch_sha256: arch.raw_sha256,
    };
    Ok(VerificationReport {
        kernel_name: side.safety_kernel.name,
        arch_id: arch.arch_id,
        frontend: side.safety_kernel.frontend,
        artifacts,
        verdict,
        exit_code: verdict.exit_code(),
        elapsed_ms,
        slice_stats,
        abi_bindings: side.abi_bindings,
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
    run_on_prover_stack(|| {
        let contract = load_contract(contract_path)?;
        let _ = SmtContext::new(&contract)?;
        let arch = resolve_arch_spec(arch_or_path, archs_dir)?;
        let raw_cfg = lift_ir_file(ir_path, &contract, &arch)?;
        let mut z3 = Z3Process::spawn(false)?;
        let kernel = analyze_with_contract(&raw_cfg, false, &contract, &arch, &mut z3)?;
        let shapes = synthesize_critical_shapes(&kernel, &contract, &arch, &mut z3);
        Ok((kernel.name, arch.arch_id, shapes))
    })
}

fn check_abi_alignment(
    base_abi: &[AbiParamBinding],
    cand_abi: &[AbiParamBinding],
    mode: Option<AbiBindingMode>,
) -> Option<String> {
    if mode == Some(AbiBindingMode::RawBytes) {
        return None;
    }
    let signature = |bindings: &[AbiParamBinding]| {
        let mut entries = bindings
            .iter()
            .map(|b| {
                (
                    b.param_index,
                    b.byte_offset,
                    b.byte_width,
                    b.binding_kind.clone(),
                    b.contract_target.clone(),
                    b.ir_type.clone(),
                    b.access.clone(),
                )
            })
            .collect::<Vec<_>>();
        entries.sort();
        entries
    };
    if signature(base_abi) != signature(cand_abi) {
        return Some("Typed ABI parameter locations, widths, types or roles differ".into());
    }
    None
}

pub fn verify_equivalence_files(
    baseline_ir: &Path,
    candidate_ir: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    run_on_prover_stack(|| {
        verify_equivalence_files_inner(
            baseline_ir,
            candidate_ir,
            contract_path,
            arch_or_path,
            archs_dir,
            dump_smt2,
        )
    })
}

fn verify_equivalence_files_inner(
    baseline_ir: &Path,
    candidate_ir: &Path,
    contract_path: &Path,
    arch_or_path: &str,
    archs_dir: Option<&Path>,
    dump_smt2: Option<&Path>,
) -> Result<VerificationReport, String> {
    let t0 = Instant::now();
    let baseline_ir_sha256 = read_file_sha256(baseline_ir)?;
    let ir_sha256 = read_file_sha256(candidate_ir)?;
    let contract_sha256 = read_file_sha256(contract_path)?;
    let contract = load_contract(contract_path)?;
    let _ = SmtContext::new(&contract)?;
    let arch = resolve_arch_spec(arch_or_path, archs_dir)?;

    let mut z3 = Z3Process::spawn(dump_smt2.is_some())?;
    z3.record("baseline");
    let base_side = prepare_side(baseline_ir, &contract, &arch, &mut z3)?;
    z3.record("candidate");
    let cand_side = prepare_side(candidate_ir, &contract, &arch, &mut z3)?;

    let equiv_outcome: EquivOutcome = if let Some(abi_msg) = check_abi_alignment(
        &base_side.abi_bindings,
        &cand_side.abi_bindings,
        contract.abi_mode,
    ) {
        Outcome::Inconclusive(vec![Finding::inconclusive(
            "equivalence",
            "EQUIVALENCE_ABI_TYPE_MISMATCH",
            abi_msg,
        )
        .with_contract_fields(vec!["abi_mode".to_string()])])
    } else {
        z3.record("baseline");
        let (base_safety, _) = run_safety_prover(&base_side, &contract, &arch, &mut z3);
        z3.record("candidate");
        let (cand_safety, _) = run_safety_prover(&cand_side, &contract, &arch, &mut z3);

        match (base_safety, cand_safety) {
            (Outcome::Proved, Outcome::Proved) => {
                z3.obligation_group = "equivalence";
                let has_tol = contract.output_tolerances.values().any(|t| t.is_nonzero());
                let snap = z3.snapshot();
                let (mut iso_findings, mut iso_unknowns) = verify_schedule_isomorphism(
                    &base_side.val_kernel,
                    &cand_side.val_kernel,
                    &contract,
                    &arch,
                    &mut z3,
                );
                if z3.failed_static != 0 {
                    iso_unknowns.push("Unproved static equivalence obligation".into());
                }
                if has_tol && iso_findings.is_empty() && !iso_unknowns.is_empty() {
                    z3.restore(snap);
                    let (cf, mut cu) = crate::coord_equiv::verify_coordinate_bounded_equivalence(
                        &base_side.raw_cfg,
                        &base_side.val_kernel,
                        &cand_side.raw_cfg,
                        &cand_side.val_kernel,
                        &contract,
                        &arch,
                        &mut z3,
                    );
                    if z3.failed_static != 0 {
                        cu.push("Unproved static coordinate equivalence obligation".into());
                    }
                    iso_findings = cf;
                    iso_unknowns = cu;
                }
                if !iso_findings.is_empty() {
                    Outcome::Refuted(iso_findings.into_iter().map(CheckedSeparation).collect())
                } else if !iso_unknowns.is_empty() {
                    Outcome::Inconclusive(
                        iso_unknowns
                            .into_iter()
                            .map(|ur| {
                                Finding::inconclusive("equivalence", "EQUIVALENCE_INCONCLUSIVE", ur)
                            })
                            .collect(),
                    )
                } else {
                    Outcome::Proved
                }
            }
            (Outcome::Proved, Outcome::Refuted(cand_v)) => {
                let mandatory = cand_v.into_iter().find(|v| {
                    is_mandatory_deterministic_violation(&v.0.rule_id)
                        && unverified_opaque_witness_reason(&v.0.witness, &v.0.rule_id).is_none()
                });
                if let Some(mv) = mandatory {
                    let mut w = mv.0.witness.clone();
                    w.insert("failing_side".to_string(), 1);
                    Outcome::Refuted(vec![CheckedSeparation(
                        Finding::violation(
                            "equivalence",
                            "WELL_DEFINEDNESS_SEPARATION",
                            format!(
                                "Baseline is defined throughout the contract domain. Definedness differs at the witness because the candidate violates {}: {}",
                                mv.0.rule_id, mv.0.message
                            ),
                            w,
                        )
                        .with_locations(mv.0.locations)
                        .with_contract_fields(mv.0.contract_fields)
                        .with_storage_inputs(mv.0.storage_inputs),
                    )])
                } else {
                    Outcome::Inconclusive(vec![Finding::inconclusive(
                        "equivalence",
                        "EQUIVALENCE_INCONCLUSIVE",
                        "Candidate admits schedule-dependent hazard without proved universal failure",
                    )])
                }
            }
            (Outcome::Refuted(base_v), Outcome::Proved) => {
                let mandatory = base_v.into_iter().find(|v| {
                    is_mandatory_deterministic_violation(&v.0.rule_id)
                        && unverified_opaque_witness_reason(&v.0.witness, &v.0.rule_id).is_none()
                });
                if let Some(mv) = mandatory {
                    let mut w = mv.0.witness.clone();
                    w.insert("failing_side".to_string(), 0);
                    Outcome::Refuted(vec![CheckedSeparation(
                        Finding::violation(
                            "equivalence",
                            "WELL_DEFINEDNESS_SEPARATION",
                            format!(
                                "Candidate is defined throughout the contract domain. Definedness differs at the witness because the baseline violates {}: {}",
                                mv.0.rule_id, mv.0.message
                            ),
                            w,
                        )
                        .with_locations(mv.0.locations)
                        .with_contract_fields(mv.0.contract_fields)
                        .with_storage_inputs(mv.0.storage_inputs),
                    )])
                } else {
                    Outcome::Inconclusive(vec![Finding::inconclusive(
                        "equivalence",
                        "EQUIVALENCE_INCONCLUSIVE",
                        "Baseline admits schedule-dependent hazard without proved universal failure",
                    )])
                }
            }
            _ => Outcome::Inconclusive(vec![Finding::inconclusive(
                "equivalence",
                "EQUIVALENCE_INCONCLUSIVE",
                "Neither side is proved universally well-defined; bilateral equivalence inconclusive",
            )]),
        }
    };

    let (verdict, findings, shapes) = match equiv_outcome {
        Outcome::Proved => {
            let mut shape_z3 = Z3Process::spawn(false)?;
            let syn = synthesize_critical_shapes(
                &cand_side.safety_kernel,
                &contract,
                &arch,
                &mut shape_z3,
            );
            (Verdict::Proved, Vec::new(), syn)
        }
        Outcome::Refuted(seps) => (
            Verdict::Refuted,
            seps.into_iter().map(|s| s.0).collect(),
            Vec::new(),
        ),
        Outcome::Inconclusive(inc) => (Verdict::Unknown, inc, Vec::new()),
    };

    if let Some(cert_path) = dump_smt2 {
        z3.obligation_group = "equivalence";
        for f in &findings {
            z3.record(&format!(
                "{} {}",
                if verdict == Verdict::Unknown {
                    "inconclusive"
                } else {
                    "counterexample"
                },
                f.rule_id
            ));
        }
        let cert_text = z3.export_certificate();
        fs::write(cert_path, cert_text).map_err(|e| {
            format!(
                "Failed writing SMT2 certificate '{}': {}",
                cert_path.display(),
                e
            )
        })?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let artifacts = ArtifactIdentity {
        ir_sha256,
        peer_ir_sha256: None,
        baseline_ir_sha256: Some(baseline_ir_sha256),
        contract_sha256,
        arch_sha256: arch.raw_sha256,
    };
    Ok(VerificationReport {
        kernel_name: cand_side.safety_kernel.name,
        arch_id: arch.arch_id,
        frontend: cand_side.safety_kernel.frontend,
        artifacts,
        verdict,
        exit_code: verdict.exit_code(),
        elapsed_ms,
        slice_stats: SliceStats {
            total_insts: cand_side.safety_kernel.slice_stats.total_insts,
            retained_insts: cand_side.safety_kernel.slice_stats.retained_insts,
            pruned_compute_insts: cand_side.safety_kernel.slice_stats.pruned_compute_insts,
        },
        abi_bindings: cand_side.abi_bindings,
        findings,
        critical_shapes: shapes,
    })
}
