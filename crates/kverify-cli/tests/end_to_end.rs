#![deny(warnings)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use kverify_core::contract::Verdict;
use kverify_prover::engine::{synthesize_only_file, verify_equivalence_files, verify_ir_file};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(|p| p.parent()) {
        Some(root) => root.to_path_buf(),
        None => panic!("Failed resolving workspace root"),
    }
}

fn assert_manifest(script: &str) {
    let mut lines = script.lines();
    let count = lines
        .next()
        .expect("manifest")
        .strip_prefix("; obligations ")
        .expect("obligations")
        .parse::<usize>()
        .expect("count");
    let mut obligations = 0;
    let mut queries = 0;
    let mut pending = None;
    for line in lines {
        if let Some(item) = line.strip_prefix("; obligation ") {
            assert!(pending.is_none());
            obligations += 1;
            let mut fields = item.split_whitespace();
            assert_eq!(
                fields.next().expect("id").parse::<usize>().expect("number"),
                obligations
            );
            let group = fields.next().expect("group");
            if let Some(result) = fields.next().expect("status").strip_prefix("smt_") {
                pending = Some(format!("; query {obligations} {group} expected {result}"));
            }
        } else if line.starts_with("; query ") {
            assert_eq!(pending.take().as_deref(), Some(line));
            queries += 1;
        }
    }
    assert!(pending.is_none() && queries > 0);
    assert_eq!(obligations, count);
    assert_eq!(obligations, queries);
    assert_eq!(queries, script.matches("(check-sat)").count());
}

fn has_rule(rules: &[String], target: &str) -> bool {
    rules.iter().any(|r| r == target)
}

#[test]
fn verify_cuda13_nvcc_authentic_corpus() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cdir = root.join("corpus").join("cuda13_nvcc");

    let cases: Vec<(&str, &str, &str, Verdict, Option<&str>)> = vec![
        (
            "real_cuda_cpasync.ptx",
            "real_cuda_cpasync.contract.json",
            "cuda_sm80",
            Verdict::Proved,
            None,
        ),
        (
            "real_cuda_cpasync_nowait.ptx",
            "real_cuda_cpasync.contract.json",
            "cuda_sm80",
            Verdict::Refuted,
            Some("PIPELINE_WRAP_RACE"),
        ),
        (
            "real_cuda_rmsnorm_clean.ptx",
            "real_cuda_rmsnorm.contract.json",
            "cuda_sm80",
            Verdict::Proved,
            None,
        ),
        (
            "real_cuda_rmsnorm_nobar.ptx",
            "real_cuda_rmsnorm.contract.json",
            "cuda_sm80",
            Verdict::Refuted,
            Some("INTRA_CTA_SHARED_RACE"),
        ),
        (
            "real_cuda_int32_overflow.ptx",
            "real_cuda_strided.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
        (
            "real_cuda_int64_safe.ptx",
            "real_cuda_strided.contract.json",
            "cuda_sm90a",
            Verdict::Proved,
            None,
        ),
        (
            "real_hopper_tma.ptx",
            "real_hopper_tma.contract.json",
            "cuda_sm90a",
            Verdict::Unknown,
            Some("SOLVER_INCONCLUSIVE"),
        ),
        (
            "real_hopper_tma_clean.ptx",
            "real_hopper_tma.contract.json",
            "cuda_sm90a",
            Verdict::Unknown,
            Some("SOLVER_INCONCLUSIVE"),
        ),
        (
            "real_hopper_tma_s2g_nofence.ptx",
            "real_hopper_tma_s2g.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("MISSING_DATAPATH_COHERENCE"),
        ),
        (
            "real_hopper_tma_s2g_fenced.ptx",
            "real_hopper_tma_s2g.contract.json",
            "cuda_sm90a",
            Verdict::Proved,
            None,
        ),
        (
            "real_flashinfer_rmsnorm.ptx",
            "real_flashinfer_rmsnorm.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
        (
            "real_flashinfer_rmsnorm_fixed64.ptx",
            "real_flashinfer_rmsnorm.contract.json",
            "cuda_sm90a",
            Verdict::Proved,
            None,
        ),
    ];

    for (ir_file, contract_file, arch_id, expected_verdict, expected_rule) in cases {
        let rep = verify_ir_file(
            &cdir.join(ir_file),
            &cdir.join(contract_file),
            arch_id,
            Some(&archs_dir),
            None,
        )
        .expect("cuda13 verification run");

        assert_eq!(
            rep.verdict, expected_verdict,
            "Unexpected verdict on {}: {:?}",
            ir_file, rep.findings
        );
        assert_eq!(rep.exit_code, expected_verdict.exit_code());
        assert_eq!(rep.frontend, "ptx");

        let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
        match expected_rule {
            None => {
                assert!(rep.findings.is_empty());
                assert!(!rep.critical_shapes.is_empty());
            }
            Some(rule) => {
                assert!(
                    has_rule(&rules, rule),
                    "Expected rule {} on {}, got {:?}",
                    rule,
                    ir_file,
                    rules
                );
                if rule != "SOLVER_INCONCLUSIVE" {
                    assert!(rep.findings.iter().any(|f| !f.witness.is_empty()));
                }
            }
        }

        if ir_file == "real_flashinfer_rmsnorm.ptx" {
            let f = rep
                .findings
                .iter()
                .find(|x| x.rule_id == "NARROW_INTEGER_OVERFLOW")
                .expect("flashinfer overflow finding");
            let bx = *f.witness.get("block_idx").expect("block_idx witness");
            let d = *f.witness.get("d").expect("d witness");
            assert!(bx * d > (u32::MAX as i64));
        }
    }
}

#[test]
fn verify_cann91_bishengir_hivm_authentic_corpus() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cdir = root.join("corpus").join("cann91_bishengir");

    let cases: Vec<(&str, &str, Verdict, Option<&str>)> = vec![
        (
            "vadd_hivm_sync_before.mlir",
            "vadd_hivm.contract.json",
            Verdict::Refuted,
            Some("CROSS_UNIT_VISIBILITY_RACE"),
        ),
        (
            "vadd_hivm_sync_after.mlir",
            "vadd_hivm.contract.json",
            Verdict::Refuted,
            Some("SEMAPHORE_CAPACITY_OVERFLOW"),
        ),
        (
            "vadd_unaligned_hivm_after.mlir",
            "vadd_unaligned_hivm.contract.json",
            Verdict::Refuted,
            Some("GM_OUT_OF_BOUNDS"),
        ),
        (
            "mm_hivm_sync_before.mlir",
            "mm_hivm.contract.json",
            Verdict::Refuted,
            Some("PIPELINE_WRAP_RACE"),
        ),
        (
            "mm_hivm_sync_after.mlir",
            "mm_hivm.contract.json",
            Verdict::Proved,
            None,
        ),
        (
            "matmul_hivm_sync_before.mlir",
            "matmul_aligned_mn.contract.json",
            Verdict::Refuted,
            Some("PIPELINE_WRAP_RACE"),
        ),
        (
            "matmul_hivm_sync_after.mlir",
            "matmul_aligned_mn.contract.json",
            Verdict::Refuted,
            Some("SEMAPHORE_CAPACITY_OVERFLOW"),
        ),
        (
            "matmul_hivm_sync_after.mlir",
            "matmul_hivm.contract.json",
            Verdict::Refuted,
            Some("GM_OUT_OF_BOUNDS"),
        ),
        (
            "matmul_masked_hivm_sync_before.mlir",
            "matmul_hivm.contract.json",
            Verdict::Refuted,
            Some("PIPELINE_WRAP_RACE"),
        ),
        (
            "matmul_masked_hivm_sync_after.mlir",
            "matmul_hivm.contract.json",
            Verdict::Refuted,
            Some("SEMAPHORE_CAPACITY_OVERFLOW"),
        ),
    ];

    for (ir_file, contract_file, expected_verdict, expected_rule) in cases {
        let rep = verify_ir_file(
            &cdir.join(ir_file),
            &cdir.join(contract_file),
            "ascend_dav_c220",
            Some(&archs_dir),
            None,
        )
        .expect("bishengir hivm verification run");

        assert_eq!(
            rep.verdict, expected_verdict,
            "Unexpected verdict on {} with {}: {:?}",
            ir_file, contract_file, rep.findings
        );
        assert_eq!(rep.exit_code, expected_verdict.exit_code());
        assert_eq!(rep.frontend, "hivm_mlir");

        let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
        match expected_rule {
            None => {
                assert!(rep.findings.is_empty());
                assert!(!rep.critical_shapes.is_empty());
            }
            Some(rule) => {
                assert!(
                    has_rule(&rules, rule),
                    "Expected rule {} on {} ({}), got {:?}",
                    rule,
                    ir_file,
                    contract_file,
                    rules
                );
                assert!(rep.findings.iter().any(|f| !f.witness.is_empty()));
            }
        }
    }
}

#[test]
fn verify_cann91_bisheng_llvm15_authentic_corpus_and_equiv() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cdir = root.join("corpus").join("cann91_bisheng_llvm");

    let cases: Vec<(&str, &str, Verdict, Option<&str>)> = vec![
        (
            "bisheng_cce_dcci_missing.ll",
            "bisheng_cce_dcci.contract.json",
            Verdict::Refuted,
            Some("MISSING_DATAPATH_COHERENCE"),
        ),
        (
            "bisheng_cce_dcci_fenced.ll",
            "bisheng_cce_dcci.contract.json",
            Verdict::Proved,
            None,
        ),
        (
            "bisheng_cce_syncall_overwave.ll",
            "bisheng_cce_2arg.contract.json",
            Verdict::Refuted,
            Some("GLOBAL_BARRIER_RESIDENCY_DEADLOCK"),
        ),
        (
            "bisheng_cce_ub_reserved_overflow.ll",
            "bisheng_cce_2arg.contract.json",
            Verdict::Refuted,
            Some("SRAM_BOUNDS_OR_ALIGNMENT_VIOLATION"),
        ),
        (
            "bisheng_cce_vadd_baseline.ll",
            "bisheng_cce_vadd.contract.json",
            Verdict::Proved,
            None,
        ),
    ];

    for (ir_file, contract_file, expected_verdict, expected_rule) in cases {
        let rep = verify_ir_file(
            &cdir.join(ir_file),
            &cdir.join(contract_file),
            "ascend_dav_c220",
            Some(&archs_dir),
            None,
        )
        .expect("bisheng llvm15 verification run");

        assert_eq!(
            rep.verdict, expected_verdict,
            "Unexpected verdict on {}: {:?}",
            ir_file, rep.findings
        );
        assert_eq!(rep.exit_code, expected_verdict.exit_code());
        assert_eq!(rep.frontend, "ascend_llvm");

        let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
        match expected_rule {
            None => {
                assert!(rep.findings.is_empty());
                assert!(!rep.critical_shapes.is_empty());
            }
            Some(rule) => {
                assert!(
                    has_rule(&rules, rule),
                    "Expected rule {} on {}, got {:?}",
                    rule,
                    ir_file,
                    rules
                );
            }
        }
    }

    let eq_rep = verify_equivalence_files(
        &cdir.join("bisheng_cce_vadd_baseline.ll"),
        &cdir.join("bisheng_cce_vadd_commuted.ll"),
        &cdir.join("bisheng_cce_vadd.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("bisheng llvm15 equivalence run");
    assert_eq!(eq_rep.verdict, Verdict::Proved);
    assert_eq!(eq_rep.exit_code, 0);
    assert!(eq_rep.findings.is_empty());
}

#[test]
fn verify_cli_exit_codes_shape_synthesis_and_offline_z3_certificate_replay() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cuda_dir = root.join("corpus").join("cuda13_nvcc");
    let hivm_dir = root.join("corpus").join("cann91_bishengir");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));

    let (_, _, shapes) = synthesize_only_file(
        &hivm_dir.join("vadd_hivm_sync_after.mlir"),
        &hivm_dir.join("vadd_hivm.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
    )
    .expect("synthesize_only_file");
    assert!(shapes.len() >= 4);

    let source = cuda_dir.join("real_cuda_int64_safe.ptx");
    let mismatched_cli = Command::new(&bin)
        .arg("check")
        .arg(&source)
        .arg("--contract")
        .arg(hivm_dir.join("mm_hivm.contract.json"))
        .args(["--arch", "nonexistent_silicon_profile", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run unknown arch check");
    assert_eq!(mismatched_cli.status.code(), Some(2));
    assert!(mismatched_cli.stdout.is_empty() && !mismatched_cli.stderr.is_empty());

    for cuda_arch in ["cuda_sm80", "cuda_sm90a", "cuda_sm100a", "cuda_sm120"] {
        let out = Command::new(&bin)
            .arg("check")
            .arg(&source)
            .arg("--contract")
            .arg(cuda_dir.join("real_cuda_strided.contract.json"))
            .args(["--arch", cuda_arch, "--archs-dir"])
            .arg(&archs_dir)
            .output()
            .expect("run cuda arch check");
        assert_eq!(out.status.code(), Some(0), "failed on {cuda_arch}");
    }
    for ascend_arch in [
        "ascend_dav_c220",
        "ascend_dav_c220_hivm",
        "ascend_dav_c310",
        "ascend_dav_m200",
    ] {
        let out = Command::new(&bin)
            .arg("check")
            .arg(hivm_dir.join("mm_hivm_sync_after.mlir"))
            .arg("--contract")
            .arg(hivm_dir.join("mm_hivm.contract.json"))
            .args(["--arch", ascend_arch, "--archs-dir"])
            .arg(&archs_dir)
            .output()
            .expect("run ascend arch check");
        assert_eq!(out.status.code(), Some(0), "failed on {ascend_arch}");
    }

    let tmp_cert = std::env::temp_dir().join("kverify_e2e_flashinfer_fixed64.smt2");
    let _ = fs::remove_file(&tmp_cert);

    let ok_out = Command::new(&bin)
        .arg("check")
        .arg(cuda_dir.join("real_flashinfer_rmsnorm_fixed64.ptx"))
        .arg("--contract")
        .arg(cuda_dir.join("real_flashinfer_rmsnorm.contract.json"))
        .arg("--arch")
        .arg("cuda_sm90a")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&tmp_cert)
        .output()
        .expect("run kverify check proved");
    assert_eq!(ok_out.status.code(), Some(0));
    assert!(tmp_cert.exists());

    let z3_replay = Command::new("z3")
        .arg(&tmp_cert)
        .output()
        .expect("independent z3 replay on exported certificate");
    assert!(z3_replay.status.success());
    let z3_stdout = String::from_utf8(z3_replay.stdout).expect("utf8 z3 stdout");
    let z3_lines: Vec<&str> = z3_stdout
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!z3_lines.is_empty());
    for ln in &z3_lines {
        assert_eq!(
            *ln, "unsat",
            "Certificate obligation did not replay unsat: {}",
            ln
        );
    }
    let _ = fs::remove_file(&tmp_cert);

    let tmp_hivm_cert = std::env::temp_dir().join("kverify_e2e_hivm_matmul_masked.smt2");
    let _ = fs::remove_file(&tmp_hivm_cert);
    let hivm_ok = Command::new(&bin)
        .arg("check")
        .arg(hivm_dir.join("mm_hivm_sync_after.mlir"))
        .arg("--contract")
        .arg(hivm_dir.join("mm_hivm.contract.json"))
        .arg("--arch")
        .arg("ascend_dav_c220")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&tmp_hivm_cert)
        .output()
        .expect("run kverify check hivm proved");
    assert_eq!(hivm_ok.status.code(), Some(0));
    assert!(tmp_hivm_cert.exists());
    let z3_hivm_replay = Command::new("z3")
        .arg(&tmp_hivm_cert)
        .output()
        .expect("independent z3 replay on hivm certificate");
    assert!(z3_hivm_replay.status.success());
    let z3_hivm_stdout = String::from_utf8(z3_hivm_replay.stdout).expect("utf8 z3 hivm stdout");
    let z3_hivm_lines: Vec<&str> = z3_hivm_stdout
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!z3_hivm_lines.is_empty());
    for ln in &z3_hivm_lines {
        assert_eq!(
            *ln, "unsat",
            "HIVM certificate obligation did not replay unsat: {}",
            ln
        );
    }
    let _ = fs::remove_file(&tmp_hivm_cert);

    let ref_out = Command::new(&bin)
        .arg("check")
        .arg(cuda_dir.join("real_flashinfer_rmsnorm.ptx"))
        .arg("--contract")
        .arg(cuda_dir.join("real_flashinfer_rmsnorm.contract.json"))
        .arg("--arch")
        .arg("cuda_sm90a")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .output()
        .expect("run kverify check refuted");
    assert_eq!(ref_out.status.code(), Some(1));

    let bad_out = Command::new(&bin)
        .arg("check")
        .arg(cuda_dir.join("nonexistent_missing_ir.ptx"))
        .arg("--contract")
        .arg(cuda_dir.join("real_flashinfer_rmsnorm.contract.json"))
        .arg("--arch")
        .arg("cuda_sm90a")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .output()
        .expect("run kverify fail-closed exit 2");
    assert_eq!(bad_out.status.code(), Some(2));
}

#[test]
fn verify_multidimensional_grid_bitfield_abi_and_divisor_contracts() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cdir = root.join("corpus").join("cuda13_nvcc");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));

    let cases: Vec<(&str, &str, &str, Verdict, Option<&str>)> = vec![
        (
            "hopper_ue8m0_2d_grid_narrow_stride.ptx",
            "hopper_ue8m0_2d_grid_narrow_stride.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
        (
            "blackwell_transpose_pack_bitmask.ptx",
            "blackwell_transpose_pack_bitmask.contract.json",
            "cuda_sm100a",
            Verdict::Proved,
            None,
        ),
        (
            "hopper_varlen_scheduler_divzero.ptx",
            "hopper_varlen_scheduler_divzero.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("INTEGER_DIVIDE_BY_ZERO"),
        ),
        (
            "cute_scheduler_idempotent_init.ptx",
            "cute_scheduler_idempotent_init.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("INTER_BLOCK_PHYSICAL_WRITE_RACE"),
        ),
        (
            "triton_2d_grid_row_stride_narrow.ptx",
            "triton_2d_grid_row_stride_narrow.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
        (
            "triton_warp_butterfly_rmsnorm.ptx",
            "triton_warp_butterfly_rmsnorm.contract.json",
            "cuda_sm90a",
            Verdict::Refuted,
            Some("INTRA_CTA_SHARED_RACE"),
        ),
    ];

    for (ir_file, contract_file, arch_id, expected_verdict, expected_rule) in cases {
        let rep = verify_ir_file(
            &cdir.join(ir_file),
            &cdir.join(contract_file),
            arch_id,
            Some(&archs_dir),
            None,
        )
        .expect("domain contract cuda verification");

        assert_eq!(
            rep.verdict, expected_verdict,
            "Unexpected verdict on {}: {:?}",
            ir_file, rep.findings
        );
        assert_eq!(rep.exit_code, expected_verdict.exit_code());
        let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
        match expected_rule {
            None => assert!(rep.findings.is_empty()),
            Some(rule) => {
                assert!(
                    has_rule(&rules, rule),
                    "Missing rule {} in {:?}",
                    rule,
                    rules
                );
                assert!(rep.findings.iter().any(|f| !f.witness.is_empty()));
            }
        }

        if ir_file == "hopper_varlen_scheduler_divzero.ptx" {
            let varlen_cert = std::env::temp_dir().join(format!(
                "kverify_varlen_divzero_{}.smt2",
                std::process::id()
            ));
            let varlen_dump = verify_ir_file(
                &cdir.join(ir_file),
                &cdir.join(contract_file),
                arch_id,
                Some(&archs_dir),
                Some(&varlen_cert),
            )
            .expect("varlen with certificate");
            assert_eq!(rep.verdict, varlen_dump.verdict);
            assert_eq!(rep.exit_code, varlen_dump.exit_code);
            assert_eq!(rep.findings, varlen_dump.findings);
            assert_eq!(rep.abi_bindings, varlen_dump.abi_bindings);
            assert_eq!(rep.critical_shapes, varlen_dump.critical_shapes);
            let varlen_smt = fs::read_to_string(&varlen_cert).expect("read varlen cert");
            assert_manifest(&varlen_smt);
            assert!(varlen_smt.contains("mem expected sat"));
            let z3_varlen = Command::new("z3")
                .arg(&varlen_cert)
                .output()
                .expect("z3 replay varlen cert");
            assert!(z3_varlen.status.success());
            assert!(z3_varlen.stderr.is_empty());
            let varlen_ans: Vec<&str> = std::str::from_utf8(&z3_varlen.stdout)
                .expect("utf8")
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            assert_eq!(varlen_ans.len(), varlen_smt.matches("(check-sat)").count());
            assert!(varlen_ans.contains(&"sat"));
            fs::remove_file(&varlen_cert).expect("remove varlen cert");

            let w = &rep
                .findings
                .iter()
                .find(|f| f.rule_id == "INTEGER_DIVIDE_BY_ZERO")
                .expect("division")
                .witness;
            for name in [
                "bits(%f7)",
                "%r172",
                "seqused_q[*]",
                "seqused_k[*]",
                "load(smem,0)",
            ] {
                assert_eq!(w[name], 0);
            }
            for name in ["param_14", "param_15"] {
                assert_eq!(w[&format!("{name}+4")], 1i64 << 31);
                assert_eq!(w[&format!("{name}+8")], 5);
            }
            assert!(w.keys().all(|k| !k.starts_with("__f2i_")));
        }
        if ir_file == "triton_2d_grid_row_stride_narrow.ptx" {
            let f = rep
                .findings
                .iter()
                .find(|x| x.rule_id == "NARROW_INTEGER_OVERFLOW")
                .expect("2d grid narrow overflow finding");
            let cy = *f.witness.get("ctaid_y").expect("ctaid_y witness");
            assert!(cy * 256 > (i32::MAX as i64));
        }
    }

    let tmp_cert = std::env::temp_dir().join("kverify_e2e_blackwell_transpose_pack.smt2");
    let _ = fs::remove_file(&tmp_cert);
    let cert_out = Command::new(&bin)
        .arg("check")
        .arg(cdir.join("blackwell_transpose_pack_bitmask.ptx"))
        .arg("--contract")
        .arg(cdir.join("blackwell_transpose_pack_bitmask.contract.json"))
        .arg("--arch")
        .arg("cuda_sm100a")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&tmp_cert)
        .output()
        .expect("export blackwell smt2 certificate");
    assert_eq!(cert_out.status.code(), Some(0));
    let z3_out = Command::new("z3")
        .arg(&tmp_cert)
        .output()
        .expect("z3 replay blackwell certificate");
    assert!(z3_out.status.success());
    let lines: Vec<String> = String::from_utf8(z3_out.stdout)
        .expect("utf8")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!lines.is_empty());
    for ln in &lines {
        assert_eq!(ln, "unsat");
    }
    let _ = fs::remove_file(&tmp_cert);
}

#[test]
fn verify_persistent_hivm_grid_tail_and_narrow_index_cast_contracts() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cdir = root.join("corpus").join("cann91_bishengir");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));

    let cases: Vec<(&str, &str, Verdict, Option<&str>)> = vec![
        (
            "persistent_group_norm_unguarded_tail.mlir",
            "persistent_group_norm.contract.json",
            Verdict::Refuted,
            Some("GM_OUT_OF_BOUNDS"),
        ),
        (
            "persistent_group_norm_guarded_tail.mlir",
            "persistent_group_norm.contract.json",
            Verdict::Refuted,
            Some("SEMAPHORE_CAPACITY_OVERFLOW"),
        ),
        (
            "vector_distance_i32_row_stride.mlir",
            "vector_distance_i32_row_stride.contract.json",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
        (
            "indirect_embedding_gather_i32_stride.mlir",
            "indirect_embedding_gather_i32_stride.contract.json",
            Verdict::Refuted,
            Some("NARROW_INTEGER_OVERFLOW"),
        ),
    ];

    for (ir_file, contract_file, expected_verdict, expected_rule) in cases {
        let rep = verify_ir_file(
            &cdir.join(ir_file),
            &cdir.join(contract_file),
            "ascend_dav_c220",
            Some(&archs_dir),
            None,
        )
        .expect("hivm persistent/narrow verification");

        assert_eq!(
            rep.verdict, expected_verdict,
            "Unexpected verdict on {}: {:?}",
            ir_file, rep.findings
        );
        assert_eq!(rep.exit_code, expected_verdict.exit_code());
        let rules: Vec<String> = rep.findings.iter().map(|f| f.rule_id.clone()).collect();
        match expected_rule {
            None => assert!(rep.findings.is_empty()),
            Some(rule) => {
                assert!(
                    has_rule(&rules, rule),
                    "Missing rule {} in {:?}",
                    rule,
                    rules
                );
                assert!(rep.findings.iter().any(|f| !f.witness.is_empty()));
            }
        }

        if ir_file == "persistent_group_norm_unguarded_tail.mlir" {
            let f = rep
                .findings
                .iter()
                .find(|x| x.rule_id == "GM_OUT_OF_BOUNDS")
                .expect("persistent group norm oob finding");
            let b_val = *f.witness.get("B").expect("B witness");
            let bid = *f.witness.get("block_idx").expect("block_idx witness");
            assert!(b_val >= 6);
            assert!(bid < 40);
            assert!((b_val * 8) % 40 != 0 || bid >= (b_val * 8) % 40);
        }
        if ir_file == "persistent_group_norm_guarded_tail.mlir" {
            assert!(!rep.findings.iter().any(|f| f.category == "numerical"));
        }
    }

    let tmp_cert = std::env::temp_dir().join("kverify_e2e_hivm_group_norm_guarded.smt2");
    let _ = fs::remove_file(&tmp_cert);
    let cert_out = Command::new(&bin)
        .arg("check")
        .arg(cdir.join("persistent_group_norm_guarded_tail.mlir"))
        .arg("--contract")
        .arg(cdir.join("persistent_group_norm.contract.json"))
        .arg("--arch")
        .arg("ascend_dav_c220")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&tmp_cert)
        .output()
        .expect("export hivm group_norm smt2 certificate");
    assert_eq!(cert_out.status.code(), Some(1));
    let z3_out = Command::new("z3")
        .arg(&tmp_cert)
        .output()
        .expect("z3 replay hivm group_norm certificate");
    assert!(z3_out.status.success());
    assert!(z3_out.stderr.is_empty());
    let lines: Vec<String> = String::from_utf8(z3_out.stdout)
        .expect("utf8")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!lines.is_empty());
    assert!(lines.iter().any(|ln| ln == "sat"));
    for ln in &lines {
        assert!(ln == "sat" || ln == "unsat");
    }
    let _ = fs::remove_file(&tmp_cert);
}

#[test]
fn verify_cross_ecosystem_launch_and_frame_abi_contracts() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let hivm_dir = root.join("corpus").join("cann91_bishengir");
    let cuda_dir = root.join("corpus").join("cuda13_nvcc");
    let llvm_dir = root.join("corpus").join("cann91_bisheng_llvm");
    let u16_ceiling = i64::from(u16::MAX);
    let i32_ceiling = i64::from(i32::MAX);

    let rtsq_unclamped = verify_ir_file(
        &hivm_dir.join("vadd_unaligned_hivm_after.mlir"),
        &hivm_dir.join("rtsq_u16_launch_unclamped.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("rtsq u16 unclamped launch check");
    assert_eq!(rtsq_unclamped.verdict, Verdict::Refuted);
    let launch_f = rtsq_unclamped
        .findings
        .iter()
        .find(|f| f.rule_id == "LAUNCH_ABI_OVERFLOW")
        .expect("expected LAUNCH_ABI_OVERFLOW on unclamped 1D u16 grid");
    let b_w = *launch_f.witness.get("B").expect("B witness");
    let s_w = *launch_f.witness.get("S").expect("S witness");
    let gx_w = *launch_f
        .witness
        .get("launch_grid_x")
        .expect("launch_grid_x witness");
    assert_eq!(gx_w, b_w * s_w);
    assert!(gx_w > u16_ceiling);

    let hivm_entry_i32 = verify_ir_file(
        &hivm_dir.join("flat_elementwise_entry_i32_abi.mlir"),
        &hivm_dir.join("full64g_flat_elementwise.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("64g hivm i32 entry parameter check");
    assert_eq!(hivm_entry_i32.verdict, Verdict::Refuted);
    let entry_f = hivm_entry_i32
        .findings
        .iter()
        .find(|f| f.rule_id == "NARROW_INTEGER_OVERFLOW")
        .expect("expected NARROW_INTEGER_OVERFLOW on 64g i32 entry parameter");
    let b64 = *entry_f.witness.get("B").expect("B witness");
    let s64 = *entry_f.witness.get("S").expect("S witness");
    assert!(b64 * s64 * 4096 > i32_ceiling);

    let hivm_entry_i64 = verify_ir_file(
        &hivm_dir.join("flat_elementwise_entry_i64_abi.mlir"),
        &hivm_dir.join("full64g_flat_elementwise.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("64g hivm i64 entry parameter check");
    assert_eq!(hivm_entry_i64.verdict, Verdict::Proved);
    assert!(hivm_entry_i64.findings.is_empty());

    let cuda_grid_y = verify_ir_file(
        &cuda_dir.join("blackwell_transpose_pack_bitmask.ptx"),
        &cuda_dir.join("blackwell_transpose_pack_grid_y_overflow.contract.json"),
        "cuda_sm100a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda 2d grid_y u16 overflow check");
    assert_eq!(cuda_grid_y.verdict, Verdict::Refuted);
    let gy_f = cuda_grid_y
        .findings
        .iter()
        .find(|f| f.rule_id == "LAUNCH_ABI_OVERFLOW")
        .expect("expected LAUNCH_ABI_OVERFLOW on cuda grid_y u16");
    let g_w = *gy_f.witness.get("G").expect("G witness");
    let gy_w = *gy_f
        .witness
        .get("launch_grid_y")
        .expect("launch_grid_y witness");
    assert_eq!(gy_w, g_w);
    assert!(gy_w > u16_ceiling);

    let cce_tiling_i32 = verify_ir_file(
        &llvm_dir.join("bisheng_cce_vadd_baseline.ll"),
        &llvm_dir.join("bisheng_cce_tiling_struct_i32.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("ascend c TilingData i32 overflow check");
    assert_eq!(cce_tiling_i32.verdict, Verdict::Refuted);
    let til_f = cce_tiling_i32
        .findings
        .iter()
        .find(|f| f.rule_id == "NARROW_INTEGER_OVERFLOW")
        .expect("expected NARROW_INTEGER_OVERFLOW on TilingData i32 field");
    let bt = *til_f.witness.get("B").expect("B witness");
    let st = *til_f.witness.get("S").expect("S witness");
    assert!(bt * st > i32_ceiling);

    let cce_tiling_i64 = verify_ir_file(
        &llvm_dir.join("bisheng_cce_vadd_baseline.ll"),
        &llvm_dir.join("bisheng_cce_tiling_struct_i64.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("ascend c TilingData i64 safe check");
    assert_eq!(cce_tiling_i64.verdict, Verdict::Proved);
    assert!(cce_tiling_i64.findings.is_empty());

    let cuda_2d_race = verify_ir_file(
        &cuda_dir.join("cuda_2d_grid_write_race.ptx"),
        &cuda_dir.join("cuda_2d_grid_write.contract.json"),
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda 2d inter-cta write race check");
    assert_eq!(cuda_2d_race.verdict, Verdict::Refuted);
    let race_f = cuda_2d_race
        .findings
        .iter()
        .find(|f| f.rule_id == "INTER_BLOCK_PHYSICAL_WRITE_RACE")
        .expect("expected INTER_BLOCK_PHYSICAL_WRITE_RACE on 2D grid");
    let cx1 = *race_f.witness.get("ctaid_x_1").expect("ctaid_x_1");
    let cx2 = *race_f.witness.get("ctaid_x_2").expect("ctaid_x_2");
    let cy1 = *race_f.witness.get("ctaid_y_1").expect("ctaid_y_1");
    let cy2 = *race_f.witness.get("ctaid_y_2").expect("ctaid_y_2");
    assert!(cx1 != cx2 || cy1 != cy2);

    let cuda_2d_safe = verify_ir_file(
        &cuda_dir.join("cuda_2d_grid_write_strided.ptx"),
        &cuda_dir.join("cuda_2d_grid_write.contract.json"),
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda 2d strided write safe check");
    assert_eq!(cuda_2d_safe.verdict, Verdict::Proved);
    assert!(cuda_2d_safe.findings.is_empty());

    let unbound_param = verify_ir_file(
        &cuda_dir.join("real_cuda_int64_safe.ptx"),
        &cuda_dir.join("cuda_unbound_live_scalar.contract.json"),
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("fail-closed unbound live scalar parameter check");
    assert_eq!(unbound_param.verdict, Verdict::Unknown);
    assert_eq!(unbound_param.exit_code, 2);
    assert!(unbound_param
        .findings
        .iter()
        .any(|f| f.rule_id == "UNSUPPORTED_IR_CONSTRUCT"));
}

#[test]
fn verify_ieee754_special_value_and_sign_domain_contracts() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let hivm_dir = root.join("corpus").join("cann91_bishengir");
    let cuda_dir = root.join("corpus").join("cuda13_nvcc");

    let unclamped_ln = verify_ir_file(
        &hivm_dir.join("hivm_layer_norm_unclamped_variance.mlir"),
        &hivm_dir.join("hivm_layer_norm_unclamped_variance.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("hivm one-pass unclamped variance check");
    assert_eq!(unclamped_ln.verdict, Verdict::Refuted);
    assert!(unclamped_ln
        .findings
        .iter()
        .any(|f| f.category == "numerical"
            && f.rule_id == "DOMAIN_VIOLATION_NAN"
            && !f.witness.is_empty()));

    let masked_sm = verify_ir_file(
        &hivm_dir.join("hivm_online_softmax_masked_logit.mlir"),
        &hivm_dir.join("hivm_online_softmax_masked_logit.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("hivm online softmax masked logit check");
    assert_eq!(masked_sm.verdict, Verdict::Refuted);
    assert!(masked_sm.findings.iter().any(|f| f.category == "numerical"
        && f.rule_id == "IEEE754_INDETERMINATE_NAN"
        && !f.witness.is_empty()));

    for rep in [&unclamped_ln, &masked_sm] {
        assert!(rep
            .findings
            .iter()
            .all(|f| !f.message.contains("floating inputs unconfirmed")));
        let f = rep
            .findings
            .iter()
            .find(|f| f.category == "numerical" && f.witness.contains_key("bits(__fp_in_0)"))
            .expect("floating inputs");
        let values: Vec<f32> = (0..256)
            .map(|i| {
                f32::from_bits(
                    u32::try_from(f.witness[&format!("bits(__fp_in_{i})")]).expect("binary32"),
                )
            })
            .collect();
        if f.rule_id == "DOMAIN_VIOLATION_NAN" {
            let mean = values.iter().sum::<f32>() / 256.0;
            let second = values.iter().map(|x| x * x).sum::<f32>() / 256.0;
            assert!(second - mean * mean < 0.0);
        } else {
            assert!(values.iter().all(|&x| x == f32::NEG_INFINITY));
        }
    }

    let two_pass_ln = verify_ir_file(
        &cuda_dir.join("ptx_two_pass_layer_norm_centered.ptx"),
        &cuda_dir.join("ptx_two_pass_layer_norm_centered.contract.json"),
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda two-pass centered layer_norm check");
    assert_eq!(two_pass_ln.verdict, Verdict::Refuted);
    assert!(two_pass_ln
        .findings
        .iter()
        .any(|f| f.rule_id == "INTRA_CTA_SHARED_RACE"));
    assert!(!two_pass_ln
        .findings
        .iter()
        .any(|f| f.category == "numerical"));

    let guarded_sink = verify_ir_file(
        &cuda_dir.join("ptx_guarded_lse_sink_reduce.ptx"),
        &cuda_dir.join("ptx_guarded_lse_sink_reduce.contract.json"),
        "cuda_sm100a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda blackwell guarded lse sink reduce check");
    assert_eq!(guarded_sink.verdict, Verdict::Proved);
    assert!(guarded_sink.findings.is_empty());
}

#[test]
fn verify_blackwell_lifecycle_fastdivmod_and_io_completeness_contracts() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let archs = root.join("archs");
    let cuda_dir = root.join("corpus").join("cuda13_nvcc");

    let rep_tmem = kverify_prover::engine::verify_ir_file(
        &cuda_dir.join("blackwell_tmem_lifecycle.ptx"),
        &cuda_dir.join("blackwell_tmem_lifecycle.contract.json"),
        "cuda_sm100a",
        Some(&archs),
        None,
    )
    .expect("blackwell lifecycle check");
    assert_eq!(rep_tmem.verdict, kverify_core::contract::Verdict::Refuted);
    let tmem_rules: std::collections::BTreeSet<&str> = rep_tmem
        .findings
        .iter()
        .map(|f| f.rule_id.as_str())
        .collect();
    assert!(tmem_rules.contains("LAUNCH_ABI_ZERO_DIMENSION"));
    assert!(tmem_rules.contains("POOL_LIFETIME_VIOLATION"));
    assert!(tmem_rules.contains("BARRIER_MULTI_LANE_INIT"));
    assert!(tmem_rules.contains("CLUSTER_BARRIER_MISNEST"));

    let cert = std::env::temp_dir().join(format!("kverify_lifecycle_{}.smt2", std::process::id()));
    let replay = verify_ir_file(
        &cuda_dir.join("blackwell_tmem_lifecycle.ptx"),
        &cuda_dir.join("blackwell_tmem_lifecycle.contract.json"),
        "cuda_sm100a",
        Some(&archs),
        Some(&cert),
    )
    .expect("lifecycle with certificate");
    assert_manifest(&fs::read_to_string(&cert).expect("certificate"));
    fs::remove_file(cert).expect("remove certificate");
    assert_eq!(rep_tmem.verdict, replay.verdict);
    assert_eq!(rep_tmem.exit_code, replay.exit_code);
    assert_eq!(rep_tmem.findings, replay.findings);
    assert_eq!(rep_tmem.abi_bindings, replay.abi_bindings);
    assert_eq!(rep_tmem.critical_shapes, replay.critical_shapes);
    for finding in replay.findings.iter().chain(&rep_tmem.findings) {
        if matches!(finding.category.as_str(), "memory" | "sync" | "numerical")
            && !finding.rule_id.starts_with("LAUNCH_")
        {
            let n = finding.witness["N"];
            assert!(n / 32 > 0 && n <= 1024 && n % 32 == 0, "{finding:?}");
        }
    }
    let shapes_tmem = kverify_prover::engine::synthesize_only_file(
        &cuda_dir.join("blackwell_tmem_lifecycle.ptx"),
        &cuda_dir.join("blackwell_tmem_lifecycle.contract.json"),
        "cuda_sm100a",
        Some(&archs),
    )
    .expect("blackwell shape synthesis");
    assert!(shapes_tmem
        .2
        .iter()
        .any(|s| s.bucket.starts_with("zero_extent_boundary_")));

    let rep_fdiv = kverify_prover::engine::verify_ir_file(
        &cuda_dir.join("fastdivmod_strided_gather.ptx"),
        &cuda_dir.join("fastdivmod_strided_gather.contract.json"),
        "cuda_sm90a",
        Some(&archs),
        None,
    )
    .expect("fastdivmod strided gather check");
    assert_eq!(
        rep_fdiv.verdict,
        kverify_core::contract::Verdict::Proved,
        "Unexpected findings on fastdivmod_strided_gather: {:?}",
        rep_fdiv.findings
    );
    assert!(rep_fdiv
        .critical_shapes
        .iter()
        .any(|s| s.bucket.starts_with("unit_boundary_")));

    let rep_iogap = kverify_prover::engine::verify_ir_file(
        &cuda_dir.join("unaligned_partial_epilogue.ptx"),
        &cuda_dir.join("unaligned_partial_epilogue.contract.json"),
        "cuda_sm90a",
        Some(&archs),
        None,
    )
    .expect("unaligned partial epilogue check");
    assert_eq!(rep_iogap.verdict, kverify_core::contract::Verdict::Refuted);
    let iogap_rules: std::collections::BTreeSet<&str> = rep_iogap
        .findings
        .iter()
        .map(|f| f.rule_id.as_str())
        .collect();
    assert!(iogap_rules.contains("GM_ALIGNMENT_VIOLATION"));
    assert!(iogap_rules.contains("DEAD_CONTRACT_INPUT"));
    assert!(iogap_rules.contains("OUTPUT_COVERAGE_GAP"));
}

#[test]
fn verify_bilateral_equivalence_separation_and_certificate_invariance() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cuda_dir = root.join("corpus").join("cuda13_nvcc");
    let hivm_dir = root.join("corpus").join("cann91_bishengir");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));

    let safe_ptx = cuda_dir.join("real_cuda_int64_safe.ptx");
    let ovf_ptx = cuda_dir.join("real_cuda_int32_overflow.ptx");
    let strided_contract = cuda_dir.join("real_cuda_strided.contract.json");

    let eq_ab = verify_equivalence_files(
        &ovf_ptx,
        &safe_ptx,
        &strided_contract,
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("equiv int32_overflow vs int64_safe");
    assert_eq!(eq_ab.verdict, Verdict::Refuted);
    assert!(eq_ab
        .findings
        .iter()
        .any(|f| f.rule_id == "WELL_DEFINEDNESS_SEPARATION"
            && f.witness.get("failing_side") == Some(&0)));

    let eq_ba = verify_equivalence_files(
        &safe_ptx,
        &ovf_ptx,
        &strided_contract,
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("equiv int64_safe vs int32_overflow");
    assert_eq!(eq_ba.verdict, Verdict::Refuted);
    assert!(eq_ba
        .findings
        .iter()
        .any(|f| f.rule_id == "WELL_DEFINEDNESS_SEPARATION"
            && f.witness.get("failing_side") == Some(&1)));

    let self_bad = verify_equivalence_files(
        &ovf_ptx,
        &ovf_ptx,
        &strided_contract,
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("self equiv on failing kernel must be Unknown");
    assert_eq!(self_bad.verdict, Verdict::Unknown);

    let eq_cert = std::env::temp_dir().join("kverify_e2e_int64_self_equiv.smt2");
    let _ = fs::remove_file(&eq_cert);
    let self_good = verify_equivalence_files(
        &safe_ptx,
        &safe_ptx,
        &strided_contract,
        "cuda_sm90a",
        Some(&archs_dir),
        Some(&eq_cert),
    )
    .expect("self equiv on safe kernel must be Proved");
    assert_eq!(self_good.verdict, Verdict::Proved);
    let encoded = fs::read_to_string(&eq_cert).expect("read equivalence certificate");
    assert_manifest(&encoded);
    assert!(encoded.contains("equivalence address output_"));
    assert!(encoded.contains("equivalence structural_eq output_"));
    let plain = verify_equivalence_files(
        &safe_ptx,
        &safe_ptx,
        &strided_contract,
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("plain equivalence");
    assert_eq!(plain.verdict, self_good.verdict);
    assert_eq!(plain.exit_code, self_good.exit_code);
    assert_eq!(plain.findings, self_good.findings);
    assert_eq!(plain.abi_bindings, self_good.abi_bindings);
    assert_eq!(plain.critical_shapes, self_good.critical_shapes);
    assert!(encoded.contains("fp.add") && encoded.contains("fp.isNaN"));
    assert!(encoded.contains("num expected unsat") && encoded.contains("mem expected unsat"));
    let z3_eq = Command::new("z3")
        .arg(&eq_cert)
        .output()
        .expect("z3 replay equiv cert");
    assert!(z3_eq.status.success());
    assert!(z3_eq.stderr.is_empty());
    let eq_lines: Vec<String> = String::from_utf8(z3_eq.stdout)
        .expect("utf8")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(!eq_lines.is_empty());
    assert!(eq_lines.iter().all(|l| l == "unsat"));
    assert_eq!(eq_lines.len(), encoded.matches("(check-sat)").count());
    let _ = fs::remove_file(&eq_cert);

    let mm_cert = std::env::temp_dir().join("kverify_e2e_matmul_refuted.smt2");
    let _ = fs::remove_file(&mm_cert);
    let mm_without_cert = verify_ir_file(
        &hivm_dir.join("matmul_hivm_sync_after.mlir"),
        &hivm_dir.join("matmul_hivm.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("mm without cert");
    let mm_with_cert = verify_ir_file(
        &hivm_dir.join("matmul_hivm_sync_after.mlir"),
        &hivm_dir.join("matmul_hivm.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        Some(&mm_cert),
    )
    .expect("mm with cert");
    assert_eq!(mm_without_cert.verdict, Verdict::Refuted);
    assert_eq!(mm_without_cert.verdict, mm_with_cert.verdict);
    assert_eq!(mm_without_cert.exit_code, mm_with_cert.exit_code);
    assert_eq!(mm_without_cert.findings, mm_with_cert.findings);
    assert_eq!(mm_without_cert.abi_bindings, mm_with_cert.abi_bindings);
    assert_eq!(
        mm_without_cert.critical_shapes,
        mm_with_cert.critical_shapes
    );
    let mm_smt_text = fs::read_to_string(&mm_cert).expect("read mm_cert");
    assert_manifest(&mm_smt_text);
    assert!(!mm_smt_text.contains("(model-add"));
    assert!(!mm_smt_text.contains("pb2bv-model-converter"));
    let z3_mm = Command::new("z3")
        .arg(&mm_cert)
        .output()
        .expect("z3 replay mm_cert");
    assert!(z3_mm.status.success());
    assert!(z3_mm.stderr.is_empty());
    let mm_lines: Vec<String> = String::from_utf8(z3_mm.stdout)
        .expect("utf8")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(mm_lines.iter().any(|l| l == "sat"));
    let _ = fs::remove_file(&mm_cert);

    let flash_fixed = cuda_dir.join("real_flashinfer_rmsnorm_fixed64.ptx");
    let flash_contract = cuda_dir.join("real_flashinfer_rmsnorm.contract.json");
    let flash_self_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&flash_fixed)
        .arg(&flash_fixed)
        .arg("--contract")
        .arg(&flash_contract)
        .arg("--arch")
        .arg("cuda_sm90a")
        .arg("--archs-dir")
        .arg(&archs_dir)
        .output()
        .expect("cli verify-equiv flash_fixed self");
    assert_eq!(flash_self_out.status.code(), Some(2));
}

#[test]
fn verify_unbound_external_pointer_on_authentic_llvm_corpus_fails_closed() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let llvm_dir = root.join("corpus").join("cann91_bisheng_llvm");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));

    let out = Command::new(&bin)
        .arg("check")
        .arg(llvm_dir.join("bisheng_cce_vadd_baseline.ll"))
        .arg("--contract")
        .arg(llvm_dir.join("bisheng_cce_2arg.contract.json"))
        .args(["--arch", "ascend_dav_c220", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run authentic llvm unbound pointer check");
    assert_eq!(out.status.code(), Some(2));
    let rep: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json report");
    assert_eq!(rep["verdict"], "UNKNOWN");
    assert_eq!(rep["exit_code"], 2);
    let findings = rep["findings"].as_array().expect("findings array");
    assert!(findings.iter().any(|f| f["message"]
        .as_str()
        .is_some_and(|m| m.contains("Unbound external global memory access"))));
}
