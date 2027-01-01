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

#[test]
fn verify_v013_diagnostics_locations_inline_stacks_and_bf16_storage_witness() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v013_diag_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let ptx_src = r#".version 8.5
.target sm_90a
.address_size 64
.file 1 "kernels/outer_entry.py"
.file 2 "kernels/inner_cast.py"
.visible .entry bf16_sink_k(
    .param .u64 p_acc,
    .param .u64 p_bf16,
    .param .u64 p_out
) {
    .reg .b16 %rs<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p_acc];
    ld.param.u64 %rd2, [p_bf16];
    ld.param.u64 %rd3, [p_out];
    cvta.to.global.u64 %rd4, %rd1;
    cvta.to.global.u64 %rd5, %rd2;
    cvta.to.global.u64 %rd6, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.b16 %rs1, [%rd5];
    cvt.f32.bf16 %f2, %rs1;
    add.rn.f32 %f3, %f1, %f2;
    .loc 2 90 16, inlined_at 1 142 9
    cvt.rn.bf16.f32 %rs2, %f3;
    st.global.b16 [%rd6], %rs2;
    ret;
}
"#;
    let ptx_contract = r#"{
  "kernel_name": "bf16_sink_k",
  "block_dim_expr": "1",
  "threads_per_block": 1,
  "dims": {},
  "scalar_bindings": {},
  "tensors": {
    "p_acc": {
      "access": "read_only",
      "elem_bytes": 4,
      "total_elements_expr": "1",
      "value_domain": "finite"
    },
    "p_bf16": {
      "access": "read_only",
      "elem_bytes": 2,
      "total_elements_expr": "1",
      "value_domain": "finite"
    },
    "p_out": {
      "access": "write_only",
      "elem_bytes": 2,
      "total_elements_expr": "1"
    }
  }
}"#;
    let ptx_path = tmp.join("bf16_sink.ptx");
    let ptx_cpath = tmp.join("bf16_sink.contract.json");
    let ptx_cert = tmp.join("bf16_sink.smt2");
    fs::write(&ptx_path, ptx_src).expect("write ptx");
    fs::write(&ptx_cpath, ptx_contract).expect("write ptx contract");

    let out = Command::new(&bin)
        .arg("check")
        .arg(&ptx_path)
        .arg("--contract")
        .arg(&ptx_cpath)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&ptx_cert)
        .output()
        .expect("run ptx bf16 check");
    assert_eq!(out.status.code(), Some(1));
    let rep: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse ptx report");
    assert_eq!(rep["verdict"], "REFUTED");
    assert_eq!(
        rep["artifacts"]["ir_sha256"].as_str().map(str::len),
        Some(64)
    );
    assert!(rep["artifacts"]["baseline_ir_sha256"].is_null());
    assert_eq!(
        rep["artifacts"]["contract_sha256"].as_str().map(str::len),
        Some(64)
    );
    assert_eq!(
        rep["artifacts"]["arch_sha256"].as_str().map(str::len),
        Some(64)
    );

    let findings = rep["findings"].as_array().expect("findings");
    let hit = findings
        .iter()
        .find(|f| f["status"] == "violated")
        .expect("violated finding");
    let locs = hit["locations"].as_array().expect("locations");
    assert!(!locs.is_empty());
    assert_eq!(locs[0]["opcode"], "cvt.rn.bf16.f32");
    assert_eq!(locs[0]["source"]["origin"], "ptx_loc");
    assert_eq!(locs[0]["source"]["file"], "kernels/inner_cast.py");
    assert_eq!(locs[0]["source"]["line"], 90);
    let inl = locs[0]["inlined_at"].as_array().expect("inlined_at");
    assert_eq!(inl.len(), 1);
    assert_eq!(inl[0]["file"], "kernels/outer_entry.py");
    assert_eq!(inl[0]["line"], 142);

    let cfields = hit["contract_fields"].as_array().expect("contract_fields");
    assert!(cfields.iter().any(|v| v == "tensors.p_acc.value_domain"));
    assert!(cfields.iter().any(|v| v == "tensors.p_bf16.value_domain"));

    let sinputs = hit["storage_inputs"].as_array().expect("storage_inputs");
    let bf16_in = sinputs
        .iter()
        .find(|s| s["storage_format"] == "bf16")
        .expect("bf16 storage input");
    assert_eq!(bf16_in["tensor"], "p_bf16");
    assert_eq!(bf16_in["storage_bit_width"], 16);
    assert_eq!(bf16_in["storage_bits_hex"].as_str().map(str::len), Some(6));
    assert_eq!(
        bf16_in["little_endian_bytes_hex"].as_str().map(str::len),
        Some(5)
    );
    assert_eq!(
        bf16_in["eval_f32_bits_hex"].as_str().map(str::len),
        Some(10)
    );
    let cert_txt = fs::read_to_string(&ptx_cert).expect("read ptx cert");
    assert_manifest(&cert_txt);

    let mlir_base = fs::read_to_string(
        root.join("corpus")
            .join("cann91_bishengir")
            .join("vadd_unaligned_hivm_after.mlir"),
    )
    .expect("read base mlir");
    let mlir_with_loc = format!(
        "{}\n#loc_inner = loc(\"ops/vadd_tile.py\":31:8)\n#loc_outer = loc(\"ops/vadd_dispatch.py\":88:4)\n#loc_cs = loc(callsite(#loc_inner at #loc_outer))\n",
        mlir_base.replace(
            "hivm.hir.store ins(",
            "hivm.hir.store ins("
        )
    )
    .lines()
    .map(|ln| {
        if ln.trim_start().starts_with("hivm.hir.store ") {
            format!("{ln} loc(#loc_cs)")
        } else {
            ln.to_string()
        }
    })
    .collect::<Vec<_>>()
    .join("\n");
    let mlir_loc_path = tmp.join("vadd_loc.mlir");
    fs::write(&mlir_loc_path, mlir_with_loc).expect("write mlir_loc");
    let mlir_rep = verify_ir_file(
        &mlir_loc_path,
        &root
            .join("corpus")
            .join("cann91_bishengir")
            .join("vadd_unaligned_hivm.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("verify mlir_loc");
    assert_eq!(mlir_rep.verdict, Verdict::Refuted);
    assert!(mlir_rep.findings.iter().any(|f| {
        f.locations.iter().any(|loc| {
            loc.source
                .as_ref()
                .is_some_and(|s| s.origin == "mlir_loc" && s.line == 31)
                && loc
                    .inlined_at
                    .first()
                    .is_some_and(|caller| caller.line == 88)
        })
    }));

    let llvm_base = fs::read_to_string(
        root.join("corpus")
            .join("cann91_bisheng_llvm")
            .join("bisheng_cce_dcci_missing.ll"),
    )
    .expect("read base ll");
    let llvm_with_dbg = llvm_base.replace(
        "store half 0xH0000, ptr addrspace(1) %11, align 2, !tbaa !11",
        "store half 0xH0000, ptr addrspace(1) %11, align 2, !dbg !91",
    ) + "\n!90 = !DIFile(filename: \"cce_dcci_helper.h\", directory: \"kernels\")\n!92 = !DIFile(filename: \"cce_dcci_entry.cpp\", directory: \"kernels\")\n!93 = distinct !DISubprogram(name: \"helper\", file: !90, line: 10)\n!94 = distinct !DISubprogram(name: \"entry\", file: !92, line: 20)\n!95 = !DILocation(line: 74, column: 5, scope: !94)\n!91 = !DILocation(line: 29, column: 11, scope: !93, inlinedAt: !95)\n";
    let llvm_dbg_path = tmp.join("dcci_dbg.ll");
    fs::write(&llvm_dbg_path, llvm_with_dbg).expect("write llvm_dbg");
    let llvm_rep = verify_ir_file(
        &llvm_dbg_path,
        &root
            .join("corpus")
            .join("cann91_bisheng_llvm")
            .join("bisheng_cce_dcci.contract.json"),
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("verify llvm_dbg");
    assert_eq!(llvm_rep.verdict, Verdict::Refuted);
    assert!(llvm_rep.findings.iter().any(|f| {
        f.locations.iter().any(|loc| {
            loc.source
                .as_ref()
                .is_some_and(|s| s.origin == "llvm_dbg" && s.line == 29)
                && loc
                    .inlined_at
                    .first()
                    .is_some_and(|caller| caller.line == 74)
        })
    }));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v013_large_event_dag_backward_bfs_semaphore_capacity_refutation() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v013_sync_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let mut body = String::from(
        r#"func.func @large_sync_dag_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>>, %arg4: memref<?xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>, mix_mode = "aiv"} {
  %c0_i64 = arith.constant 0 : i64
  %ub0 = hivm.hir.pointer_cast(%c0_i64) : memref<64xf32, #hivm.address_space<ub>>
  %gm_in = memref.reinterpret_cast %arg3 to offset: [0], sizes: [64], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: 0>, #hivm.address_space<gm>>
  %gm_out = memref.reinterpret_cast %arg4 to offset: [0], sizes: [64], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: 0>, #hivm.address_space<gm>>
  hivm.hir.load ins(%gm_in : memref<64xf32, strided<[1], offset: 0>, #hivm.address_space<gm>>) outs(%ub0 : memref<64xf32, #hivm.address_space<ub>>)
"#,
    );
    for _ in 0..270 {
        body.push_str("  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]\n");
        body.push_str("  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]\n");
    }
    for _ in 0..3 {
        body.push_str("  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID1>]\n");
    }
    for _ in 0..3 {
        body.push_str("  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID1>]\n");
    }
    body.push_str(
        r#"  hivm.hir.store ins(%ub0 : memref<64xf32, #hivm.address_space<ub>>) outs(%gm_out : memref<64xf32, strided<[1], offset: 0>, #hivm.address_space<gm>>)
  return
}
"#,
    );
    let contract_json = r#"{
  "kernel_name": "large_sync_dag_kernel",
  "block_dim_expr": "1",
  "threads_per_block": 1,
  "dims": {},
  "scalar_bindings": {},
  "tensors": {
    "X": { "access": "read_only", "elem_bytes": 4, "total_elements_expr": "64" },
    "Out": { "access": "write_only", "elem_bytes": 4, "total_elements_expr": "64" }
  }
}"#;
    let ir_p = tmp.join("large_sync.mlir");
    let c_p = tmp.join("large_sync.contract.json");
    let cert_p = tmp.join("large_sync.smt2");
    fs::write(&ir_p, body).expect("write large_sync.mlir");
    fs::write(&c_p, contract_json).expect("write contract");

    let plain = Command::new(&bin)
        .arg("check")
        .arg(&ir_p)
        .arg("--contract")
        .arg(&c_p)
        .args(["--arch", "ascend_dav_c220", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("plain run");
    let dump = Command::new(&bin)
        .arg("check")
        .arg(&ir_p)
        .arg("--contract")
        .arg(&c_p)
        .args(["--arch", "ascend_dav_c220", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&cert_p)
        .output()
        .expect("dump run");
    assert_eq!(plain.status.code(), Some(1));
    assert_eq!(dump.status.code(), Some(1));
    let p_rep: serde_json::Value = serde_json::from_slice(&plain.stdout).expect("plain json");
    let d_rep: serde_json::Value = serde_json::from_slice(&dump.stdout).expect("dump json");
    assert_eq!(p_rep["verdict"], "REFUTED");
    assert_eq!(p_rep["verdict"], d_rep["verdict"]);
    assert_eq!(p_rep["findings"], d_rep["findings"]);
    let f_arr = p_rep["findings"].as_array().expect("findings");
    assert!(f_arr
        .iter()
        .any(|f| f["rule_id"] == "SEMAPHORE_CAPACITY_OVERFLOW" && f["status"] == "violated"));
    let cert_txt = fs::read_to_string(&cert_p).expect("read cert");
    assert_manifest(&cert_txt);
    let z3_out = Command::new("z3").arg(&cert_p).output().expect("z3 replay");
    assert!(z3_out.status.success());
    assert!(z3_out.stderr.is_empty());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v013_fptosi_joint_preimage_refinement_and_lcssa_ub_vsel() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v013_f2i_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let f2i_mlir = r#"func.func @fptosi_index_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>>, %arg4: memref<?xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>, mix_mode = "aiv"} {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %v = memref.load %arg3[%c0] : memref<?xf32, #hivm.address_space<gm>>
  %idx64 = arith.fptosi %v : f32 to i64
  %idx = arith.index_cast %idx64 : i64 to index
  %ub0 = hivm.hir.pointer_cast(%c0_i64) : memref<16xf32, #hivm.address_space<ub>>
  %cst = arith.constant 0.000000e+00 : f32
  hivm.hir.vbrc ins(%cst : f32) outs(%ub0 : memref<16xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  %gm_dst = memref.reinterpret_cast %arg4 to offset: [%idx], sizes: [16], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%ub0 : memref<16xf32, #hivm.address_space<ub>>) outs(%gm_dst : memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  return
}
"#;
    let f2i_contract = r#"{
  "kernel_name": "fptosi_index_kernel",
  "block_dim_expr": "1",
  "threads_per_block": 1,
  "dims": {},
  "scalar_bindings": {},
  "tensors": {
    "IdxFloat": {
      "access": "read_only",
      "elem_bytes": 4,
      "total_elements_expr": "16",
      "value_domain": "finite"
    },
    "Out": {
      "access": "write_only",
      "elem_bytes": 4,
      "total_elements_expr": "64"
    }
  }
}"#;
    let f2i_ir_p = tmp.join("fptosi_idx.mlir");
    let f2i_c_p = tmp.join("fptosi_idx.contract.json");
    let f2i_cert_p = tmp.join("fptosi_idx.smt2");
    fs::write(&f2i_ir_p, f2i_mlir).expect("write f2i mlir");
    fs::write(&f2i_c_p, f2i_contract).expect("write f2i contract");

    let f2i_out = Command::new(&bin)
        .arg("check")
        .arg(&f2i_ir_p)
        .arg("--contract")
        .arg(&f2i_c_p)
        .args(["--arch", "ascend_dav_c220", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&f2i_cert_p)
        .output()
        .expect("run f2i check");
    assert_eq!(f2i_out.status.code(), Some(1));
    let f2i_rep: serde_json::Value = serde_json::from_slice(&f2i_out.stdout).expect("f2i json");
    assert_eq!(f2i_rep["verdict"], "REFUTED");
    let oob = f2i_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .find(|f| f["rule_id"] == "GM_OUT_OF_BOUNDS" && f["status"] == "violated")
        .expect("GM_OUT_OF_BOUNDS finding");
    let w_obj = oob["witness"].as_object().expect("witness map");
    assert!(!w_obj.keys().any(|k| k.starts_with("__f2i_")));
    let si = oob["storage_inputs"].as_array().expect("storage_inputs");
    assert_eq!(si.len(), 1);
    assert_eq!(si[0]["tensor"], "IdxFloat");
    assert_eq!(si[0]["storage_format"], "f32");
    assert_eq!(si[0]["storage_bit_width"], 32);
    let f2i_cert_txt = fs::read_to_string(&f2i_cert_p).expect("read f2i cert");
    assert_manifest(&f2i_cert_txt);
    let z3_f2i = Command::new("z3")
        .arg(&f2i_cert_p)
        .output()
        .expect("z3 f2i");
    assert!(z3_f2i.status.success());
    assert!(z3_f2i.stderr.is_empty());

    let lcssa_mlir = r#"func.func @lcssa_ub_vsel_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>>, %arg4: i32) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>, mix_mode = "aiv"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %c0_i64 = arith.constant 0 : i64
  %c256_i64 = arith.constant 256 : i64
  %c512_i64 = arith.constant 512 : i64
  %c768_i64 = arith.constant 768 : i64
  %c1024_i64 = arith.constant 1024 : i64
  %acc_end = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %c0_i32) -> (i32) {
    %next = arith.addi %acc, %c16_i32 : i32
    scf.yield %next : i32
  }
  %cond_b = arith.cmpi sgt, %arg4, %c0_i32 : i32
  %ub_cond = hivm.hir.pointer_cast(%c0_i64) : memref<1xi1, #hivm.address_space<ub>>
  %ub_t = hivm.hir.pointer_cast(%c256_i64) : memref<1xi32, #hivm.address_space<ub>>
  %ub_f = hivm.hir.pointer_cast(%c512_i64) : memref<1xi32, #hivm.address_space<ub>>
  %ub_sel = hivm.hir.pointer_cast(%c768_i64) : memref<1xi32, #hivm.address_space<ub>>
  memref.store %cond_b, %ub_cond[%c0] : memref<1xi1, #hivm.address_space<ub>>
  memref.store %acc_end, %ub_t[%c0] : memref<1xi32, #hivm.address_space<ub>>
  memref.store %c0_i32, %ub_f[%c0] : memref<1xi32, #hivm.address_space<ub>>
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  hivm.hir.vsel ins(%ub_cond, %ub_t, %ub_f : memref<1xi1, #hivm.address_space<ub>>, memref<1xi32, #hivm.address_space<ub>>, memref<1xi32, #hivm.address_space<ub>>) outs(%ub_sel : memref<1xi32, #hivm.address_space<ub>>)
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  %chosen = memref.load %ub_sel[%c0] : memref<1xi32, #hivm.address_space<ub>>
  %chosen_idx = arith.index_cast %chosen : i32 to index
  %ub_out = hivm.hir.pointer_cast(%c1024_i64) : memref<16xf32, #hivm.address_space<ub>>
  %cst = arith.constant 0.000000e+00 : f32
  hivm.hir.vbrc ins(%cst : f32) outs(%ub_out : memref<16xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  %gm_dst = memref.reinterpret_cast %arg3 to offset: [%chosen_idx], sizes: [16], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%ub_out : memref<16xf32, #hivm.address_space<ub>>) outs(%gm_dst : memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  return
}
"#;
    let lcssa_contract = r#"{
  "kernel_name": "lcssa_ub_vsel_kernel",
  "block_dim_expr": "1",
  "threads_per_block": 1,
  "dims": {
    "FLAG": { "min": 0, "max": 1, "divisible_by": 1 }
  },
  "scalar_bindings": {
    "arg4": "FLAG"
  },
  "tensors": {
    "Out": {
      "access": "read_write",
      "elem_bytes": 4,
      "total_elements_expr": "128"
    }
  }
}"#;
    let lcssa_ir_p = tmp.join("lcssa_vsel.mlir");
    let lcssa_c_p = tmp.join("lcssa_vsel.contract.json");
    let lcssa_cert_p = tmp.join("lcssa_vsel.smt2");
    fs::write(&lcssa_ir_p, lcssa_mlir).expect("write lcssa mlir");
    fs::write(&lcssa_c_p, lcssa_contract).expect("write lcssa contract");

    let lcssa_out = Command::new(&bin)
        .arg("check")
        .arg(&lcssa_ir_p)
        .arg("--contract")
        .arg(&lcssa_c_p)
        .args(["--arch", "ascend_dav_c220", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&lcssa_cert_p)
        .output()
        .expect("run lcssa check");
    assert_eq!(lcssa_out.status.code(), Some(0));
    let lcssa_rep: serde_json::Value =
        serde_json::from_slice(&lcssa_out.stdout).expect("lcssa json");
    assert_eq!(lcssa_rep["verdict"], "PROVED");
    let lcssa_cert_txt = fs::read_to_string(&lcssa_cert_p).expect("read lcssa cert");
    assert_manifest(&lcssa_cert_txt);
    let z3_lcssa = Command::new("z3")
        .arg(&lcssa_cert_p)
        .output()
        .expect("z3 lcssa");
    assert!(z3_lcssa.status.success());
    assert!(String::from_utf8(z3_lcssa.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v013_bind_launch_provenance_and_output_tolerances() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v013_launch_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let valid_trace = r#"{
  "kernel_name": "scale_k",
  "provenance": {
    "build_id": "build_v013_001",
    "source_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "ir_sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
    "compiler": "nvcc 13.0",
    "compile_options": ["-arch=sm_90a"],
    "signature": ["p_in", "p_out"],
    "specialization_constants": { "BLOCK_SIZE": 1 }
  },
  "observed_launches": [
    {
      "build_id": "build_v013_001",
      "grid": [1, 1, 1],
      "block": [1, 1, 1],
      "dynamic_shared_mem_bytes": 0,
      "tensors": {
        "p_in": {
          "dtype": "f32",
          "elem_bytes": 4,
          "shape": [1],
          "strides": [1],
          "storage_offset_elems": 0,
          "total_storage_elems": 1,
          "alias_group": "buf_in",
          "access": "read_only"
        },
        "p_out": {
          "dtype": "f32",
          "elem_bytes": 4,
          "shape": [1],
          "strides": [1],
          "storage_offset_elems": 0,
          "total_storage_elems": 1,
          "alias_group": "buf_out",
          "access": "write_only"
        }
      },
      "scalars": {},
      "tma_descriptors": null
    }
  ]
}"#;
    let trace_p = tmp.join("trace.json");
    let bound_p = tmp.join("bound.contract.json");
    fs::write(&trace_p, valid_trace).expect("write trace");

    let bind_ok = Command::new(&bin)
        .arg("bind-launch")
        .arg(&trace_p)
        .arg("--out-contract")
        .arg(&bound_p)
        .output()
        .expect("run bind-launch");
    assert!(bind_ok.status.success());
    let bound_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&bound_p).expect("read bound")).expect("json");
    assert_eq!(bound_val["dims"], serde_json::json!({}));
    assert_eq!(bound_val["provenance"]["build_id"], "build_v013_001");
    assert_eq!(
        bound_val["observed_launches"].as_array().map(Vec::len),
        Some(1)
    );

    let alias_trace = valid_trace.replace("\"buf_out\"", "\"buf_in\"");
    let alias_p = tmp.join("alias.json");
    fs::write(&alias_p, alias_trace).expect("write alias_p");
    let bind_alias = Command::new(&bin)
        .arg("bind-launch")
        .arg(&alias_p)
        .output()
        .expect("run bind-launch alias");
    assert!(!bind_alias.status.success());

    let mismatch_trace = valid_trace.replacen("\"build_v013_001\"", "\"build_v013_header\"", 1);
    let mismatch_p = tmp.join("mismatch.json");
    fs::write(&mismatch_p, mismatch_trace).expect("write mismatch_p");
    let bind_mismatch = Command::new(&bin)
        .arg("bind-launch")
        .arg(&mismatch_p)
        .output()
        .expect("run bind-launch mismatch");
    assert!(!bind_mismatch.status.success());

    let base_ptx = r#".version 8.5
.target sm_90a
.address_size 64
.visible .entry scale_k(.param .u64 p_in, .param .u64 p_out) {
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    ld.global.f32 %f1, [%rd3];
    add.rn.f32 %f2, %f1, 0f3F800000;
    st.global.f32 [%rd4], %f2;
    ret;
}
"#;
    let cand_ptx = base_ptx.replace("0f3F800000", "0f3F800001");
    let base_p = tmp.join("base.ptx");
    let cand_p = tmp.join("cand.ptx");
    fs::write(&base_p, base_ptx).expect("write base");
    fs::write(&cand_p, cand_ptx).expect("write cand");

    let mut eq_contract = bound_val;
    eq_contract["tensors"]["p_in"]["value_domain"] = serde_json::json!("finite");
    eq_contract["tensors"]["p_in"]["max_abs"] = serde_json::json!(10.0);

    let tight_p = tmp.join("tight.contract.json");
    let mut tight_c = eq_contract.clone();
    tight_c["output_tolerances"] = serde_json::json!({
        "p_out": { "atol": 1.0e-8, "rtol": 0.0, "symmetric": false }
    });
    fs::write(
        &tight_p,
        serde_json::to_string_pretty(&tight_c).expect("serialize tight"),
    )
    .expect("write tight");
    let tight_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_p)
        .arg(&cand_p)
        .arg("--contract")
        .arg(&tight_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run tight equiv");
    assert_eq!(tight_out.status.code(), Some(1));
    let tight_rep: serde_json::Value =
        serde_json::from_slice(&tight_out.stdout).expect("tight json");
    assert_eq!(tight_rep["verdict"], "REFUTED");
    assert_eq!(
        tight_rep["artifacts"]["baseline_ir_sha256"]
            .as_str()
            .map(str::len),
        Some(64)
    );
    assert!(tight_rep["findings"][0]["contract_fields"]
        .as_array()
        .expect("cfields")
        .iter()
        .any(|v| v == "output_tolerances.p_out"));

    let wide_p = tmp.join("wide.contract.json");
    let wide_cert = tmp.join("wide.smt2");
    let mut wide_c = eq_contract;
    wide_c["output_tolerances"] = serde_json::json!({
        "p_out": { "atol": 1.0e-5, "rtol": 1.0e-5, "symmetric": true }
    });
    fs::write(
        &wide_p,
        serde_json::to_string_pretty(&wide_c).expect("serialize wide"),
    )
    .expect("write wide");
    let wide_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_p)
        .arg(&cand_p)
        .arg("--contract")
        .arg(&wide_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&wide_cert)
        .output()
        .expect("run wide equiv");
    assert_eq!(wide_out.status.code(), Some(0));
    let wide_rep: serde_json::Value = serde_json::from_slice(&wide_out.stdout).expect("wide json");
    assert_eq!(wide_rep["verdict"], "PROVED");
    let wide_smt = fs::read_to_string(&wide_cert).expect("read wide cert");
    assert_manifest(&wide_smt);
    let z3_wide = Command::new("z3")
        .arg(&wide_cert)
        .output()
        .expect("z3 wide");
    assert!(z3_wide.status.success());
    assert!(String::from_utf8(z3_wide.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v014_coordinate_bounded_rmsnorm_same_tree_and_reordered() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cuda_dir = root.join("corpus/cuda13_nvcc");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v014_rmsnorm_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let base_same = cuda_dir.join("real_flashinfer_rmsnorm.ptx");
    let cand_same = cuda_dir.join("real_flashinfer_rmsnorm_fixed64.ptx");
    let same_base_contract = serde_json::json!({
        "kernel_name": "flashinfer_rmsnorm_f32x4",
        "block_dim_expr": "num_tokens",
        "threads_per_block": 128,
        "dims": {
            "num_tokens": { "min": 262144, "max": 262144, "divisible_by": 1 },
            "d": { "min": 8192, "max": 8192, "divisible_by": 128 }
        },
        "scalar_bindings": {
            "flashinfer_rmsnorm_f32x4_param_3": "d",
            "flashinfer_rmsnorm_f32x4_param_4": "d",
            "flashinfer_rmsnorm_f32x4_param_5": "d",
            "flashinfer_rmsnorm_f32x4_param_6": {
                "expr": "0",
                "value_domain": "finite",
                "max_abs": 65504.0
            },
            "flashinfer_rmsnorm_f32x4_param_7": {
                "expr": "1",
                "value_domain": "positive_finite",
                "max_abs": 1.0
            }
        },
        "tensors": {
            "Input": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "num_tokens * d",
                "max_abs": 65504.0
            },
            "Weight": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "d",
                "max_abs": 65504.0
            },
            "Output": {
                "access": "read_write",
                "elem_bytes": 4,
                "total_elements_expr": "num_tokens * d"
            }
        },
        "launch_grid": {
            "x": "num_tokens",
            "ntid_x": 32,
            "ntid_y": 4,
            "ntid_z": 1
        }
    });

    let same_default_p = tmp.join("same_default.contract.json");
    fs::write(
        &same_default_p,
        serde_json::to_string_pretty(&same_base_contract).expect("json"),
    )
    .expect("write same_default");
    let same_default_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_same)
        .arg(&cand_same)
        .arg("--contract")
        .arg(&same_default_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run same_default");
    assert_eq!(same_default_out.status.code(), Some(2));
    let same_default_rep: serde_json::Value =
        serde_json::from_slice(&same_default_out.stdout).expect("json");
    assert_eq!(same_default_rep["verdict"], "UNKNOWN");

    let mut same_ok_c = same_base_contract.clone();
    same_ok_c["output_tolerances"] = serde_json::json!({
        "Output": { "rtol": 5.0e-7, "atol": 1.0e-40 }
    });
    let same_ok_p = tmp.join("same_ok.contract.json");
    let same_ok_smt = tmp.join("same_ok.smt2");
    fs::write(
        &same_ok_p,
        serde_json::to_string_pretty(&same_ok_c).expect("json"),
    )
    .expect("write same_ok");
    let same_ok_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_same)
        .arg(&cand_same)
        .arg("--contract")
        .arg(&same_ok_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&same_ok_smt)
        .output()
        .expect("run same_ok");
    assert_eq!(same_ok_out.status.code(), Some(0));
    let same_ok_rep: serde_json::Value = serde_json::from_slice(&same_ok_out.stdout).expect("json");
    assert_eq!(same_ok_rep["verdict"], "PROVED");
    let same_smt_txt = fs::read_to_string(&same_ok_smt).expect("read same smt");
    assert_manifest(&same_smt_txt);
    let z3_same = Command::new("z3")
        .arg(&same_ok_smt)
        .output()
        .expect("z3 same");
    assert!(z3_same.status.success());
    assert!(String::from_utf8(z3_same.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let mut same_tight_c = same_base_contract;
    same_tight_c["output_tolerances"] = serde_json::json!({
        "Output": { "rtol": 4.0e-7, "atol": 1.0e-40 }
    });
    let same_tight_p = tmp.join("same_tight.contract.json");
    fs::write(
        &same_tight_p,
        serde_json::to_string_pretty(&same_tight_c).expect("json"),
    )
    .expect("write same_tight");
    let same_tight_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_same)
        .arg(&cand_same)
        .arg("--contract")
        .arg(&same_tight_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run same_tight");
    assert_eq!(same_tight_out.status.code(), Some(2));
    let same_tight_rep: serde_json::Value =
        serde_json::from_slice(&same_tight_out.stdout).expect("json");
    assert_eq!(same_tight_rep["verdict"], "UNKNOWN");

    let base_reord = cuda_dir.join("real_flashinfer_rmsnorm_width2.ptx");
    let cand_reord = cuda_dir.join("real_flashinfer_rmsnorm_width4.ptx");
    let reord_base_contract = serde_json::json!({
        "kernel_name": "RMSNormKernel",
        "block_dim_expr": "num_tokens",
        "threads_per_block": 128,
        "dynamic_shared_mem_bytes_expr": "16",
        "dims": {
            "num_tokens": { "min": 262144, "max": 262144, "divisible_by": 1 },
            "d": { "min": 8192, "max": 8192, "divisible_by": 128 }
        },
        "scalar_bindings": {
            "param_3": "d",
            "param_4": "d",
            "param_5": "d",
            "param_6": {
                "expr": "0",
                "value_domain": "finite",
                "max_abs": 65504.0
            },
            "param_7": {
                "expr": "1",
                "value_domain": "positive_finite",
                "max_abs": 1.0
            }
        },
        "tensors": {
            "Input": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "num_tokens * d",
                "max_abs": 65504.0
            },
            "Weight": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "d",
                "max_abs": 65504.0
            },
            "Output": {
                "access": "read_write",
                "elem_bytes": 4,
                "total_elements_expr": "num_tokens * d"
            }
        },
        "launch_grid": {
            "x": "num_tokens",
            "ntid_x": 32,
            "ntid_y": 4,
            "ntid_z": 1
        }
    });

    let mut reord_ok_c = reord_base_contract.clone();
    reord_ok_c["output_tolerances"] = serde_json::json!({
        "Output": { "rtol": 6.0e-6, "atol": 1.0e-40 }
    });
    let reord_ok_p = tmp.join("reord_ok.contract.json");
    let reord_ok_smt = tmp.join("reord_ok.smt2");
    fs::write(
        &reord_ok_p,
        serde_json::to_string_pretty(&reord_ok_c).expect("json"),
    )
    .expect("write reord_ok");
    let reord_ok_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_reord)
        .arg(&cand_reord)
        .arg("--contract")
        .arg(&reord_ok_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&reord_ok_smt)
        .output()
        .expect("run reord_ok");
    assert_eq!(reord_ok_out.status.code(), Some(0));
    let reord_ok_rep: serde_json::Value =
        serde_json::from_slice(&reord_ok_out.stdout).expect("json");
    assert_eq!(reord_ok_rep["verdict"], "PROVED");
    let reord_smt_txt = fs::read_to_string(&reord_ok_smt).expect("read reord smt");
    assert_manifest(&reord_smt_txt);
    let z3_reord = Command::new("z3")
        .arg(&reord_ok_smt)
        .output()
        .expect("z3 reord");
    assert!(z3_reord.status.success());
    assert!(String::from_utf8(z3_reord.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let mut reord_tight_c = reord_base_contract;
    reord_tight_c["output_tolerances"] = serde_json::json!({
        "Output": { "rtol": 5.0e-7, "atol": 1.0e-40 }
    });
    let reord_tight_p = tmp.join("reord_tight.contract.json");
    fs::write(
        &reord_tight_p,
        serde_json::to_string_pretty(&reord_tight_c).expect("json"),
    )
    .expect("write reord_tight");
    let reord_tight_out = Command::new(&bin)
        .arg("verify-equiv")
        .arg(&base_reord)
        .arg(&cand_reord)
        .arg("--contract")
        .arg(&reord_tight_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run reord_tight");
    assert_eq!(reord_tight_out.status.code(), Some(2));
    let reord_tight_rep: serde_json::Value =
        serde_json::from_slice(&reord_tight_out.stdout).expect("json");
    assert_eq!(reord_tight_rep["verdict"], "UNKNOWN");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v014_hopper_tma_descriptor_phases_and_proxy_visibility() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let cuda_dir = root.join("corpus/cuda13_nvcc");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v014_tma_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let tma_clean = cuda_dir.join("real_hopper_tma_clean.ptx");
    let tma_nofence = cuda_dir.join("real_hopper_tma.ptx");
    let valid_contract = serde_json::json!({
        "kernel_name": "nvcc13_hopper_tma_2stage_clean",
        "block_dim_expr": "grid_x",
        "threads_per_block": 256,
        "dims": {
            "grid_x": { "min": 1, "max": 2048, "divisible_by": 1 },
            "num_steps": { "min": 1, "max": 64, "divisible_by": 1 }
        },
        "scalar_bindings": {
            "nvcc13_hopper_tma_2stage_clean_param_2": "num_steps"
        },
        "tensors": {
            "TmaDesc": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "grid_x * num_steps * 256",
                "tma_descriptor": {
                    "elem_bytes": 4,
                    "global_dims": ["grid_x * num_steps * 256"],
                    "global_strides_bytes": [],
                    "box_dims": [256],
                    "elem_strides": [1],
                    "oob_fill": "zero"
                }
            },
            "Out": {
                "access": "read_write",
                "elem_bytes": 4,
                "total_elements_expr": "grid_x * num_steps * 256"
            }
        }
    });
    let valid_p = tmp.join("tma_valid.contract.json");
    let valid_smt = tmp.join("tma_valid.smt2");
    fs::write(
        &valid_p,
        serde_json::to_string_pretty(&valid_contract).expect("json"),
    )
    .expect("write valid_p");
    let valid_out = Command::new(&bin)
        .arg("check")
        .arg(&tma_clean)
        .arg("--contract")
        .arg(&valid_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&valid_smt)
        .output()
        .expect("run tma_clean");
    assert_eq!(valid_out.status.code(), Some(0));
    let valid_rep: serde_json::Value = serde_json::from_slice(&valid_out.stdout).expect("json");
    assert_eq!(valid_rep["verdict"], "PROVED");
    let valid_smt_txt = fs::read_to_string(&valid_smt).expect("read tma smt");
    assert_manifest(&valid_smt_txt);
    let z3_tma = Command::new("z3").arg(&valid_smt).output().expect("z3 tma");
    assert!(z3_tma.status.success());
    assert!(String::from_utf8(z3_tma.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let mut nofence_c = valid_contract.clone();
    nofence_c["kernel_name"] = serde_json::json!("nvcc13_hopper_tma_2stage");
    nofence_c["scalar_bindings"] = serde_json::json!({
        "nvcc13_hopper_tma_2stage_param_2": "num_steps"
    });
    let nofence_p = tmp.join("tma_nofence.contract.json");
    fs::write(
        &nofence_p,
        serde_json::to_string_pretty(&nofence_c).expect("json"),
    )
    .expect("write nofence_p");
    let nofence_out = Command::new(&bin)
        .arg("check")
        .arg(&tma_nofence)
        .arg("--contract")
        .arg(&nofence_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run tma_nofence");
    assert_eq!(nofence_out.status.code(), Some(1));
    let nofence_rep: serde_json::Value = serde_json::from_slice(&nofence_out.stdout).expect("json");
    assert_eq!(nofence_rep["verdict"], "REFUTED");
    assert!(nofence_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "MISSING_DATAPATH_COHERENCE"));

    let mut stride_c = valid_contract.clone();
    stride_c["tensors"]["TmaDesc"]["tma_descriptor"]["elem_strides"] = serde_json::json!([2]);
    let stride_p = tmp.join("tma_stride.contract.json");
    fs::write(
        &stride_p,
        serde_json::to_string_pretty(&stride_c).expect("json"),
    )
    .expect("write stride_p");
    let stride_out = Command::new(&bin)
        .arg("check")
        .arg(&tma_clean)
        .arg("--contract")
        .arg(&stride_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run tma_stride");
    assert_eq!(stride_out.status.code(), Some(1));
    let stride_rep: serde_json::Value = serde_json::from_slice(&stride_out.stdout).expect("json");
    assert_eq!(stride_rep["verdict"], "REFUTED");
    assert!(stride_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "BARRIER_PHASE_IMBALANCE"));

    let mut bad_desc_c = valid_contract;
    bad_desc_c["tensors"]["TmaDesc"]["tma_descriptor"]["box_dims"] = serde_json::json!([512]);
    let bad_desc_p = tmp.join("tma_bad_desc.contract.json");
    fs::write(
        &bad_desc_p,
        serde_json::to_string_pretty(&bad_desc_c).expect("json"),
    )
    .expect("write bad_desc_p");
    let bad_desc_out = Command::new(&bin)
        .arg("check")
        .arg(&tma_clean)
        .arg("--contract")
        .arg(&bad_desc_p)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run tma_bad_desc");
    assert_eq!(bad_desc_out.status.code(), Some(1));
    let bad_desc_rep: serde_json::Value =
        serde_json::from_slice(&bad_desc_out.stdout).expect("json");
    assert_eq!(bad_desc_rep["verdict"], "REFUTED");
    assert!(bad_desc_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "TMA_DESCRIPTOR_VIOLATION"));

    let tmap_mod_ptx = r#".version 9.0
.target sm_90a
.address_size 64
.visible .entry tmap_mod_k(.param .u64 p_desc, .param .u64 p_out) {
    .reg .b64 %rd<5>;
    .reg .b32 %r<4>;
    .reg .pred %p<2>;
    .shared .align 128 .b8 s_buf[128];
    .shared .align 8 .b8 s_bar[8];
    ld.param.u64 %rd1, [p_desc];
    ld.param.u64 %rd2, [p_out];
    cvta.to.global.u64 %rd3, %rd2;
    mov.u32 %r1, %tid.x;
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra L_WAIT;
    mov.u32 %r2, s_bar;
    mov.u32 %r3, s_buf;
    mbarrier.init.shared::cta.b64 [%r2], 1;
    tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd3;
    fence.proxy.async.shared::cta;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r2], 128;
    cp.async.bulk.tensor.1d.shared::cta.global.mbarrier::complete_tx::bytes [%r3], [%rd1, {0}], [%r2];
L_WAIT:
    bar.sync 0;
    ret;
}
"#;
    let tmap_mod_p = tmp.join("tmap_mod.ptx");
    fs::write(&tmap_mod_p, tmap_mod_ptx).expect("write tmap_mod");
    let tmap_mod_c = serde_json::json!({
        "kernel_name": "tmap_mod_k",
        "block_dim_expr": "1",
        "threads_per_block": 32,
        "dims": {},
        "scalar_bindings": {},
        "tensors": {
            "p_desc": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "32",
                "tma_descriptor": {
                    "elem_bytes": 4,
                    "global_dims": ["32"],
                    "global_strides_bytes": [],
                    "box_dims": [32],
                    "elem_strides": [1]
                }
            },
            "p_out": {
                "access": "read_write",
                "elem_bytes": 4,
                "total_elements_expr": "32"
            }
        }
    });
    let tmap_mod_cp = tmp.join("tmap_mod.contract.json");
    fs::write(
        &tmap_mod_cp,
        serde_json::to_string_pretty(&tmap_mod_c).expect("json"),
    )
    .expect("write tmap_mod_cp");
    let tmap_mod_out = Command::new(&bin)
        .arg("check")
        .arg(&tmap_mod_p)
        .arg("--contract")
        .arg(&tmap_mod_cp)
        .args(["--arch", "cuda_sm90a", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run tmap_mod");
    assert_eq!(tmap_mod_out.status.code(), Some(1));
    let tmap_mod_rep: serde_json::Value =
        serde_json::from_slice(&tmap_mod_out.stdout).expect("json");
    assert_eq!(tmap_mod_rep["verdict"], "REFUTED");
    assert!(tmap_mod_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "MISSING_DATAPATH_COHERENCE"
            && f["message"]
                .as_str()
                .map_or(false, |m| m.contains("tensormap"))));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v014_paired_ascend_mix_aic_aiv_verification() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v014_mix_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let aic_ok = r#"func.func @paired_gemm_scale_mix_aic(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 1 : i32}) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = hivm.hir.get_block_idx -> i64
  %1 = arith.index_cast %0 : i64 to index
  %off = affine.apply affine_map<()[s0] -> (s0 * 256)>()[%1]
  %in_gm = memref.reinterpret_cast %arg3 to offset: [%off], sizes: [256], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %cb = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<cbuf>>
  hivm.hir.load ins(%in_gm : memref<256xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%cb : memref<256xf32, #hivm.address_space<cbuf>>)
  %ws = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<256xf32, #hivm.address_space<gm>>
  %cc = hivm.hir.pointer_cast(%c0_i64) : memref<256xf32, #hivm.address_space<cc>>
  hivm.hir.fixpipe ins(%cc : memref<256xf32, #hivm.address_space<cc>>) outs(%ws : memref<256xf32, #hivm.address_space<gm>>)
  hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
"#;
    let aiv_ok = r#"func.func @paired_gemm_scale_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32, #hivm.address_space<gm>> {tt.tensor_kind = 1 : i32}) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c0_i64 = arith.constant 0 : i64
  %0 = hivm.hir.get_block_idx -> i64
  %1 = arith.index_cast %0 : i64 to index
  %2 = hivm.hir.get_sub_block_idx -> i64
  %3 = arith.index_cast %2 : i64 to index
  %sub_off = affine.apply affine_map<()[s0] -> (s0 * 128)>()[%3]
  %out_off = affine.apply affine_map<()[s0, s1] -> (s0 * 256 + s1 * 128)>()[%1, %3]
  %ws = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<256xf32, #hivm.address_space<gm>>
  %ws_sub = memref.subview %ws[%sub_off] [128] [1] : memref<256xf32, #hivm.address_space<gm>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
  %ub = hivm.hir.pointer_cast(%c0_i64) : memref<128xf32, #hivm.address_space<ub>>
  hivm.hir.load ins(%ws_sub : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%ub : memref<128xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
  %out_gm = memref.reinterpret_cast %arg4 to offset: [%out_off], sizes: [128], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%ub : memref<128xf32, #hivm.address_space<ub>>) outs(%out_gm : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  hivm.hir.pipe_barrier[<PIPE_ALL>]
  return
}
"#;
    let aic_p = tmp.join("paired_aic.mlir");
    let aiv_p = tmp.join("paired_aiv.mlir");
    fs::write(&aic_p, aic_ok).expect("write aic");
    fs::write(&aiv_p, aiv_ok).expect("write aiv");

    let mix_contract = serde_json::json!({
        "kernel_name": "paired_gemm_scale_mix_aic",
        "block_dim_expr": "M",
        "threads_per_block": 1,
        "workspace_bytes_per_block_expr": "1024",
        "launch_grid": {
            "x": { "expr": "M", "abi_type": "u16" }
        },
        "dims": {
            "M": { "min": 1, "max": 64, "divisible_by": 1 }
        },
        "scalar_bindings": {},
        "tensors": {
            "In": {
                "access": "read_only",
                "elem_bytes": 4,
                "total_elements_expr": "M * 256"
            },
            "Out": {
                "access": "write_only",
                "elem_bytes": 4,
                "total_elements_expr": "M * 256"
            }
        }
    });
    let mix_cp = tmp.join("mix.contract.json");
    let mix_smt = tmp.join("mix.smt2");
    fs::write(
        &mix_cp,
        serde_json::to_string_pretty(&mix_contract).expect("json"),
    )
    .expect("write mix_cp");

    let single_out = Command::new(&bin)
        .arg("check")
        .arg(&aic_p)
        .arg("--contract")
        .arg(&mix_cp)
        .args(["--arch", "ascend_dav_c220_hivm", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run single aic");
    assert_eq!(single_out.status.code(), Some(2));

    let paired_out = Command::new(&bin)
        .arg("check")
        .arg(&aic_p)
        .arg("--peer-ir")
        .arg(&aiv_p)
        .arg("--contract")
        .arg(&mix_cp)
        .args(["--arch", "ascend_dav_c220_hivm", "--archs-dir"])
        .arg(&archs_dir)
        .arg("--dump-smt2")
        .arg(&mix_smt)
        .output()
        .expect("run paired mix");
    assert_eq!(paired_out.status.code(), Some(0));
    let paired_rep: serde_json::Value = serde_json::from_slice(&paired_out.stdout).expect("json");
    assert_eq!(paired_rep["verdict"], "PROVED");
    assert_eq!(
        paired_rep["artifacts"]["peer_ir_sha256"]
            .as_str()
            .map(str::len),
        Some(64)
    );
    let mix_smt_txt = fs::read_to_string(&mix_smt).expect("read mix smt");
    assert_manifest(&mix_smt_txt);
    let z3_mix = Command::new("z3").arg(&mix_smt).output().expect("z3 mix");
    assert!(z3_mix.status.success());
    assert!(String::from_utf8(z3_mix.stdout)
        .expect("utf8")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .all(|l| l.trim() == "unsat"));

    let aiv_bad_flag = aiv_ok.replace("flag = 0", "flag = 1");
    let aiv_bad_p = tmp.join("paired_aiv_bad_flag.mlir");
    fs::write(&aiv_bad_p, aiv_bad_flag).expect("write aiv_bad_p");
    let bad_flag_out = Command::new(&bin)
        .arg("check")
        .arg(&aic_p)
        .arg("--peer-ir")
        .arg(&aiv_bad_p)
        .arg("--contract")
        .arg(&mix_cp)
        .args(["--arch", "ascend_dav_c220_hivm", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run bad flag mix");
    assert_eq!(bad_flag_out.status.code(), Some(1));
    let bad_flag_rep: serde_json::Value =
        serde_json::from_slice(&bad_flag_out.stdout).expect("json");
    assert_eq!(bad_flag_rep["verdict"], "REFUTED");

    let same_role_out = Command::new(&bin)
        .arg("check")
        .arg(&aic_p)
        .arg("--peer-ir")
        .arg(&aic_p)
        .arg("--contract")
        .arg(&mix_cp)
        .args(["--arch", "ascend_dav_c220_hivm", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run same role");
    assert_eq!(same_role_out.status.code(), Some(1));
    let same_role_rep: serde_json::Value =
        serde_json::from_slice(&same_role_out.stdout).expect("json");
    assert!(same_role_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "MIX_CORE_ROLE_MISMATCH"));

    let mut small_ws_c = mix_contract;
    small_ws_c["workspace_bytes_per_block_expr"] = serde_json::json!("512");
    let small_ws_cp = tmp.join("small_ws.contract.json");
    fs::write(
        &small_ws_cp,
        serde_json::to_string_pretty(&small_ws_c).expect("json"),
    )
    .expect("write small_ws");
    let small_ws_out = Command::new(&bin)
        .arg("check")
        .arg(&aic_p)
        .arg("--peer-ir")
        .arg(&aiv_p)
        .arg("--contract")
        .arg(&small_ws_cp)
        .args(["--arch", "ascend_dav_c220_hivm", "--archs-dir"])
        .arg(&archs_dir)
        .output()
        .expect("run small_ws");
    assert_eq!(small_ws_out.status.code(), Some(1));
    let small_ws_rep: serde_json::Value =
        serde_json::from_slice(&small_ws_out.stdout).expect("json");
    assert!(small_ws_rep["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .any(|f| f["rule_id"] == "GM_OUT_OF_BOUNDS"));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn verify_v014_synthesize_candidate_contract_evidence_gates() {
    let root = workspace_root();
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_kverify"));
    let tmp = std::env::temp_dir().join(format!("kverify_v014_synth_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp");

    let multi_trace = serde_json::json!({
        "kernel_name": "vec_scale_k",
        "provenance": {
            "build_id": "build_v014_synth_01",
            "compiler": "triton-3.2.0",
            "compile_options": [],
            "signature": ["x_ptr", "y_ptr", "n_elems"],
            "specialization_constants": { "BLOCK_SIZE": 128 }
        },
        "observed_launches": [
            {
                "build_id": "build_v014_synth_01",
                "grid": [4, 1, 1],
                "block": [128, 1, 1],
                "dynamic_shared_mem_bytes": 0,
                "scalars": {
                    "n_elems": { "dtype": "i32", "int_value": 512 }
                },
                "tensors": {
                    "x_ptr": {
                        "dtype": "f32",
                        "elem_bytes": 4,
                        "shape": [512],
                        "strides": [1],
                        "storage_offset_elems": 0,
                        "total_storage_elems": 512,
                        "alias_group": "g_x",
                        "access": "read_only"
                    },
                    "y_ptr": {
                        "dtype": "f32",
                        "elem_bytes": 4,
                        "shape": [512],
                        "strides": [1],
                        "storage_offset_elems": 0,
                        "total_storage_elems": 512,
                        "alias_group": "g_y",
                        "access": "write_only"
                    }
                }
            },
            {
                "build_id": "build_v014_synth_01",
                "grid": [8, 1, 1],
                "block": [128, 1, 1],
                "dynamic_shared_mem_bytes": 0,
                "scalars": {
                    "n_elems": { "dtype": "i32", "int_value": 1024 }
                },
                "tensors": {
                    "x_ptr": {
                        "dtype": "f32",
                        "elem_bytes": 4,
                        "shape": [1024],
                        "strides": [1],
                        "storage_offset_elems": 0,
                        "total_storage_elems": 1024,
                        "alias_group": "g_x",
                        "access": "read_only"
                    },
                    "y_ptr": {
                        "dtype": "f32",
                        "elem_bytes": 4,
                        "shape": [1024],
                        "strides": [1],
                        "storage_offset_elems": 0,
                        "total_storage_elems": 1024,
                        "alias_group": "g_y",
                        "access": "write_only"
                    }
                }
            }
        ]
    });
    let trace_p = tmp.join("multi.trace.json");
    let synth_p = tmp.join("synth.contract.json");
    fs::write(
        &trace_p,
        serde_json::to_string_pretty(&multi_trace).expect("json"),
    )
    .expect("write trace");

    let synth_out = Command::new(&bin)
        .arg("synthesize-contract")
        .arg(&trace_p)
        .arg("--out-contract")
        .arg(&synth_p)
        .output()
        .expect("run synthesize-contract");
    assert!(synth_out.status.success());
    let synth_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&synth_p).expect("read synth")).expect("json");
    assert_eq!(synth_val["dims"]["dim_n_elems"]["min"], 512);
    assert_eq!(synth_val["dims"]["dim_n_elems"]["max"], 1024);
    assert_eq!(synth_val["dims"]["dim_n_elems"]["divisible_by"], 512);
    assert_eq!(synth_val["block_dim_expr"], "cdiv(dim_n_elems, 128)");
    assert!(
        synth_val["generalization_evidence"]
            .as_array()
            .expect("generalization_evidence array")
            .len()
            >= 3
    );
    let parsed_c = kverify_core::contract::parse_contract_str(
        &fs::read_to_string(&synth_p).expect("s"),
        "synth",
    )
    .expect("valid KernelContract");
    assert_eq!(parsed_c.observed_launches.len(), 2);

    let mut tampered = synth_val;
    tampered["generalization_evidence"] = serde_json::json!([]);
    let tampered_str = serde_json::to_string_pretty(&tampered).expect("json");
    assert!(kverify_core::contract::parse_contract_str(&tampered_str, "tampered").is_err());

    let py_check = Command::new("python3")
        .arg("-c")
        .arg(format!(
            "import sys, json; sys.path.insert(0, {:?}); from kverify import synthesize_candidate_contract; c = synthesize_candidate_contract(open({:?}).read(), kverify_bin={:?}); assert c['dims']['dim_n_elems']['max'] == 1024",
            root.join("python"),
            trace_p,
            bin
        ))
        .output()
        .expect("run python synthesize_candidate_contract");
    assert!(
        py_check.status.success(),
        "python stderr: {}",
        String::from_utf8_lossy(&py_check.stderr)
    );

    let _ = fs::remove_dir_all(&tmp);
}
