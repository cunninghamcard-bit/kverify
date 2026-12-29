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
            Verdict::Proved,
            None,
        ),
        (
            "real_hopper_tma_clean.ptx",
            "real_hopper_tma.contract.json",
            "cuda_sm90a",
            Verdict::Proved,
            None,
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
                assert!(rep.findings.iter().any(|f| !f.witness.is_empty()));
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
            Verdict::Proved,
            None,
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
            Verdict::Proved,
            None,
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
        .arg(hivm_dir.join("matmul_masked_hivm_sync_after.mlir"))
        .arg("--contract")
        .arg(hivm_dir.join("matmul_hivm.contract.json"))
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
            Verdict::Proved,
            None,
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
            Verdict::Proved,
            None,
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
    assert_eq!(cert_out.status.code(), Some(0));
    let z3_out = Command::new("z3")
        .arg(&tmp_cert)
        .output()
        .expect("z3 replay hivm group_norm certificate");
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

    let two_pass_ln = verify_ir_file(
        &cuda_dir.join("ptx_two_pass_layer_norm_centered.ptx"),
        &cuda_dir.join("ptx_two_pass_layer_norm_centered.contract.json"),
        "cuda_sm90a",
        Some(&archs_dir),
        None,
    )
    .expect("cuda two-pass centered layer_norm check");
    assert_eq!(two_pass_ln.verdict, Verdict::Proved);
    assert!(two_pass_ln.findings.is_empty());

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
fn verify_hivm_strided_workspace_while_and_split_mix_contracts() {
    let root = workspace_root();
    let archs_dir = root.join("archs");
    let tmp_dir = std::env::temp_dir().join("kverify_hivm_frontend_suite");
    let _ = fs::create_dir_all(&tmp_dir);

    let mlir_src = r#"func.func @_strided_mix_while_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32, #hivm.address_space<gm>>, %arg4: memref<?xf32, #hivm.address_space<gm>>, %arg5: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.storage_aligned, mix_mode = "mix", parallel_mode = "simd"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c0_i64 = arith.constant 0 : i64
  %c64_i64 = arith.constant 64 : i64
  %c256_i64 = arith.constant 256 : i64
  %c512_i64 = arith.constant 512 : i64
  %c768_i64 = arith.constant 768 : i64
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %c127_i32 = arith.constant 127 : i32
  %c23_i32 = arith.constant 23 : i32
  %cst_zero = arith.constant 0.000000e+00 : f32
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  hivm.hir.set_ctrl true at ctrl[6]
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 0
  %bid = hivm.hir.get_block_idx -> i64
  %bid32 = arith.trunci %bid : i64 to i32
  %flag_lt = arith.cmpi slt, %bid32, %arg5 : i32
  %flag_idx = arith.index_castui %flag_lt : i1 to index
  %off_base = arith.muli %bid, %c64_i64 : i64
  %off_idx = arith.index_cast %off_base : i64 to index
  %in_sub = memref.reinterpret_cast %arg3 to offset: [%off_idx], sizes: [64], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %base_buf, %meta_off, %meta_sz, %meta_st = memref.extract_strided_metadata %in_sub : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>> -> memref<f32, #hivm.address_space<gm>>, index, index, index
  %rebuilt_in = memref.reinterpret_cast %base_buf to offset: [%meta_off], sizes: [64], strides: [1] : memref<f32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  %ws_buf = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<256xi8, #hivm.address_space<gm>>
  %ws_f32 = hivm.hir.bitcast %ws_buf : memref<256xi8, #hivm.address_space<gm>> -> memref<64xf32, #hivm.address_space<gm>>
  %ub_a = hivm.hir.pointer_cast(%c0_i64) : memref<64xf32, #hivm.address_space<ub>>
  %ub_b = hivm.hir.pointer_cast(%c256_i64) : memref<64xf32, #hivm.address_space<ub>>
  %ub_sel = scf.if %flag_lt -> (memref<64xf32, #hivm.address_space<ub>>) {
    scf.yield %ub_a : memref<64xf32, #hivm.address_space<ub>>
  } else {
    scf.yield %ub_b : memref<64xf32, #hivm.address_space<ub>>
  }
  hivm.hir.load ins(%rebuilt_in : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%ub_sel : memref<64xf32, #hivm.address_space<ub>>)
  hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
  %ub_max = hivm.hir.pointer_cast(%c512_i64) : memref<1xf32, #hivm.address_space<ub>>
  %ub_idx = hivm.hir.pointer_cast(%c768_i64) : memref<1xi32, #hivm.address_space<ub>>
  hivm.hir.vreduce <max_with_index_left> ins(%ub_sel : memref<64xf32, #hivm.address_space<ub>>) outs(%ub_max, %ub_idx : memref<1xf32, #hivm.address_space<ub>>, memref<1xi32, #hivm.address_space<ub>>) reduce_dims = [0]
  hivm.hir.set_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_S>, <EVENT_ID0>]
  %vmax = memref.load %ub_max[%c0] : memref<1xf32, #hivm.address_space<ub>>
  %is_pos = arith.cmpf ogt, %vmax, %cst_zero : f32
  %exp_bits = arith.shli %c127_i32, %c23_i32 : i32
  %scale_one = arith.bitcast %exp_bits : i32 to f32
  %w_res = scf.while (%it = %c0_i32) : (i32) -> i32 {
    %lt4 = arith.cmpi slt, %it, %c4_i32 : i32
    %go = arith.andi %lt4, %is_pos : i1
    scf.condition(%go) %it : i32
  } do {
  ^bb0(%body_it: i32):
    %nxt = arith.addi %body_it, %c1_i32 : i32
    scf.yield %nxt : i32
  }
  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
  %out_sub = memref.reinterpret_cast %arg4 to offset: [%off_idx], sizes: [64], strides: [1] : memref<?xf32, #hivm.address_space<gm>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%ub_sel : memref<64xf32, #hivm.address_space<ub>>) outs(%out_sub : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  hivm.hir.sync_block_set[<CUBE>, <PIPE_MTE3>, <PIPE_S>] flag = 1
  return
}
"#;

    let contract_src = r#"{
  "kernel_name": "_strided_mix_while_kernel",
  "block_dim_expr": "M",
  "threads_per_block": 1,
  "dims": {
    "M": {
      "min": 1,
      "max": 1024,
      "divisible_by": 1
    }
  },
  "scalar_bindings": {
    "arg5": "M"
  },
  "tensors": {
    "X": {
      "access": "read_only",
      "elem_bytes": 4,
      "total_elements_expr": "M * 64",
      "logical_slice_bytes_per_block_expr": null,
      "index_domain": null
    },
    "Y": {
      "access": "read_write",
      "elem_bytes": 4,
      "total_elements_expr": "M * 64",
      "logical_slice_bytes_per_block_expr": null,
      "index_domain": null
    }
  },
  "launch_grid": {
    "x": {
      "expr": "M",
      "abi_type": "u16"
    }
  }
}"#;

    let mlir_path = tmp_dir.join("strided_mix_while.mlir");
    let contract_path = tmp_dir.join("strided_mix_while.contract.json");
    fs::write(&mlir_path, mlir_src).expect("write mlir");
    fs::write(&contract_path, contract_src).expect("write contract");

    let rep = verify_ir_file(
        &mlir_path,
        &contract_path,
        "ascend_dav_c220",
        Some(&archs_dir),
        None,
    )
    .expect("verify strided mix while hivm mlir");
    assert_eq!(
        rep.verdict,
        Verdict::Proved,
        "Expected Proved on strided mix while HIVM MLIR, got {:?}",
        rep
    );
    assert!(rep.findings.is_empty());
}
