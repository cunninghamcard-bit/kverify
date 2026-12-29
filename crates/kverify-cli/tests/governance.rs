#![deny(warnings)]

use std::fs;
use std::path::{Path, PathBuf};

use kverify_core::arch::{load_hardware_spec, parse_hardware_spec_str};
use kverify_core::contract::parse_contract_str;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(|p| p.parent()) {
        Some(root) => root.to_path_buf(),
        None => panic!("Failed resolving workspace root"),
    }
}

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return,
    };
    for entry_res in entries {
        if let Ok(entry) = entry_res {
            let p = entry.path();
            if p.is_dir() {
                let name = p.file_name().and_then(|s| s.to_str()).map_or("", |v| v);
                if name != "target" && name != ".git" {
                    collect_files_with_ext(&p, ext, out);
                }
            } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                out.push(p);
            }
        }
    }
}

#[test]
fn enforce_disjoint_docs_and_code_law() {
    let root = workspace_root();
    let mut md_files = vec![root.join("AGENTS.md")];
    collect_files_with_ext(&root.join("docs"), "md", &mut md_files);
    assert!(md_files.len() >= 3);

    let fence = String::from_utf8(vec![b'`', b'`', b'`']).expect("utf8");
    let forbidden_exts = [".rs", ".py", ".toml"];

    for md in md_files {
        let content = fs::read_to_string(&md).expect("read markdown");
        assert!(
            !content.contains(&fence),
            "Code fence forbidden in documentation: {}",
            md.display()
        );
        for ext in &forbidden_exts {
            assert!(
                !content.contains(ext),
                "Concrete source extension '{}' forbidden in documentation: {}",
                ext,
                md.display()
            );
        }
    }
}

#[test]
fn enforce_zero_comments_in_rust_sources() {
    let root = workspace_root();
    let mut rs_files = Vec::new();
    collect_files_with_ext(&root.join("crates"), "rs", &mut rs_files);
    assert!(rs_files.len() >= 15);

    let slash_slash = String::from_utf8(vec![b'/', b'/']).expect("utf8");
    let slash_star = String::from_utf8(vec![b'/', b'*']).expect("utf8");

    for rf in &rs_files {
        let text = fs::read_to_string(rf).expect("read rs");
        assert!(
            !text.contains(&slash_slash),
            "Line comment token forbidden in Rust file: {}",
            rf.display()
        );
        assert!(
            !text.contains(&slash_star),
            "Block comment token forbidden in Rust file: {}",
            rf.display()
        );
    }
}

#[test]
fn enforce_zero_silent_fallbacks() {
    let root = workspace_root();
    let mut rs_files = Vec::new();
    collect_files_with_ext(&root.join("crates"), "rs", &mut rs_files);
    let forbidden_rs_1 = format!("{}_{}", "unwrap_or", "default");
    let forbidden_rs_2 = format!("{}({})", "serde", "default");
    let forbidden_rs_3 = format!(".{}_{}(", "unwrap", "or");
    let forbidden_rs_4 = format!("{}", 1_i64 << 20);

    for rf in &rs_files {
        let text = fs::read_to_string(rf).expect("read rs");
        assert!(
            !text.contains(&forbidden_rs_1),
            "Silent default fallback forbidden in {}",
            rf.display()
        );
        assert!(
            !text.contains(&forbidden_rs_2),
            "Silent serde default forbidden in {}",
            rf.display()
        );
        assert!(
            !text.contains(&forbidden_rs_3),
            "Implicit unwrap fallback forbidden in {}",
            rf.display()
        );
        assert!(
            !text.contains(&forbidden_rs_4),
            "Hardcoded 20-bit McCormick bound magic constant forbidden in {}",
            rf.display()
        );
    }

    assert!(
        parse_contract_str("{\"kernel_name\": \"k\"}", "bad_contract").is_err(),
        "Contract parser must reject missing required fields"
    );
    assert!(
        parse_contract_str(
            "{\"kernel_name\":\"k\",\"block_dim_expr\":\"N\",\"threads_per_block\":1,\"dims\":{\"N\":{\"min\":1,\"max\":64,\"divisible_by\":1}},\"scalar_bindings\":{\"grid_y\":\"N\"},\"tensors\":{}}",
            "legacy_grid_key"
        )
        .is_err(),
        "Contract parser must reject launch geometry smuggled in scalar_bindings"
    );
    assert!(
        parse_contract_str(
            "{\"kernel_name\":\"k\",\"block_dim_expr\":\"N\",\"launch_grid\":{\"x\":{\"expr\":\"N\",\"abi_type\":\"uint16\"}},\"threads_per_block\":1,\"dims\":{\"N\":{\"min\":1,\"max\":64,\"divisible_by\":1}},\"scalar_bindings\":{},\"tensors\":{}}",
            "bad_abi_type"
        )
        .is_err(),
        "Contract parser must reject non-canonical ABI integer type strings"
    );
    assert!(
        parse_contract_str(
            "{\"kernel_name\":\"k\",\"block_dim_expr\":\"N\",\"launch_grid\":{\"x\":{\"expr\":\"N * 2\",\"abi_type\":\"u16\"}},\"threads_per_block\":1,\"dims\":{\"N\":{\"min\":1,\"max\":64,\"divisible_by\":1}},\"scalar_bindings\":{},\"tensors\":{}}",
            "contradictory_1d_launch_grid"
        )
        .is_err(),
        "Contract parser must reject 1D launch_grid.x mismatching block_dim_expr"
    );
    assert!(
        parse_contract_str(
            "{\"kernel_name\":\"k\",\"block_dim_expr\":\"N\",\"threads_per_block\":1,\"dims\":{\"N\":{\"min\":1,\"max\":64,\"divisible_by\":1}},\"scalar_bindings\":{},\"tensors\":{\"x\":{\"access\":\"read_only\",\"elem_bytes\":4,\"total_elements_expr\":\"N\",\"value_domain\":\"unbounded_float\"}}}",
            "invalid_float_value_domain"
        )
        .is_err(),
        "Contract parser must reject unrecognized float value_domain identifiers"
    );
    assert!(
        parse_hardware_spec_str("arch_id = \"x\"\nvendor = \"cuda\"\n", "bad_arch").is_err(),
        "Hardware spec parser must reject missing required fields"
    );
}

#[test]
fn enforce_zero_hardcoded_launch_limits_in_prover_and_silicon_specs() {
    let root = workspace_root();
    let mut checked_files = Vec::new();
    collect_files_with_ext(&root.join("crates"), "rs", &mut checked_files);
    collect_files_with_ext(&root.join("archs"), "toml", &mut checked_files);

    let forbidden_u16_lit = format!("{}", u16::MAX);
    let forbidden_launch_key = format!("{}_{}", "max_block", "dim");

    for path in &checked_files {
        let text = fs::read_to_string(path).expect("read source or silicon spec");
        assert!(
            !text.contains(&forbidden_u16_lit),
            "Hardcoded 16-bit launch magic constant forbidden in {}",
            path.display()
        );
        assert!(
            !text.contains(&forbidden_launch_key),
            "Driver launch descriptor limit forbidden in {}",
            path.display()
        );
    }
}

#[test]
fn verify_all_declarative_hardware_specs_load_strictly() {
    let root = workspace_root();
    let arch_names = [
        "ascend_dav_c220",
        "ascend_dav_c220_hivm",
        "ascend_dav_c310",
        "ascend_dav_m200",
        "cuda_sm80",
        "cuda_sm90a",
        "cuda_sm100a",
        "cuda_sm120",
    ];
    for name in &arch_names {
        let path = root.join("archs").join(format!("{}.toml", name));
        let spec = load_hardware_spec(&path).expect("valid declarative hardware TOML");
        assert_eq!(&spec.arch_id, name);
        assert!(!spec.sram_pools.is_empty());
        assert!(!spec.semaphores.is_empty());
    }
}

#[test]
fn enforce_zero_vendor_branching_and_in_process_solver_in_prover_tiers() {
    let root = workspace_root();
    let mut tier_files = Vec::new();
    collect_files_with_ext(&root.join("crates/kverify-ir/src"), "rs", &mut tier_files);
    collect_files_with_ext(
        &root.join("crates/kverify-middle/src"),
        "rs",
        &mut tier_files,
    );
    collect_files_with_ext(
        &root.join("crates/kverify-prover/src"),
        "rs",
        &mut tier_files,
    );
    assert!(tier_files.len() >= 10);

    let forbidden_vendor_a = format!("\"{}\"", "ascend");
    let forbidden_vendor_b = format!("\"{}\"", "cuda");
    let forbidden_unit_a = format!("\"{}", "WARP_GROUP");
    let forbidden_unit_b = format!("\"{}", "PIPE_");
    let forbidden_unit_c = format!("\"{}\"", "TMA_ENGINE");
    let forbidden_subproc = format!("{}::{}", "std", "process");

    for tf in &tier_files {
        let text = fs::read_to_string(tf).expect("read tier source");
        for tok in [
            &forbidden_vendor_a,
            &forbidden_vendor_b,
            &forbidden_unit_a,
            &forbidden_unit_b,
            &forbidden_unit_c,
            &forbidden_subproc,
        ] {
            assert!(
                !text.contains(tok),
                "Forbidden vendor/unit/subprocess coupling '{}' in {}",
                tok,
                tf.display()
            );
        }
    }
}

#[test]
fn enforce_domain_contract_test_hygiene() {
    let root = workspace_root();
    let mut corpus_files = Vec::new();
    collect_files_with_ext(&root.join("corpus"), "ptx", &mut corpus_files);
    collect_files_with_ext(&root.join("corpus"), "mlir", &mut corpus_files);
    collect_files_with_ext(&root.join("corpus"), "ll", &mut corpus_files);
    collect_files_with_ext(&root.join("corpus"), "json", &mut corpus_files);

    let forbidden_tokens = ["round", "issue", "bug", "zeroday", "pr1", "fix0"];
    for cf in &corpus_files {
        let fname = cf
            .file_name()
            .and_then(|s| s.to_str())
            .map_or("", |v| v)
            .to_ascii_lowercase();
        for bad in &forbidden_tokens {
            assert!(
                !fname.contains(bad),
                "Patch-log or ticket token '{}' forbidden in corpus filename: {}",
                bad,
                cf.display()
            );
        }
    }

    let e2e_text =
        fs::read_to_string(root.join("crates/kverify-cli/tests/end_to_end.rs")).expect("read e2e");
    let forbidden_whitebox = format!("{}.{}", "slice_stats", "pruned_compute_insts");
    let forbidden_timer = format!("{}(", "elapsed");
    assert!(
        !e2e_text.contains(&forbidden_whitebox),
        "White-box pruning counter assertion forbidden in functional end_to_end suite"
    );
    assert!(
        !e2e_text.contains(&forbidden_timer),
        "Wall-clock latency threshold assertion forbidden in functional end_to_end suite"
    );
}
