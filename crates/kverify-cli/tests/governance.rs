#![deny(warnings)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    match manifest_dir.parent().and_then(|p| p.parent()) {
        Some(root) => root.to_path_buf(),
        None => panic!("Failed resolving workspace root"),
    }
}

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("read directory");
    for entry_res in entries {
        let entry = entry_res.expect("read directory entry");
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
    let inline_allow = format!("#[{}(", "allow");
    let crate_allow = format!("#![{}(", "allow");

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
        assert!(
            !text.contains(&inline_allow) && !text.contains(&crate_allow),
            "Inline lint suppression forbidden in Rust file: {}",
            rf.display()
        );
    }

    let mut py_files = Vec::new();
    collect_files_with_ext(&root.join("python"), "py", &mut py_files);
    assert!(py_files.len() >= 2);
    let triple_dquote = String::from_utf8(vec![b'"', b'"', b'"']).expect("utf8");
    let triple_squote = String::from_utf8(vec![b'\'', b'\'', b'\'']).expect("utf8");
    for pf in &py_files {
        let text = fs::read_to_string(pf).expect("read py");
        assert!(
            !text.contains(&triple_dquote) && !text.contains(&triple_squote),
            "Docstring or triple-quoted block forbidden in Python file: {}",
            pf.display()
        );
        for (ln_idx, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            assert!(
                !trimmed.starts_with('#'),
                "Line comment forbidden in Python file {}:{}",
                pf.display(),
                ln_idx + 1
            );
        }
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
    let invalid_defaults = [
        format!(".{}(0,", "map_or"),
        format!(".{}(|_|0", "unwrap_or_else"),
    ];
    let forbidden_rs_4 = format!("{}", 1_i64 << 20);

    for rf in &rs_files {
        let text = fs::read_to_string(rf).expect("read rs");
        assert!(
            !text.contains(&forbidden_rs_1)
                && !invalid_defaults
                    .iter()
                    .any(|d| text.split_whitespace().collect::<String>().contains(d)),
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
}

#[test]
fn enforce_zero_hardcoded_launch_limits_in_prover_and_silicon_specs() {
    let root = workspace_root();
    let mut checked_files = Vec::new();
    collect_files_with_ext(&root.join("crates"), "rs", &mut checked_files);
    collect_files_with_ext(&root.join("archs"), "toml", &mut checked_files);

    let group_width = (1_u16 << 7).to_string();
    let forbidden_u16_lit = format!("{}", u16::MAX);
    let forbidden_launch_key = format!("{}_{}", "max_block", "dim");

    for path in &checked_files {
        let text = fs::read_to_string(path).expect("read source or silicon spec");
        assert!(
            !text.contains(&forbidden_u16_lit)
                && (!["kverify-frontends", "kverify-prover"]
                    .iter()
                    .any(|s| path.to_string_lossy().contains(s))
                    || !text.lines().any(|l| l.split('"').step_by(2).any(|code| code
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|t| t == group_width)))),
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
fn enforce_zero_vendor_branching_and_in_process_solver_in_prover_tiers() {
    let root = workspace_root();
    let mut arch_files = Vec::new();
    collect_files_with_ext(&root.join("archs"), "toml", &mut arch_files);
    assert_eq!(arch_files.len(), 8);

    let mut declared_unit_literals = BTreeSet::new();
    for af in &arch_files {
        let raw_toml = fs::read_to_string(af).expect("read arch toml");
        let parsed: toml::Value = toml::from_str(&raw_toml).expect("valid toml syntax");
        let units = parsed
            .get("units")
            .and_then(toml::Value::as_array)
            .expect("units array in arch toml");
        assert!(!units.is_empty());
        for u in units {
            let uname = u.as_str().expect("string unit name");
            declared_unit_literals.insert(format!("\"{}\"", uname));
        }
    }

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
    let forbidden_unit_prefix_a = format!("\"{}", "WARP_GROUP");
    let forbidden_unit_prefix_b = format!("\"{}", "PIPE_");
    let forbidden_subproc = format!("{}::{}", "std", "process");

    for tf in &tier_files {
        let text = fs::read_to_string(tf).expect("read tier source");
        for tok in [
            &forbidden_vendor_a,
            &forbidden_vendor_b,
            &forbidden_unit_prefix_a,
            &forbidden_unit_prefix_b,
            &forbidden_subproc,
        ] {
            assert!(
                !text.contains(tok),
                "Forbidden vendor/unit/subprocess coupling '{}' in {}",
                tok,
                tf.display()
            );
        }
        for unit_lit in &declared_unit_literals {
            assert!(
                !text.contains(unit_lit),
                "Hardcoded hardware unit literal {} forbidden in {}",
                unit_lit,
                tf.display()
            );
        }
    }

    let mut prover_files = Vec::new();
    collect_files_with_ext(
        &root.join("crates/kverify-prover/src"),
        "rs",
        &mut prover_files,
    );
    let forbidden_prover_patterns = [
        "if let SatOutcome::Sat(",
        "if let Ok(SatOutcome::Sat(",
        "declare_var(\"b1\")",
        "declare_var(\"b2\")",
        "declare_bounded_var(\"tid1\"",
        "declare_bounded_var(\"tid2\"",
        "declare_bounded_var(\"tid_a\"",
        "declare_bounded_var(\"tid_b\"",
        "declare_bounded_var(\"sb1\"",
        "declare_bounded_var(\"sb2\"",
    ];
    for pf in &prover_files {
        let text = fs::read_to_string(pf).expect("read prover source");
        for pat in &forbidden_prover_patterns {
            assert!(
                !text.contains(pat),
                "Forbidden non-exhaustive SatOutcome or unprefixed multi-instance symbol '{}' in {}",
                pat,
                pf.display()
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
