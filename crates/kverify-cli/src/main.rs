#![deny(warnings)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use kverify_core::contract::Verdict;
use kverify_core::json_codec::{to_json_pretty, JsonVal};
use kverify_prover::engine::{synthesize_only_file, verify_equivalence_files, verify_ir_file};

fn run_args(args: &[String]) -> Result<i32, String> {
    if args.len() < 2 {
        return Err(
            "Usage: kverify <check|synthesize-shapes|verify-equiv> <ir_path> ...".to_string(),
        );
    }
    let subcmd = args[1].as_str();
    match subcmd {
        "check" => {
            if args.len() < 3 {
                return Err("Missing <ir_path> for 'kverify check'".to_string());
            }
            let ir_path = PathBuf::from(&args[2]);
            let mut contract_path: Option<PathBuf> = None;
            let mut arch_spec: Option<String> = None;
            let mut archs_dir: Option<PathBuf> = None;
            let mut out_report: Option<PathBuf> = None;
            let mut out_shapes: Option<PathBuf> = None;
            let mut dump_smt2: Option<PathBuf> = None;

            let mut idx = 3usize;
            while idx < args.len() {
                let flag = args[idx].as_str();
                if idx + 1 >= args.len() {
                    return Err(format!("Missing argument value for flag '{}'", flag));
                }
                let val = &args[idx + 1];
                match flag {
                    "--contract" => contract_path = Some(PathBuf::from(val)),
                    "--arch" => arch_spec = Some(val.clone()),
                    "--archs-dir" => archs_dir = Some(PathBuf::from(val)),
                    "--out-report" => out_report = Some(PathBuf::from(val)),
                    "--out-shapes" => out_shapes = Some(PathBuf::from(val)),
                    "--dump-smt2" => dump_smt2 = Some(PathBuf::from(val)),
                    _ => return Err(format!("Unknown CLI flag '{}'", flag)),
                }
                idx += 2;
            }

            let c_path = contract_path
                .ok_or_else(|| "Missing required '--contract <path>'".to_string())?;
            let a_spec =
                arch_spec.ok_or_else(|| "Missing required '--arch <arch_id>'".to_string())?;

            let rep = verify_ir_file(
                &ir_path,
                &c_path,
                &a_spec,
                archs_dir.as_deref(),
                dump_smt2.as_deref(),
            )?;
            let json_str = rep.to_json_string();
            if let Some(rp) = out_report {
                fs::write(&rp, format!("{}\n", json_str))
                    .map_err(|e| format!("Failed writing report '{}': {}", rp.display(), e))?;
            }
            if let Some(sp) = out_shapes {
                let shapes_str = rep.critical_shapes_json_string();
                fs::write(&sp, format!("{}\n", shapes_str))
                    .map_err(|e| format!("Failed writing shapes '{}': {}", sp.display(), e))?;
            }
            println!("{}", json_str);
            Ok(rep.exit_code)
        }
        "synthesize-shapes" => {
            if args.len() < 3 {
                return Err("Missing <ir_path> for 'kverify synthesize-shapes'".to_string());
            }
            let ir_path = PathBuf::from(&args[2]);
            let mut contract_path: Option<PathBuf> = None;
            let mut arch_spec: Option<String> = None;
            let mut archs_dir: Option<PathBuf> = None;
            let mut out_shapes: Option<PathBuf> = None;

            let mut idx = 3usize;
            while idx < args.len() {
                let flag = args[idx].as_str();
                if idx + 1 >= args.len() {
                    return Err(format!("Missing argument value for flag '{}'", flag));
                }
                let val = &args[idx + 1];
                match flag {
                    "--contract" => contract_path = Some(PathBuf::from(val)),
                    "--arch" => arch_spec = Some(val.clone()),
                    "--archs-dir" => archs_dir = Some(PathBuf::from(val)),
                    "--out-shapes" => out_shapes = Some(PathBuf::from(val)),
                    _ => return Err(format!("Unknown CLI flag '{}'", flag)),
                }
                idx += 2;
            }

            let c_path = contract_path
                .ok_or_else(|| "Missing required '--contract <path>'".to_string())?;
            let a_spec =
                arch_spec.ok_or_else(|| "Missing required '--arch <arch_id>'".to_string())?;
            let (k_name, a_id, shapes) =
                synthesize_only_file(&ir_path, &c_path, &a_spec, archs_dir.as_deref())?;
            let arr: Vec<JsonVal> = shapes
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
            let payload = to_json_pretty(
                &JsonVal::Obj(vec![
                    ("kernel_name".to_string(), JsonVal::Str(k_name)),
                    ("arch_id".to_string(), JsonVal::Str(a_id)),
                    ("critical_shapes".to_string(), JsonVal::Arr(arr)),
                ]),
                0,
            );
            if let Some(sp) = out_shapes {
                fs::write(&sp, format!("{}\n", payload))
                    .map_err(|e| format!("Failed writing shapes '{}': {}", sp.display(), e))?;
            }
            println!("{}", payload);
            Ok(0)
        }
        "verify-equiv" => {
            if args.len() < 4 {
                return Err(
                    "Missing <baseline_ir> <candidate_ir> for 'kverify verify-equiv'".to_string(),
                );
            }
            let base_path = Path::new(&args[2]);
            let cand_path = Path::new(&args[3]);
            let mut contract_path: Option<PathBuf> = None;
            let mut arch_spec: Option<String> = None;
            let mut archs_dir: Option<PathBuf> = None;
            let mut out_report: Option<PathBuf> = None;

            let mut idx = 4usize;
            while idx < args.len() {
                let flag = args[idx].as_str();
                if idx + 1 >= args.len() {
                    return Err(format!("Missing argument value for flag '{}'", flag));
                }
                let val = &args[idx + 1];
                match flag {
                    "--contract" => contract_path = Some(PathBuf::from(val)),
                    "--arch" => arch_spec = Some(val.clone()),
                    "--archs-dir" => archs_dir = Some(PathBuf::from(val)),
                    "--out-report" => out_report = Some(PathBuf::from(val)),
                    _ => return Err(format!("Unknown CLI flag '{}'", flag)),
                }
                idx += 2;
            }

            let c_path = contract_path
                .ok_or_else(|| "Missing required '--contract <path>'".to_string())?;
            let a_spec =
                arch_spec.ok_or_else(|| "Missing required '--arch <arch_id>'".to_string())?;

            let rep = verify_equivalence_files(
                base_path,
                cand_path,
                &c_path,
                &a_spec,
                archs_dir.as_deref(),
            )?;
            let json_str = rep.to_json_string();
            if let Some(rp) = out_report {
                fs::write(&rp, format!("{}\n", json_str))
                    .map_err(|e| format!("Failed writing report '{}': {}", rp.display(), e))?;
            }
            println!("{}", json_str);
            Ok(rep.exit_code)
        }
        other => Err(format!("Unknown subcommand '{}'", other)),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match run_args(&args) {
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("kverify error: {}", err);
            process::exit(Verdict::Unknown.exit_code());
        }
    }
}
