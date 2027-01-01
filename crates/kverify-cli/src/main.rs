#![deny(warnings)]

use std::fs;
use std::path::PathBuf;
use std::process;

use clap::{Parser, Subcommand};
use kverify_core::contract::{
    bind_observed_launch_to_point_contract_json, synthesize_candidate_contract_from_launches_json,
    Verdict,
};
use kverify_core::report::format_critical_shapes_json;
use kverify_prover::engine::{synthesize_only_file, verify_equivalence_files, verify_ir_files};

#[derive(Debug, Parser)]
#[command(name = "kverify", version, disable_help_subcommand = true)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    Check {
        ir_path: PathBuf,
        #[arg(long = "peer-ir")]
        peer_ir_path: Option<PathBuf>,
        #[arg(long = "contract")]
        contract_path: PathBuf,
        #[arg(long = "arch")]
        arch_spec: String,
        #[arg(long = "archs-dir")]
        archs_dir: Option<PathBuf>,
        #[arg(long = "out-report")]
        out_report: Option<PathBuf>,
        #[arg(long = "out-shapes")]
        out_shapes: Option<PathBuf>,
        #[arg(long = "dump-smt2")]
        dump_smt2: Option<PathBuf>,
    },
    #[command(name = "synthesize-shapes")]
    SynthesizeShapes {
        ir_path: PathBuf,
        #[arg(long = "contract")]
        contract_path: PathBuf,
        #[arg(long = "arch")]
        arch_spec: String,
        #[arg(long = "archs-dir")]
        archs_dir: Option<PathBuf>,
        #[arg(long = "out-shapes")]
        out_shapes: Option<PathBuf>,
    },
    #[command(name = "verify-equiv")]
    VerifyEquiv {
        baseline_ir: PathBuf,
        candidate_ir: PathBuf,
        #[arg(long = "contract")]
        contract_path: PathBuf,
        #[arg(long = "arch")]
        arch_spec: String,
        #[arg(long = "archs-dir")]
        archs_dir: Option<PathBuf>,
        #[arg(long = "out-report")]
        out_report: Option<PathBuf>,
        #[arg(long = "dump-smt2")]
        dump_smt2: Option<PathBuf>,
    },
    #[command(name = "bind-launch")]
    BindLaunch {
        trace_path: PathBuf,
        #[arg(long = "launch-index", default_value_t = 0)]
        launch_index: usize,
        #[arg(long = "out-contract")]
        out_contract: Option<PathBuf>,
    },
    #[command(name = "synthesize-contract")]
    SynthesizeContract {
        trace_path: PathBuf,
        #[arg(long = "out-contract")]
        out_contract: Option<PathBuf>,
    },
}

fn run_cli() -> Result<i32, String> {
    let cli = match Cli::try_parse() {
        Ok(parsed) => parsed,
        Err(e) => {
            if !e.use_stderr() {
                print!("{}", e);
                return Ok(0);
            }
            return Err(e.to_string());
        }
    };
    match cli.command {
        Commands::Check {
            ir_path,
            peer_ir_path,
            contract_path,
            arch_spec,
            archs_dir,
            out_report,
            out_shapes,
            dump_smt2,
        } => {
            let rep = verify_ir_files(
                &ir_path,
                peer_ir_path.as_deref(),
                &contract_path,
                &arch_spec,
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
        Commands::SynthesizeShapes {
            ir_path,
            contract_path,
            arch_spec,
            archs_dir,
            out_shapes,
        } => {
            let (k_name, a_id, shapes) =
                synthesize_only_file(&ir_path, &contract_path, &arch_spec, archs_dir.as_deref())?;
            let payload = format_critical_shapes_json(&k_name, &a_id, &shapes);
            if let Some(sp) = out_shapes {
                fs::write(&sp, format!("{}\n", payload))
                    .map_err(|e| format!("Failed writing shapes '{}': {}", sp.display(), e))?;
            }
            println!("{}", payload);
            Ok(0)
        }
        Commands::VerifyEquiv {
            baseline_ir,
            candidate_ir,
            contract_path,
            arch_spec,
            archs_dir,
            out_report,
            dump_smt2,
        } => {
            let rep = verify_equivalence_files(
                &baseline_ir,
                &candidate_ir,
                &contract_path,
                &arch_spec,
                archs_dir.as_deref(),
                dump_smt2.as_deref(),
            )?;
            let json_str = rep.to_json_string();
            if let Some(rp) = out_report {
                fs::write(&rp, format!("{}\n", json_str))
                    .map_err(|e| format!("Failed writing report '{}': {}", rp.display(), e))?;
            }
            println!("{}", json_str);
            Ok(rep.exit_code)
        }
        Commands::BindLaunch {
            trace_path,
            launch_index,
            out_contract,
        } => {
            let trace_str = fs::read_to_string(&trace_path).map_err(|e| {
                format!(
                    "Failed reading launch trace '{}': {}",
                    trace_path.display(),
                    e
                )
            })?;
            let contract_json =
                bind_observed_launch_to_point_contract_json(&trace_str, launch_index)?;
            if let Some(cp) = out_contract {
                fs::write(&cp, format!("{}\n", contract_json)).map_err(|e| {
                    format!("Failed writing point contract '{}': {}", cp.display(), e)
                })?;
            }
            println!("{}", contract_json);
            Ok(0)
        }
        Commands::SynthesizeContract {
            trace_path,
            out_contract,
        } => {
            let trace_str = fs::read_to_string(&trace_path).map_err(|e| {
                format!(
                    "Failed reading launch trace '{}': {}",
                    trace_path.display(),
                    e
                )
            })?;
            let contract_json = synthesize_candidate_contract_from_launches_json(&trace_str)?;
            if let Some(cp) = out_contract {
                fs::write(&cp, format!("{}\n", contract_json)).map_err(|e| {
                    format!(
                        "Failed writing synthesized candidate contract '{}': {}",
                        cp.display(),
                        e
                    )
                })?;
            }
            println!("{}", contract_json);
            Ok(0)
        }
    }
}

fn main() {
    match run_cli() {
        Ok(code) => process::exit(code),
        Err(err) => {
            eprintln!("kverify error: {}", err);
            process::exit(Verdict::Unknown.exit_code());
        }
    }
}
