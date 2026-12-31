#![deny(warnings)]

use std::fs;
use std::path::Path;

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::cfg::CfgProgram;

pub mod llvm;
pub mod mlir;
pub mod ptx;
pub mod ptx_lexer;
pub mod ssa_builder;

pub fn lift_ir_file(
    path: &Path,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    lift_ir_file_with_witness(path, contract, arch).map(|(cfg, _)| cfg)
}

pub fn lift_ir_file_with_witness(
    path: &Path,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<(CfgProgram, Option<std::collections::BTreeMap<String, i64>>), String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading IR file '{}': {}", path.display(), e))?;
    let ext = match path.extension().and_then(|s| s.to_str()) {
        Some(e) => e,
        None => {
            return Err(format!(
                "Missing file extension on IR path '{}'",
                path.display()
            ))
        }
    };
    if ext == "ptx" {
        ptx::parse_ptx_with_witness(&text, contract, arch)
    } else {
        lift_ir_str(&text, ext, contract, arch).map(|cfg| (cfg, None))
    }
}

pub fn lift_ir_str(
    text: &str,
    ext: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    match ext.trim_start_matches('.') {
        "ptx" => ptx::parse_ptx_to_cfg(text, contract, arch),
        "ll" => llvm::parse_llvm_to_cfg(text, contract, arch),
        "mlir" => mlir::parse_mlir_to_cfg(text, contract, arch),
        other => Err(format!("Unsupported IR extension '.{}'", other)),
    }
}
