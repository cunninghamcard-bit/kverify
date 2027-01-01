use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiBindingMode, AbiIntType, KernelContract};
use kverify_core::report::{AbiParamBinding, IrSiteRecord, SourceLocation};
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, CoreRole, IrLocationTable, LaunchRequirements,
    MemKind, PhiNode, PtrInfo, SyncKind, Terminator,
};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};

fn addrspace_name(id: i64) -> Result<&'static str, String> {
    match id {
        0 => Ok("stack"),
        1 => Ok("gm"),
        2 => Ok("ub"),
        3 => Ok("l1"),
        4 => Ok("l0a"),
        5 => Ok("l0b"),
        6 => Ok("l0c"),
        _ => Err(format!("Unknown LLVM address space {id}")),
    }
}

fn pipe_name(id: i64) -> Result<&'static str, String> {
    match id {
        0 => Ok("PIPE_S"),
        1 => Ok("PIPE_V"),
        2 => Ok("PIPE_M"),
        3 => Ok("PIPE_MTE1"),
        4 => Ok("PIPE_MTE2"),
        5 => Ok("PIPE_MTE3"),
        6 => Ok("PIPE_FIX"),
        _ => Err(format!("Unknown CCE pipe ID {}", id)),
    }
}

fn extract_addrspace(ty: &str, implicit: i64) -> Result<i64, String> {
    let Some((_, rest)) = ty.split_once("addrspace(") else {
        return Ok(implicit);
    };
    let id = rest
        .split_once(')')
        .and_then(|(id, _)| id.trim().parse().ok())
        .ok_or_else(|| format!("Malformed LLVM address space in '{ty}'"))?;
    addrspace_name(id)?;
    Ok(id)
}

fn llvm_elem_bytes(ty: &str) -> Result<i64, String> {
    match ty.trim() {
        "i1" | "i8" => Ok(1),
        "half" | "bfloat" | "i16" => Ok(2),
        "float" | "i32" => Ok(4),
        "double" | "i64" => Ok(8),
        _ => Err(format!("Unsupported LLVM element type '{ty}'")),
    }
}

fn llvm_pointee_bytes(ty: &str) -> Result<i64, String> {
    let base = ty
        .trim_end_matches('*')
        .split("addrspace(")
        .next()
        .ok_or_else(|| format!("Missing pointer type in '{ty}'"))?
        .trim();
    match base {
        "ptr" => Ok(1),
        _ => llvm_elem_bytes(base),
    }
}

#[derive(Debug, Clone)]
struct LlvmDiLocation {
    line: u32,
    col: u32,
    scope: Option<u32>,
    inlined_at: Option<u32>,
}

fn extract_llvm_md_attr<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}:");
    let pos = body.find(&needle)?;
    let rest = body[pos + needle.len()..].trim_start();
    if let Some(after_q) = rest.strip_prefix('"') {
        let end_q = after_q.find('"')?;
        return Some(&after_q[..end_q]);
    }
    let end = rest
        .find(|c: char| c == ',' || c == ')' || c.is_whitespace())
        .map_or(rest.len(), |v| v);
    Some(&rest[..end])
}

fn parse_llvm_debug_tables(
    text: &str,
) -> (
    BTreeMap<u32, String>,
    BTreeMap<u32, u32>,
    BTreeMap<u32, LlvmDiLocation>,
) {
    let mut files: BTreeMap<u32, String> = BTreeMap::new();
    let mut scope_files: BTreeMap<u32, u32> = BTreeMap::new();
    let mut locs: BTreeMap<u32, LlvmDiLocation> = BTreeMap::new();

    for raw in text.lines() {
        let t = raw.trim();
        let Some(after_bang) = t.strip_prefix('!') else {
            continue;
        };
        let Some((id_str, rhs_raw)) = after_bang.split_once('=') else {
            continue;
        };
        let Ok(md_id) = id_str.trim().parse::<u32>() else {
            continue;
        };
        let rhs = rhs_raw.trim();
        if rhs.contains("!DIFile(") {
            let fname = extract_llvm_md_attr(rhs, "filename");
            let dir = extract_llvm_md_attr(rhs, "directory");
            if let Some(f) = fname {
                let full = match dir {
                    Some(d) if !d.is_empty() && !f.starts_with('/') => {
                        format!("{}/{}", d.trim_end_matches('/'), f)
                    }
                    _ => f.to_string(),
                };
                files.insert(md_id, full);
            }
        } else if rhs.contains("!DILocation(") {
            let line = extract_llvm_md_attr(rhs, "line")
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&l| l > 0);
            let col = match extract_llvm_md_attr(rhs, "column").and_then(|s| s.parse::<u32>().ok())
            {
                Some(c) => c,
                None => 0,
            };
            let scope = extract_llvm_md_attr(rhs, "scope")
                .and_then(|s| s.strip_prefix('!'))
                .and_then(|s| s.parse::<u32>().ok());
            let inlined_at = extract_llvm_md_attr(rhs, "inlinedAt")
                .and_then(|s| s.strip_prefix('!'))
                .and_then(|s| s.parse::<u32>().ok());
            if let Some(ln_v) = line {
                locs.insert(
                    md_id,
                    LlvmDiLocation {
                        line: ln_v,
                        col,
                        scope,
                        inlined_at,
                    },
                );
            }
        } else if let Some(fref) = extract_llvm_md_attr(rhs, "file")
            .and_then(|s| s.strip_prefix('!'))
            .and_then(|s| s.parse::<u32>().ok())
        {
            scope_files.insert(md_id, fref);
        }
    }
    (files, scope_files, locs)
}

fn resolve_llvm_dbg(
    dbg_id: u32,
    files: &BTreeMap<u32, String>,
    scope_files: &BTreeMap<u32, u32>,
    locs: &BTreeMap<u32, LlvmDiLocation>,
) -> (Option<SourceLocation>, Vec<SourceLocation>) {
    let mut chain = Vec::new();
    let mut cur = Some(dbg_id);
    let mut visited = Vec::new();
    while let Some(id) = cur {
        if visited.contains(&id) || visited.len() >= 8 {
            break;
        }
        visited.push(id);
        let Some(loc) = locs.get(&id) else {
            break;
        };
        let file = loc
            .scope
            .and_then(|sc| scope_files.get(&sc).copied().or(Some(sc)))
            .and_then(|fid| files.get(&fid))
            .cloned();
        if let Some(fpath) = file {
            chain.push(SourceLocation {
                file: fpath,
                line: loc.line,
                col: if loc.col == 0 { None } else { Some(loc.col) },
                origin: "llvm_dbg".to_string(),
            });
        }
        cur = loc.inlined_at;
    }
    if chain.is_empty() {
        (None, Vec::new())
    } else {
        let primary = chain.remove(0);
        (Some(primary), chain)
    }
}

fn extract_llvm_opcode(line: &str) -> String {
    let mut rhs = match line.find('=') {
        Some(eq) if line.trim_start().starts_with('%') => line[eq + 1..].trim_start(),
        _ => line.trim_start(),
    };
    for prefix in ["musttail ", "notail ", "tail "] {
        if let Some(rest) = rhs.strip_prefix(prefix) {
            rhs = rest.trim_start();
            break;
        }
    }
    let end = rhs
        .find(|c: char| c.is_whitespace() || c == '(' || c == ':')
        .map_or(rhs.len(), |v| v);
    rhs[..end].to_string()
}

fn strip_llvm_lines(text: &str) -> Vec<(String, IrSiteRecord)> {
    let (files, scope_files, locs) = parse_llvm_debug_tables(text);
    let mut out = Vec::new();
    for (line_idx, raw) in text.lines().enumerate() {
        let ir_line = line_idx + 1;
        let ir_col = raw
            .bytes()
            .position(|b| b != b' ' && b != b'\t')
            .map(|p| p + 1);
        let trimmed = raw.trim();
        if let Some(after_lbl) = trimmed.strip_prefix("; <label>:") {
            if let Some(colon) = after_lbl.find(':') {
                let lbl = after_lbl[..colon].trim();
                if !lbl.is_empty() {
                    let text_ln = format!("{}:", lbl);
                    out.push((
                        text_ln.clone(),
                        IrSiteRecord {
                            ir_line,
                            ir_col,
                            opcode: text_ln,
                            source: None,
                            inlined_at: Vec::new(),
                        },
                    ));
                    continue;
                }
            }
        }
        let no_comment = match trimmed.find(';') {
            Some(idx) => trimmed[..idx].trim(),
            None => trimmed,
        };
        if no_comment.is_empty() {
            continue;
        }
        if no_comment.starts_with("attributes ")
            || no_comment.starts_with('!')
            || no_comment.starts_with("source_filename")
            || no_comment.starts_with("target ")
            || no_comment.starts_with("declare ")
            || no_comment.contains(" = type {")
        {
            continue;
        }
        let mut dbg_id = None;
        if let Some(dpos) = no_comment.find("!dbg !") {
            let after_d = &no_comment[dpos + 6..];
            let end_d = after_d
                .find(|c: char| !c.is_ascii_digit())
                .map_or(after_d.len(), |v| v);
            dbg_id = after_d[..end_d].parse::<u32>().ok();
        }
        let mut line = no_comment.to_string();
        if let Some(bang_pos) = line.find(", !") {
            line = line[..bang_pos].trim().to_string();
        }
        while let Some(hash_pos) = line.rfind(" #") {
            let tail = &line[hash_pos + 2..];
            if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
                line = line[..hash_pos].trim().to_string();
            } else {
                break;
            }
        }
        if !line.is_empty() {
            let (source, inlined_at) = match dbg_id {
                Some(id) => resolve_llvm_dbg(id, &files, &scope_files, &locs),
                None => (None, Vec::new()),
            };
            let site = IrSiteRecord {
                ir_line,
                ir_col,
                opcode: extract_llvm_opcode(&line),
                source,
                inlined_at,
            };
            out.push((line, site));
        }
    }
    out
}

fn strip_param_attrs(arg: &str) -> (String, String) {
    let trimmed = arg.trim();
    let drop_words = [
        "noundef",
        "nonnull",
        "readonly",
        "writeonly",
        "nocapture",
        "noalias",
        "signext",
        "zeroext",
        "immarg",
        "returned",
        "readnone",
    ];
    if let Some(itp_pos) = trimmed.find("inttoptr") {
        let prefix = trimmed[..itp_pos].trim();
        let expr_part = trimmed[itp_pos..].trim().to_string();
        let ty_toks: Vec<&str> = prefix
            .split_whitespace()
            .filter(|tk| !drop_words.iter().any(|w| *w == *tk))
            .collect();
        return (ty_toks.join(" "), expr_part);
    }
    let mut kept: Vec<String> = Vec::new();
    let raw_toks: Vec<&str> = arg.split_whitespace().collect();
    let mut idx = 0usize;
    while idx < raw_toks.len() {
        let tk = raw_toks[idx];
        if drop_words.iter().any(|w| *w == tk) {
            idx += 1;
            continue;
        }
        if tk == "align" || tk == "dereferenceable" || tk == "dereferenceable_or_null" {
            idx += 2;
            continue;
        }
        if tk.starts_with("align(")
            || tk.starts_with("dereferenceable(")
            || tk.starts_with("dereferenceable_or_null(")
        {
            idx += 1;
            continue;
        }
        kept.push(tk.to_string());
        idx += 1;
    }
    if kept.is_empty() {
        return (String::new(), String::new());
    }
    let val = kept[kept.len() - 1].clone();
    let ty = kept[..kept.len() - 1].join(" ");
    (ty, val)
}

fn split_top_commas(arg_str: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in arg_str.chars() {
        if ch == '(' || ch == '<' || ch == '[' {
            depth += 1;
            cur.push(ch);
        } else if ch == ')' || ch == '>' || ch == ']' {
            depth -= 1;
            cur.push(ch);
        } else if ch == ',' && depth == 0 {
            let p = cur.trim().to_string();
            if !p.is_empty() {
                parts.push(p);
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let tail = cur.trim().to_string();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn parse_call_args(arg_str: &str) -> Vec<(String, String)> {
    split_top_commas(arg_str)
        .into_iter()
        .map(|p| strip_param_attrs(&p))
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

fn parse_llvm_sym_tok(tok: &str, contract: &KernelContract, uses: &mut Vec<String>) -> SymExpr {
    let t = tok.trim();
    if let Ok(v) = t.parse::<i64>() {
        return SymExpr::Const(v);
    }
    if let Ok(v) = t.parse::<u64>() {
        return SymExpr::Const(v as i64);
    }
    if t == "true" {
        return SymExpr::Const(1);
    }
    if t == "false" || t == "null" || t == "zeroinitializer" {
        return SymExpr::Const(0);
    }
    if t.starts_with('%') {
        if !uses.contains(&t.to_string()) {
            uses.push(t.to_string());
        }
        return SymExpr::Var(t.to_string());
    }
    if contract.dims.contains_key(t) {
        return SymExpr::Var(t.to_string());
    }
    SymExpr::Var(t.to_string())
}

fn extract_call_target_and_args(stmt: &str) -> Option<(String, String)> {
    let call_idx = stmt.find("call ")?;
    let after_call = &stmt[call_idx + 5..];
    if let Some(bc_pos) = after_call.find("bitcast") {
        let bc_slice = &after_call[bc_pos..];
        let at_pos = bc_slice.find('@')?;
        let after_at = &bc_slice[at_pos + 1..];
        let name_end = after_at.find(|c: char| c.is_ascii_whitespace() || c == ')')?;
        let fn_name = after_at[..name_end].to_string();
        let close_bc = after_at.find(')')?;
        let after_bc = after_at[close_bc + 1..].trim();
        let open_args = after_bc.find('(')?;
        let close_args = after_bc.rfind(')')?;
        if close_args >= open_args {
            return Some((fn_name, after_bc[open_args + 1..close_args].to_string()));
        }
    }
    let at_pos = after_call.find('@')?;
    let after_at = &after_call[at_pos + 1..];
    let open_p = after_at.find('(')?;
    let fn_name = after_at[..open_p].trim().to_string();
    let close_p = after_at.rfind(')')?;
    if close_p >= open_p {
        return Some((fn_name, after_at[open_p + 1..close_p].to_string()));
    }
    None
}

fn resolve_llvm_ptr_arg(
    ty_s: &str,
    val_s: &str,
    ptr_env: &BTreeMap<String, PtrInfo>,
    contract: &KernelContract,
    uses: &mut Vec<String>,
) -> Result<PtrInfo, String> {
    let v = val_s.trim();
    let arg_space = extract_addrspace(ty_s, 1)?;
    if let Some(existing) = ptr_env.get(v) {
        if v.starts_with('%') && !uses.contains(&v.to_string()) {
            uses.push(v.to_string());
        }
        return Ok(existing.clone());
    }
    let unresolved = || format!("Unresolved LLVM pointer argument '{ty_s} {v}'");
    let (ty, byte_offset) = if v == "null" || v == "zeroinitializer" {
        (ty_s, SymExpr::Const(0))
    } else {
        let inner = v
            .strip_prefix("inttoptr")
            .and_then(|s| s.trim().strip_prefix('('))
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(unresolved)?;
        let (left, dest) = inner.split_once(" to ").ok_or_else(unresolved)?;
        let src = left.split_whitespace().last().ok_or_else(unresolved)?;
        (dest, parse_llvm_sym_tok(src, contract, uses))
    };
    let space = addrspace_name(extract_addrspace(ty, arg_space)?)?.to_string();
    Ok(PtrInfo {
        buffer: format!("{}_raw", space),
        space,
        byte_offset,
        byte_len: None,
        elem_bytes: llvm_pointee_bytes(ty)?,
    })
}

pub(crate) fn lower_divmod(
    insts: &mut Vec<CfgInst>,
    site: String,
    uses: &[String],
    ty: AbiIntType,
    lhs: SymExpr,
    rhs: SymExpr,
    remainder: bool,
) -> SymExpr {
    let cast = if ty.signed {
        SymExpr::sign_ext
    } else {
        SymExpr::trunc_bits
    };
    let lhs = cast(lhs, ty.bits);
    let rhs = cast(rhs, ty.bits);
    if !matches!(rhs, SymExpr::Const(d) if d != 0) {
        insts.push(CfgInst::CastCheck {
            site: site.clone(),
            expr: rhs.clone(),
            bits: 0,
            signed: ty.signed,
            inst_guard: BoolExpr::Lit(true),
            uses: uses.to_vec(),
        });
    }
    if rhs == SymExpr::Const(0) {
        return SymExpr::UnknownVal(format!("Zero divisor at {site}"));
    }
    if ty.signed {
        if !matches!(rhs, SymExpr::Const(d) if d != -1) {
            insts.push(CfgInst::CastCheck {
                site: site.clone(),
                expr: SymExpr::sub(SymExpr::Const(0), lhs.clone()),
                bits: ty.bits,
                signed: true,
                inst_guard: BoolExpr::cmp(CmpOp::Eq, rhs.clone(), SymExpr::Const(-1)),
                uses: uses.to_vec(),
            });
            if lhs == SymExpr::Const(ty.min_i128() as i64) && rhs == SymExpr::Const(-1) {
                return SymExpr::UnknownVal(format!("Signed division overflow at {site}"));
            }
        }
        return SymExpr::trunc_divmod(lhs, rhs, remainder);
    }
    match rhs {
        SymExpr::Const(1) if remainder => SymExpr::Const(0),
        SymExpr::Const(1) => lhs,
        SymExpr::Const(d) if remainder => SymExpr::Mod(Box::new(lhs), d),
        SymExpr::Const(d) => SymExpr::FloorDiv(Box::new(lhs), d),
        _ if remainder => SymExpr::SymMod(Box::new(lhs), Box::new(rhs)),
        _ => SymExpr::SymDiv(Box::new(lhs), Box::new(rhs)),
    }
}

pub fn parse_llvm_to_cfg(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    let line_pairs = strip_llvm_lines(text);
    let (lines, line_sites): (Vec<String>, Vec<IrSiteRecord>) = line_pairs.into_iter().unzip();
    let mut kernel_name = contract.kernel_name.clone();

    let mut ptr_env: BTreeMap<String, PtrInfo> = BTreeMap::new();
    let mut struct_ptr_bases: BTreeMap<String, String> = BTreeMap::new();
    let mut struct_field_geps: BTreeMap<String, (String, usize, Option<usize>)> = BTreeMap::new();
    let mut entry_inits: Vec<CfgInst> = Vec::new();

    let mut priority_dims = Vec::new();
    for d in &contract.dim_order {
        if d != &contract.block_dim_expr {
            priority_dims.push(d.clone());
        }
    }
    for d in &contract.dim_order {
        if d == &contract.block_dim_expr {
            priority_dims.push(d.clone());
        }
    }

    let mut unbound_scalar_dims = priority_dims.clone();
    let mut sig_arg_count = 0usize;
    let mut abi_bindings: Vec<AbiParamBinding> = Vec::new();

    for ln in &lines {
        if ln.starts_with("define ") {
            if let Some(at_pos) = ln.find('@') {
                let after_at = &ln[at_pos + 1..];
                if let Some(open_p) = after_at.find('(') {
                    kernel_name = after_at[..open_p].trim().to_string();
                    if let Some(close_p) = after_at.rfind(')') {
                        let sig_args = parse_call_args(&after_at[open_p + 1..close_p]);
                        sig_arg_count = sig_args.len();
                        let has_explicit_gm_as = sig_args
                            .iter()
                            .any(|(ty_s, _)| extract_addrspace(ty_s, -1) == Ok(1));
                        let mut used_tensors = BTreeSet::new();
                        let mut used_dims = BTreeSet::new();
                        let mut used_scalars = BTreeSet::new();
                        for (ty_s, val_s) in &sig_args {
                            let clean = val_s.trim_start_matches('%');
                            let is_ptr = ty_s.contains("ptr") || ty_s.contains('*');
                            if is_ptr && contract.tensors.contains_key(clean) {
                                used_tensors.insert(clean.to_string());
                            } else if !is_ptr && contract.dims.contains_key(clean) {
                                used_dims.insert(clean.to_string());
                            } else if !is_ptr && contract.scalar_bindings.contains_key(clean) {
                                used_scalars.insert(clean.to_string());
                            }
                        }
                        let rem_tensors: Vec<String> = contract
                            .tensor_order
                            .iter()
                            .filter(|t| {
                                !used_tensors.contains(*t)
                                    && contract.tensors[*t].param_index.is_none()
                            })
                            .cloned()
                            .collect();
                        let rem_dims: Vec<String> = priority_dims
                            .iter()
                            .filter(|d| !used_dims.contains(*d))
                            .cloned()
                            .collect();
                        let rem_scalars: Vec<String> = contract
                            .scalar_order
                            .iter()
                            .filter(|s| {
                                !used_scalars.contains(*s) && !s.contains('.') && !s.contains('+')
                            })
                            .cloned()
                            .collect();
                        let mut t_idx = 0usize;
                        let mut d_idx = 0usize;
                        let mut s_idx = 0usize;

                        for (arg_idx, (ty_s, val_s)) in sig_args.iter().enumerate() {
                            let clean = val_s.trim_start_matches('%');
                            let is_ptr = ty_s.contains("ptr") || ty_s.contains('*');
                            let explicit_as = extract_addrspace(ty_s, -1)?;
                            let explicit_ptr = contract
                                .tensors
                                .values()
                                .any(|tb| tb.param_index == Some(arg_idx));
                            let is_unqualified_extra_ptr = is_ptr
                                && !explicit_ptr
                                && explicit_as == -1
                                && !contract.tensors.contains_key(clean)
                                && (has_explicit_gm_as || t_idx >= rem_tensors.len());
                            let is_struct_ptr = is_ptr
                                && !explicit_ptr
                                && (ty_s.contains("%struct.")
                                    || (clean.contains("tiling")
                                        && !contract.tensors.contains_key(clean))
                                    || is_unqualified_extra_ptr);
                            if is_struct_ptr {
                                struct_ptr_bases.insert(val_s.clone(), clean.to_string());
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: 8,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "struct_ptr".to_string(),
                                    contract_target: clean.to_string(),
                                    access: None,
                                    binding_source: "struct_base".to_string(),
                                });
                                continue;
                            }
                            if is_ptr {
                                let as_id = extract_addrspace(ty_s, 1)?;
                                let space = addrspace_name(as_id)?.to_string();
                                if space == "gm" {
                                    let explicit_t = contract
                                        .tensor_order
                                        .iter()
                                        .find(|tn| {
                                            contract
                                                .tensors
                                                .get(*tn)
                                                .is_some_and(|tb| tb.param_index == Some(arg_idx))
                                        })
                                        .cloned();
                                    let (t_name, b_src) = if let Some(exp_tn) = explicit_t {
                                        (exp_tn, "explicit_index")
                                    } else if contract
                                        .tensors
                                        .get(clean)
                                        .is_some_and(|tb| tb.param_index.is_none())
                                    {
                                        (clean.to_string(), "name_match")
                                    } else if t_idx < rem_tensors.len() {
                                        let chosen = rem_tensors[t_idx].clone();
                                        t_idx += 1;
                                        (chosen, "positional_order")
                                    } else {
                                        (clean.to_string(), "unbound")
                                    };
                                    if contract.abi_mode == Some(AbiBindingMode::StrictExplicit)
                                        && b_src == "positional_order"
                                    {
                                        entry_inits.push(CfgInst::UnsupportedEffect {
                                            reason: format!(
                                                "Strict explicit ABI mode rejects positional tensor binding for '{}'",
                                                val_s
                                            ),
                                        });
                                    }
                                    let (eb, acc_opt) = match contract.tensors.get(&t_name) {
                                        Some(tb) => (tb.elem_bytes, Some(tb.access.clone())),
                                        None => (llvm_pointee_bytes(ty_s)?, None),
                                    };
                                    abi_bindings.push(AbiParamBinding {
                                        param_index: arg_idx,
                                        param_symbol: val_s.clone(),
                                        byte_offset: 0,
                                        byte_width: 8,
                                        ir_type: ty_s.clone(),
                                        binding_kind: "tensor_ptr".to_string(),
                                        contract_target: t_name.clone(),
                                        access: acc_opt,
                                        binding_source: b_src.to_string(),
                                    });
                                    let pi = PtrInfo {
                                        space,
                                        buffer: t_name,
                                        byte_offset: SymExpr::Const(0),
                                        byte_len: None,
                                        elem_bytes: eb,
                                    };
                                    ptr_env.insert(val_s.clone(), pi.clone());
                                    entry_inits.push(CfgInst::AssignPtr {
                                        dst: val_s.clone(),
                                        ptr: pi,
                                        uses: Vec::new(),
                                    });
                                } else {
                                    let eb = llvm_pointee_bytes(ty_s)?;
                                    let buf_nm = format!("{}_arg_{}", space, clean);
                                    abi_bindings.push(AbiParamBinding {
                                        param_index: arg_idx,
                                        param_symbol: val_s.clone(),
                                        byte_offset: 0,
                                        byte_width: 8,
                                        ir_type: ty_s.clone(),
                                        binding_kind: "sram_ptr".to_string(),
                                        contract_target: buf_nm.clone(),
                                        access: None,
                                        binding_source: "addrspace".to_string(),
                                    });
                                    let pi = PtrInfo {
                                        space: space.clone(),
                                        buffer: buf_nm,
                                        byte_offset: SymExpr::Const(0),
                                        byte_len: None,
                                        elem_bytes: eb,
                                    };
                                    ptr_env.insert(val_s.clone(), pi.clone());
                                    entry_inits.push(CfgInst::AssignPtr {
                                        dst: val_s.clone(),
                                        ptr: pi,
                                        uses: Vec::new(),
                                    });
                                }
                            } else if contract.dims.contains_key(clean) {
                                let d_name = clean.to_string();
                                unbound_scalar_dims.retain(|x| x != &d_name);
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: llvm_elem_bytes(ty_s)?,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "dim_scalar".to_string(),
                                    contract_target: d_name.clone(),
                                    access: None,
                                    binding_source: "name_match".to_string(),
                                });
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: SymExpr::Var(d_name),
                                    uses: Vec::new(),
                                });
                            } else if let Some(sb) = contract.scalar_bindings.get(clean) {
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: llvm_elem_bytes(ty_s)?,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "scalar_binding".to_string(),
                                    contract_target: clean.to_string(),
                                    access: None,
                                    binding_source: "name_match".to_string(),
                                });
                                let bound_e = match kverify_ir::expr::parse_contract_expr(&sb.expr)
                                {
                                    Ok(SymExpr::Const(c)) => SymExpr::Const(c),
                                    _ => SymExpr::Var(clean.to_string()),
                                };
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: bound_e,
                                    uses: Vec::new(),
                                });
                            } else if d_idx < rem_dims.len() {
                                let chosen = rem_dims[d_idx].clone();
                                d_idx += 1;
                                unbound_scalar_dims.retain(|x| x != &chosen);
                                if contract.abi_mode == Some(AbiBindingMode::StrictExplicit) {
                                    entry_inits.push(CfgInst::UnsupportedEffect {
                                        reason: format!(
                                            "Strict explicit ABI mode rejects positional scalar binding for '{}'",
                                            val_s
                                        ),
                                    });
                                }
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: llvm_elem_bytes(ty_s)?,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "dim_scalar".to_string(),
                                    contract_target: chosen.clone(),
                                    access: None,
                                    binding_source: "positional_order".to_string(),
                                });
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: SymExpr::Var(chosen),
                                    uses: Vec::new(),
                                });
                            } else if s_idx < rem_scalars.len() {
                                let sc = rem_scalars[s_idx].clone();
                                s_idx += 1;
                                if contract.abi_mode == Some(AbiBindingMode::StrictExplicit) {
                                    entry_inits.push(CfgInst::UnsupportedEffect {
                                        reason: format!(
                                            "Strict explicit ABI mode rejects positional scalar binding for '{}'",
                                            val_s
                                        ),
                                    });
                                }
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: llvm_elem_bytes(ty_s)?,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "scalar_binding".to_string(),
                                    contract_target: sc.clone(),
                                    access: None,
                                    binding_source: "positional_order".to_string(),
                                });
                                let bound_e =
                                    match contract.scalar_bindings.get(&sc).and_then(|sb| {
                                        kverify_ir::expr::parse_contract_expr(&sb.expr).ok()
                                    }) {
                                        Some(SymExpr::Const(c)) => SymExpr::Const(c),
                                        _ => SymExpr::Var(sc),
                                    };
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: bound_e,
                                    uses: Vec::new(),
                                });
                            } else {
                                abi_bindings.push(AbiParamBinding {
                                    param_index: arg_idx,
                                    param_symbol: val_s.clone(),
                                    byte_offset: 0,
                                    byte_width: llvm_elem_bytes(ty_s)?,
                                    ir_type: ty_s.clone(),
                                    binding_kind: "unbound_scalar".to_string(),
                                    contract_target: String::new(),
                                    access: None,
                                    binding_source: "unbound".to_string(),
                                });
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: SymExpr::UnknownVal(format!(
                                        "Unbound LLVM scalar parameter '{}'",
                                        val_s
                                    )),
                                    uses: Vec::new(),
                                });
                            }
                        }
                    }
                }
            }
            break;
        }
    }

    let mut raw_blocks: Vec<(String, Vec<(String, IrSiteRecord)>)> = Vec::new();
    let mut cur_lbl = "entry".to_string();
    let mut cur_stmts: Vec<(String, IrSiteRecord)> = Vec::new();
    let mut in_body = false;

    for (ln, site) in lines.iter().zip(&line_sites) {
        if ln.starts_with("define ") {
            in_body = true;
            if let Some(open_b) = ln.find('{') {
                let first_lbl_probe = ln[..open_b].trim();
                if first_lbl_probe.contains(" %0") {
                    cur_lbl = format!("{}", sig_arg_count);
                }
            }
            continue;
        }
        if !in_body {
            continue;
        }
        for (offset, _) in ln.match_indices("addrspace(") {
            extract_addrspace(&ln[offset..], 0)?;
        }
        if ln == "}" {
            if !cur_stmts.is_empty() || raw_blocks.is_empty() {
                raw_blocks.push((cur_lbl.clone(), cur_stmts));
            }
            break;
        }
        if ln.ends_with(':') && !ln.contains(' ') {
            if !cur_stmts.is_empty() {
                raw_blocks.push((cur_lbl, cur_stmts));
                cur_stmts = Vec::new();
            }
            cur_lbl = ln[..ln.len() - 1].to_string();
        } else {
            cur_stmts.push((ln.clone(), site.clone()));
        }
    }

    let mut label_to_id: BTreeMap<String, BlockId> = BTreeMap::new();
    label_to_id.insert("entry".to_string(), 0);
    label_to_id.insert("%entry".to_string(), 0);
    for (idx, (lbl, _)) in raw_blocks.iter().enumerate() {
        label_to_id.insert(lbl.clone(), idx);
        label_to_id.insert(format!("%{}", lbl), idx);
    }

    let n_bbs = raw_blocks.len();
    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(n_bbs);
    for (idx, (lbl, _)) in raw_blocks.iter().enumerate() {
        blocks.push(BasicBlock {
            id: idx,
            label: lbl.clone(),
            phis: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return,
            preds: Vec::new(),
            succs: Vec::new(),
        });
    }

    for (idx, (_, stmts)) in raw_blocks.iter().enumerate() {
        if let Some((last, _)) = stmts.last() {
            if last.starts_with("br label ") {
                let tgt_str = last["br label ".len()..].trim().trim_start_matches('%');
                let tid = *label_to_id
                    .get(tgt_str)
                    .ok_or_else(|| format!("Unknown LLVM branch target '{tgt_str}'"))?;
                blocks[idx].term = Terminator::Jump(tid);
            } else if last.starts_with("br i1 ") {
                let parts = split_top_commas(&last["br i1 ".len()..]);
                if parts.len() >= 3 {
                    let cond_tok = parts[0].trim().to_string();
                    let t_str = parts[1]
                        .trim()
                        .trim_start_matches("label")
                        .trim()
                        .trim_start_matches('%');
                    let f_str = parts[2]
                        .trim()
                        .trim_start_matches("label")
                        .trim()
                        .trim_start_matches('%');
                    let tid = *label_to_id
                        .get(t_str)
                        .ok_or_else(|| format!("Unknown LLVM branch target '{t_str}'"))?;
                    let fid = *label_to_id
                        .get(f_str)
                        .ok_or_else(|| format!("Unknown LLVM branch target '{f_str}'"))?;
                    let (creg, cexpr) = if cond_tok == "true" {
                        (None, BoolExpr::Lit(true))
                    } else if cond_tok == "false" {
                        (None, BoolExpr::Lit(false))
                    } else {
                        (Some(cond_tok.clone()), BoolExpr::Var(cond_tok))
                    };
                    blocks[idx].term = Terminator::Branch {
                        cond_reg: creg,
                        cond_expr: cexpr,
                        then_bb: tid,
                        else_bb: fid,
                    };
                }
            }
        }
    }

    let mut succs = vec![Vec::new(); n_bbs];
    let mut preds = vec![Vec::new(); n_bbs];
    for b in &blocks {
        for dst in b.term.successors() {
            if dst < n_bbs {
                succs[b.id].push(dst);
                if !preds[dst].contains(&b.id) {
                    preds[dst].push(b.id);
                }
            }
        }
    }
    let dom = compute_dominators_from_adj(n_bbs, 0, &succs, &preds);

    for (idx, (_, stmts)) in raw_blocks.iter().enumerate() {
        for (ln, _) in stmts {
            if let Some(eq_pos) = ln.find('=') {
                let lhs = ln[..eq_pos].trim();
                let rhs = ln[eq_pos + 1..].trim();
                if rhs.starts_with("phi ") {
                    let mut incoming: Vec<(BlockId, String)> = Vec::new();
                    let mut scan = rhs;
                    while let Some(open_b) = scan.find('[') {
                        let after_open = &scan[open_b + 1..];
                        let close_b = match after_open.find(']') {
                            Some(c) => c,
                            None => break,
                        };
                        let pair_str = &after_open[..close_b];
                        if let Some(comma) = pair_str.find(',') {
                            let val_tok = pair_str[..comma].trim().to_string();
                            let lbl_tok = pair_str[comma + 1..].trim().trim_start_matches('%');
                            let pred_id = *label_to_id.get(lbl_tok).ok_or_else(|| {
                                format!("Unknown LLVM phi predecessor '{lbl_tok}'")
                            })?;
                            incoming.push((pred_id, val_tok));
                        }
                        scan = &after_open[close_b + 1..];
                    }
                    blocks[idx].phis.push(PhiNode {
                        dst: lhs.to_string(),
                        incoming,
                    });
                }
            }
        }
    }

    let mut dcci_out: Vec<bool> = vec![false; n_bbs];
    let mut units_used: BTreeSet<String> = BTreeSet::new();
    let mut loc_table = IrLocationTable::empty();
    let mut op_counter = 0usize;

    for &bb in &dom.rpo {
        let mut dcci_active = match dom.idom[bb] {
            Some(p) if p != bb => dcci_out[p],
            _ => false,
        };
        let mut bb_insts: Vec<CfgInst> = if bb == 0 {
            entry_inits.clone()
        } else {
            Vec::new()
        };

        for phi in &blocks[bb].phis {
            for (_, inc_r) in &phi.incoming {
                if let Some(p_inc) = ptr_env.get(inc_r) {
                    ptr_env.insert(
                        phi.dst.clone(),
                        PtrInfo {
                            space: p_inc.space.clone(),
                            buffer: p_inc.buffer.clone(),
                            byte_offset: SymExpr::Var(phi.dst.clone()),
                            byte_len: p_inc.byte_len.clone(),
                            elem_bytes: p_inc.elem_bytes,
                        },
                    );
                    break;
                }
            }
        }

        let mut stamped_inst_len = bb_insts.len();
        let mut active_site: Option<IrSiteRecord> = None;

        for (ln, site) in &raw_blocks[bb].1 {
            if let Some(ref prev_site) = active_site {
                loc_table.register_insts(&bb_insts[stamped_inst_len..], prev_site);
            }
            stamped_inst_len = bb_insts.len();
            active_site = Some(site.clone());
            if ln.starts_with("ret ")
                || ln == "ret void"
                || ln == "unreachable"
                || ln.starts_with("br ")
            {
                continue;
            }

            if let Some(eq_pos) = ln.find('=') {
                let lhs = ln[..eq_pos].trim().to_string();
                let rhs = ln[eq_pos + 1..].trim();

                if rhs.starts_with("phi ") {
                    continue;
                }

                if rhs.starts_with("fadd ")
                    || rhs.starts_with("fsub ")
                    || rhs.starts_with("fmul ")
                    || rhs.starts_with("fdiv ")
                    || rhs.starts_with("fneg ")
                    || rhs.starts_with("fpext ")
                    || rhs.starts_with("fptrunc ")
                    || rhs.starts_with("sitofp ")
                    || rhs.starts_with("uitofp ")
                    || rhs.starts_with("fptosi ")
                    || rhs.starts_with("fptoui ")
                {
                    let mut uses = Vec::new();
                    for tk in rhs.split(|c: char| c.is_ascii_whitespace() || c == ',') {
                        if tk.starts_with('%') {
                            uses.push(tk.to_string());
                        }
                    }
                    let mnem_l = rhs.split_whitespace().next().map_or("fp", |v| v);
                    if matches!(mnem_l, "fpext" | "fptrunc") {
                        let parts = rhs.split_whitespace().collect::<Vec<_>>();
                        let op = match parts.as_slice() {
                            ["fpext", "half", _, "to", "float"] => "ext_f16",
                            ["fpext", "bfloat", _, "to", "float"] => "ext_bf16",
                            ["fptrunc", "float", _, "to", "half"] => "cvt_f16",
                            ["fptrunc", "float", _, "to", "bfloat"] => "cvt_bf16",
                            _ => "unknown_conversion",
                        };
                        if let Some(v) = parts.get(2).filter(|v| v.starts_with('%')) {
                            bb_insts.push(CfgInst::AssignVal {
                                dst: lhs,
                                val: ValueExpr::Var((*v).into()).unary(op),
                                uses,
                            });
                            continue;
                        }
                    }
                    if !rhs.split_whitespace().any(|t| t == "float") {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unsupported precision {rhs}"),
                        });
                        continue;
                    }
                    if matches!(mnem_l, "fadd" | "fsub" | "fmul" | "fdiv") {
                        let c_parts = split_top_commas(rhs);
                        if c_parts.len() != 2 {
                            return Err(format!("Malformed floating binary instruction '{rhs}'"));
                        }
                        let head_toks: Vec<&str> = c_parts[0].split_whitespace().collect();
                        let Some(ty_pos) = head_toks.iter().rposition(|t| *t == "float") else {
                            return Err(format!(
                                "Missing float type token in binary instruction '{rhs}'"
                            ));
                        };
                        if ty_pos + 1 >= head_toks.len() {
                            return Err(format!(
                                "Missing left floating operand in instruction '{rhs}'"
                            ));
                        }
                        let a_tok = head_toks[ty_pos + 1].trim();
                        let b_tok = c_parts[1].trim();
                        let valid_fp_tok = |tok: &str| {
                            tok.starts_with('%')
                                || tok.starts_with("0x")
                                || tok.starts_with("-0x")
                                || tok.parse::<f64>().is_ok()
                        };
                        if a_tok.is_empty()
                            || b_tok.is_empty()
                            || !valid_fp_tok(a_tok)
                            || !valid_fp_tok(b_tok)
                        {
                            return Err(format!(
                                "Invalid floating binary operand in instruction '{rhs}'"
                            ));
                        }
                        let av = if a_tok.starts_with('%') {
                            ValueExpr::Var(a_tok.to_string())
                        } else {
                            ValueExpr::F32(a_tok.to_string())
                        };
                        let bv = if b_tok.starts_with('%') {
                            ValueExpr::Var(b_tok.to_string())
                        } else {
                            ValueExpr::F32(b_tok.to_string())
                        };
                        let op_tag = match mnem_l {
                            "fadd" => "add",
                            "fsub" => "sub",
                            "fmul" => "mul",
                            _ => "div",
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::Binary {
                                op: op_tag.to_string(),
                                lhs: Box::new(av),
                                rhs: Box::new(bv),
                                commutative: op_tag == "add" || op_tag == "mul",
                            },
                            uses,
                        });
                        continue;
                    } else if mnem_l == "fneg" {
                        let toks: Vec<&str> = rhs.split_whitespace().collect();
                        let Some(ty_pos) = toks.iter().rposition(|t| *t == "float") else {
                            return Err(format!(
                                "Missing float type token in fneg instruction '{rhs}'"
                            ));
                        };
                        if ty_pos + 1 >= toks.len() {
                            return Err(format!(
                                "Missing floating operand in fneg instruction '{rhs}'"
                            ));
                        }
                        let a_tok = toks[ty_pos + 1].trim();
                        let valid_a = a_tok.starts_with('%')
                            || a_tok.starts_with("0x")
                            || a_tok.starts_with("-0x")
                            || a_tok.parse::<f64>().is_ok();
                        if a_tok.is_empty() || !valid_a {
                            return Err(format!(
                                "Invalid floating operand in fneg instruction '{rhs}'"
                            ));
                        }
                        let av = if a_tok.starts_with('%') {
                            ValueExpr::Var(a_tok.to_string())
                        } else {
                            ValueExpr::F32(a_tok.to_string())
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::Unary {
                                op: "neg".to_string(),
                                arg: Box::new(av),
                            },
                            uses,
                        });
                        continue;
                    } else if mnem_l == "sitofp" || mnem_l == "uitofp" {
                        if let Some(to_pos) = rhs.find(" to ") {
                            let parts = rhs[..to_pos].split_whitespace().collect::<Vec<_>>();
                            let [_, ty, src_tok] = parts.as_slice() else {
                                return Err(format!("Unsupported integer conversion {rhs}"));
                            };
                            let bits = ty
                                .strip_prefix('i')
                                .and_then(|x| x.parse::<u32>().ok())
                                .filter(|b| matches!(b, 1 | 8 | 16 | 32 | 64))
                                .ok_or_else(|| format!("Invalid source type {ty}"))?;
                            let se = parse_llvm_sym_tok(src_tok, contract, &mut uses);
                            bb_insts.push(CfgInst::AssignVal {
                                dst: lhs,
                                val: ValueExpr::int_to_f32(se, bits, mnem_l == "sitofp"),
                                uses,
                            });
                            continue;
                        }
                    }
                    bb_insts.push(CfgInst::OpaqueCompute {
                        dst: Some(lhs),
                        mnemonic: mnem_l.to_string(),
                        uses,
                    });
                    continue;
                }

                if rhs.starts_with("inttoptr ")
                    || rhs.starts_with("bitcast ")
                    || rhs.starts_with("addrspacecast ")
                {
                    if let Some(to_pos) = rhs.find(" to ") {
                        let left_part = rhs[..to_pos].trim();
                        let dst_ty = rhs[to_pos + 4..].trim();
                        if let Some(src_tok) = left_part.split_whitespace().last() {
                            if let Some(base_name) = struct_ptr_bases.get(src_tok).cloned() {
                                struct_ptr_bases.insert(lhs, base_name);
                                continue;
                            }
                            let as_id = extract_addrspace(dst_ty, 2)?;
                            let space = addrspace_name(as_id)?.to_string();
                            if let Some(sp) = ptr_env.get(src_tok).cloned() {
                                let np = PtrInfo {
                                    space,
                                    buffer: sp.buffer,
                                    byte_offset: sp.byte_offset,
                                    byte_len: sp.byte_len,
                                    elem_bytes: sp.elem_bytes,
                                };
                                ptr_env.insert(lhs.clone(), np.clone());
                                bb_insts.push(CfgInst::AssignPtr {
                                    dst: lhs,
                                    ptr: np,
                                    uses: vec![src_tok.to_string()],
                                });
                            } else {
                                let mut uses = Vec::new();
                                let off_e = parse_llvm_sym_tok(src_tok, contract, &mut uses);
                                let np = PtrInfo {
                                    space: space.clone(),
                                    buffer: format!("{}_raw", space),
                                    byte_offset: off_e,
                                    byte_len: None,
                                    elem_bytes: llvm_pointee_bytes(dst_ty)?,
                                };
                                ptr_env.insert(lhs.clone(), np.clone());
                                bb_insts.push(CfgInst::AssignPtr {
                                    dst: lhs,
                                    ptr: np,
                                    uses,
                                });
                            }
                        }
                    }
                    continue;
                }

                if rhs.starts_with("getelementptr") {
                    let g_parts = split_top_commas(rhs);
                    if g_parts.len() >= 3 {
                        let first_seg = g_parts[0]
                            .trim_start_matches("getelementptr")
                            .trim()
                            .trim_start_matches("inbounds")
                            .trim()
                            .trim_start_matches("nuw")
                            .trim_start_matches("nusw")
                            .trim();
                        let base_tok = g_parts[1]
                            .split_whitespace()
                            .last()
                            .map_or("", |v| v)
                            .trim();
                        if struct_ptr_bases.contains_key(base_tok)
                            || first_seg.starts_with("%struct.")
                        {
                            let base_name = struct_ptr_bases.get(base_tok).cloned().map_or_else(
                                || base_tok.trim_start_matches('%').to_string(),
                                |v| v,
                            );
                            let raw_idx = g_parts[g_parts.len() - 1]
                                .split_whitespace()
                                .last()
                                .and_then(|idx| idx.parse::<usize>().ok())
                                .ok_or_else(|| {
                                    format!("Invalid LLVM structure field index in '{ln}'")
                                })?;
                            let (field_idx, byte_off) = if first_seg == "i8" {
                                (raw_idx / 8, Some(raw_idx))
                            } else {
                                (raw_idx, None)
                            };
                            struct_field_geps.insert(lhs, (base_name, field_idx, byte_off));
                            continue;
                        }
                        let eb = llvm_elem_bytes(first_seg)?;
                        let idx_tok = g_parts[2]
                            .split_whitespace()
                            .last()
                            .ok_or_else(|| format!("Missing LLVM GEP index in '{ln}'"))?;
                        let mut uses = Vec::new();
                        if base_tok.starts_with('%') {
                            uses.push(base_tok.to_string());
                        }
                        let idx_e = parse_llvm_sym_tok(idx_tok, contract, &mut uses);
                        let base_p = ptr_env
                            .get(base_tok)
                            .cloned()
                            .ok_or_else(|| format!("Unresolved LLVM GEP base '{base_tok}'"))?;
                        let np = PtrInfo {
                            space: base_p.space,
                            buffer: base_p.buffer,
                            byte_offset: SymExpr::add(
                                base_p.byte_offset,
                                SymExpr::mul(idx_e, SymExpr::Const(eb)),
                            ),
                            byte_len: base_p.byte_len,
                            elem_bytes: eb,
                        };
                        ptr_env.insert(lhs.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst: lhs,
                            ptr: np,
                            uses,
                        });
                    }
                    continue;
                }

                if rhs.starts_with("sext ") || rhs.starts_with("zext ") || rhs.starts_with("trunc ")
                {
                    let is_trunc = rhs.starts_with("trunc ");
                    let signed = rhs.starts_with("sext ");
                    if let Some(to_pos) = rhs.find(" to ") {
                        let left_toks: Vec<&str> = rhs[..to_pos].split_whitespace().collect();
                        let dst_ty = rhs[to_pos + 4..].trim();
                        if left_toks.len() >= 3 {
                            let src_ty = left_toks[left_toks.len() - 2];
                            let src_tok = left_toks[left_toks.len() - 1];
                            let check_ty = if is_trunc { dst_ty } else { src_ty };
                            let bits = match check_ty.trim_start_matches('i').parse::<u32>() {
                                Ok(v) if (1..=64).contains(&v) => v,
                                _ => {
                                    bb_insts.push(CfgInst::UnsupportedEffect {
                                        reason: format!(
                                            "Unrecognized LLVM integer cast type '{}' in '{}'",
                                            check_ty, ln
                                        ),
                                    });
                                    continue;
                                }
                            };
                            let mut uses = Vec::new();
                            let se = parse_llvm_sym_tok(src_tok, contract, &mut uses);
                            let tag = if is_trunc {
                                "trunc"
                            } else if signed {
                                "sext"
                            } else {
                                "zext"
                            };
                            bb_insts.push(CfgInst::CastCheck {
                                site: format!("llvm:{}:{}", tag, lhs),
                                expr: se.clone(),
                                bits,
                                signed: if is_trunc { false } else { signed },
                                inst_guard: BoolExpr::Lit(true),
                                uses: uses.clone(),
                            });
                            let cast_expr = if is_trunc {
                                SymExpr::trunc_bits(se, bits)
                            } else if signed {
                                SymExpr::sign_ext(se, bits)
                            } else {
                                SymExpr::zero_ext(se, bits)
                            };
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr: cast_expr,
                                uses,
                            });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("select ") {
                    let s_parts = split_top_commas(&rhs["select ".len()..]);
                    if s_parts.len() >= 3 {
                        let c_tok = s_parts[0].split_whitespace().last().map_or("", |v| v);
                        let t_tok = s_parts[1].split_whitespace().last().map_or("", |v| v);
                        let f_tok = s_parts[2].split_whitespace().last().map_or("", |v| v);
                        let mut uses = Vec::new();
                        if c_tok.starts_with('%') {
                            uses.push(c_tok.to_string());
                        }
                        let cond_b = BoolExpr::Var(c_tok.to_string());
                        if let (Some(tp), Some(fp)) = (ptr_env.get(t_tok), ptr_env.get(f_tok)) {
                            uses.push(t_tok.to_string());
                            uses.push(f_tok.to_string());
                            let np = PtrInfo {
                                space: tp.space.clone(),
                                buffer: tp.buffer.clone(),
                                byte_offset: SymExpr::Ite {
                                    cond: Box::new(cond_b),
                                    then_val: Box::new(tp.byte_offset.clone()),
                                    else_val: Box::new(fp.byte_offset.clone()),
                                },
                                byte_len: tp.byte_len.clone(),
                                elem_bytes: tp.elem_bytes,
                            };
                            ptr_env.insert(lhs.clone(), np.clone());
                            bb_insts.push(CfgInst::AssignPtr {
                                dst: lhs,
                                ptr: np,
                                uses,
                            });
                        } else {
                            let te = parse_llvm_sym_tok(t_tok, contract, &mut uses);
                            let fe = parse_llvm_sym_tok(f_tok, contract, &mut uses);
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr: SymExpr::Ite {
                                    cond: Box::new(cond_b),
                                    then_val: Box::new(te),
                                    else_val: Box::new(fe),
                                },
                                uses,
                            });
                        }
                    }
                    continue;
                }

                let arith_ops = [
                    "add ", "sub ", "mul ", "sdiv ", "udiv ", "srem ", "urem ", "shl ", "lshr ",
                    "ashr ", "and ", "or ", "xor ",
                ];
                if arith_ops.iter().any(|k| rhs.starts_with(k)) {
                    if let Some(comma) = rhs.find(',') {
                        let left_toks: Vec<&str> = rhs[..comma].split_whitespace().collect();
                        let b_tok = rhs[comma + 1..].trim();
                        if left_toks.len() >= 3 {
                            let op_k = left_toks[0];
                            let a_tok = left_toks[left_toks.len() - 1];
                            let mut uses = Vec::new();
                            let ea = parse_llvm_sym_tok(a_tok, contract, &mut uses);
                            let eb = parse_llvm_sym_tok(b_tok, contract, &mut uses);
                            let bits = AbiIntType::parse(left_toks[left_toks.len() - 2], ln)?.bits;
                            if left_toks.contains(&"exact") || left_toks.contains(&"disjoint") {
                                bb_insts.push(CfgInst::UnsupportedEffect {
                                    reason: format!("Unproved LLVM instruction modifier in '{ln}'"),
                                });
                            }
                            let expr = match op_k {
                                "add" => SymExpr::sign_ext(SymExpr::add(ea, eb), bits),
                                "sub" => SymExpr::sign_ext(SymExpr::sub(ea, eb), bits),
                                "mul" => SymExpr::sign_ext(SymExpr::mul(ea, eb), bits),
                                "or" => SymExpr::sign_ext(
                                    SymExpr::BitOr(Box::new(ea), Box::new(eb)),
                                    bits,
                                ),
                                "and" => SymExpr::sign_ext(
                                    SymExpr::BitAnd(Box::new(ea), Box::new(eb)),
                                    bits,
                                ),
                                "xor" => SymExpr::sign_ext(
                                    SymExpr::BitXor(Box::new(ea), Box::new(eb)),
                                    bits,
                                ),
                                "shl" => match eb {
                                    SymExpr::Const(sh) if (0..i64::from(bits)).contains(&sh) => {
                                        SymExpr::sign_ext(
                                            SymExpr::mul(ea, SymExpr::Const(1i64 << sh)),
                                            bits,
                                        )
                                    }
                                    _ => SymExpr::UnknownVal(ln.clone()),
                                },
                                "lshr" | "ashr" => {
                                    SymExpr::shift_right(ea, eb, bits, op_k == "ashr")
                                }
                                "sdiv" | "udiv" | "srem" | "urem" => lower_divmod(
                                    &mut bb_insts,
                                    format!("llvm:{op_k}:{lhs}"),
                                    &uses,
                                    AbiIntType {
                                        bits,
                                        signed: op_k.starts_with('s'),
                                    },
                                    ea,
                                    eb,
                                    op_k.ends_with("rem"),
                                ),
                                _ => SymExpr::UnknownVal(ln.clone()),
                            };
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr,
                                uses,
                            });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("icmp ") {
                    if let Some(comma) = rhs.find(',') {
                        let left_toks: Vec<&str> = rhs[..comma].split_whitespace().collect();
                        let b_tok = rhs[comma + 1..].trim();
                        if left_toks.len() >= 4 {
                            let pred_k = left_toks[1];
                            let a_tok = left_toks[left_toks.len() - 1];
                            let mut uses = Vec::new();
                            let ea = parse_llvm_sym_tok(a_tok, contract, &mut uses);
                            let eb = parse_llvm_sym_tok(b_tok, contract, &mut uses);
                            let bits = AbiIntType::parse(left_toks[left_toks.len() - 2], ln)?.bits;
                            let cast = if pred_k.starts_with('u') {
                                SymExpr::trunc_bits
                            } else {
                                SymExpr::sign_ext
                            };
                            let bexpr = BoolExpr::cmp(
                                CmpOp::from_token(pred_k)?,
                                cast(ea, bits),
                                cast(eb, bits),
                            );
                            bb_insts.push(CfgInst::AssignBool {
                                dst: lhs,
                                expr: bexpr,
                                uses,
                            });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("load ") {
                    let l_parts = split_top_commas(&rhs["load ".len()..]);
                    if l_parts.len() >= 2 {
                        let el_ty = l_parts[0].trim();
                        let p_reg = l_parts[1].split_whitespace().last().map_or("", |v| v);
                        if let Some((base_name, field_idx, byte_off)) =
                            struct_field_geps.get(p_reg).cloned()
                        {
                            let clean_lhs = lhs.trim_start_matches('%');
                            let mut cands = Vec::new();
                            if let Some(boff) = byte_off {
                                cands.push(format!("{}_byte_{}", base_name, boff));
                                let generic_off = format!("tiling_byte_{}", boff);
                                if !cands.contains(&generic_off) {
                                    cands.push(generic_off);
                                }
                            }
                            if byte_off.map_or(true, |b| b % 8 == 0) {
                                let base_dot = format!("{}.{}", base_name, field_idx);
                                if !cands.contains(&base_dot) {
                                    cands.push(base_dot);
                                }
                                let generic_dot = format!("tiling.{}", field_idx);
                                if !cands.contains(&generic_dot) {
                                    cands.push(generic_dot);
                                }
                            }
                            cands.push(clean_lhs.to_string());

                            let expr = if let Some(skey) = cands
                                .iter()
                                .find(|k| contract.scalar_bindings.contains_key(*k))
                            {
                                match kverify_ir::expr::parse_contract_expr(
                                    &contract.scalar_bindings[skey].expr,
                                ) {
                                    Ok(SymExpr::Const(c)) => SymExpr::Const(c),
                                    _ => SymExpr::Var(skey.clone()),
                                }
                            } else {
                                let dim_name = if contract.dims.contains_key(clean_lhs) {
                                    clean_lhs.to_string()
                                } else if field_idx < unbound_scalar_dims.len() {
                                    unbound_scalar_dims[field_idx].clone()
                                } else if field_idx < contract.dim_order.len() {
                                    contract.dim_order[field_idx].clone()
                                } else {
                                    clean_lhs.to_string()
                                };
                                SymExpr::Var(dim_name)
                            };
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr,
                                uses: Vec::new(),
                            });
                            continue;
                        }
                        if let Some(base_name) = struct_ptr_bases.get(p_reg).cloned() {
                            let clean_lhs = lhs.trim_start_matches('%');
                            let cands = [
                                format!("{}_byte_0", base_name),
                                "tiling_byte_0".to_string(),
                                format!("{}.0", base_name),
                                "tiling.0".to_string(),
                                clean_lhs.to_string(),
                            ];
                            let expr = if let Some(skey) = cands
                                .iter()
                                .find(|k| contract.scalar_bindings.contains_key(*k))
                            {
                                match kverify_ir::expr::parse_contract_expr(
                                    &contract.scalar_bindings[skey].expr,
                                ) {
                                    Ok(SymExpr::Const(c)) => SymExpr::Const(c),
                                    _ => SymExpr::Var(skey.clone()),
                                }
                            } else {
                                let dim_name = if !unbound_scalar_dims.is_empty() {
                                    unbound_scalar_dims[0].clone()
                                } else if !contract.dim_order.is_empty() {
                                    contract.dim_order[0].clone()
                                } else {
                                    clean_lhs.to_string()
                                };
                                SymExpr::Var(dim_name)
                            };
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr,
                                uses: Vec::new(),
                            });
                            continue;
                        }
                        match ptr_env.get(p_reg).cloned() {
                            None => {
                                bb_insts.push(CfgInst::UnsupportedEffect {
                                    reason: format!("Unresolved pointer '{}' in load", p_reg),
                                });
                            }
                            Some(pi) => {
                                let eb = llvm_elem_bytes(el_ty)?;
                                op_counter += 1;
                                units_used.insert("PIPE_S".to_string());
                                bb_insts.push(CfgInst::MemAccess {
                                    op_id: op_counter,
                                    unit: "PIPE_S".to_string(),
                                    kind: MemKind::Read,
                                    space: pi.space,
                                    buffer: pi.buffer.clone(),
                                    logical_lo: pi.byte_offset.clone(),
                                    logical_hi: SymExpr::add(
                                        pi.byte_offset.clone(),
                                        SymExpr::Const(eb),
                                    ),
                                    physical_lo: pi.byte_offset.clone(),
                                    physical_hi: SymExpr::add(
                                        pi.byte_offset.clone(),
                                        SymExpr::Const(eb),
                                    ),
                                    alignment_req: eb,
                                    inst_guard: BoolExpr::Lit(true),
                                    dcci_covered: dcci_active,
                                    proxy_fenced: false,
                                    value_expr: None,
                                    uses: vec![p_reg.to_string()],
                                    val_uses: Vec::new(),
                                });
                                if el_ty.starts_with('i')
                                    && contract
                                        .tensors
                                        .get(&pi.buffer)
                                        .is_some_and(|t| t.access != "write_only")
                                {
                                    bb_insts.push(CfgInst::AssignSym {
                                        dst: lhs,
                                        expr: SymExpr::UninterpretedLoad {
                                            tensor: pi.buffer,
                                            index: Box::new(pi.byte_offset),
                                            bits: if el_ty == "i1" { 1 } else { (eb * 8) as u8 },
                                            signed: el_ty != "i1",
                                        },
                                        uses: vec![p_reg.to_string()],
                                    });
                                } else {
                                    bb_insts.push(CfgInst::AssignVal {
                                        dst: lhs,
                                        val: ValueExpr::Input {
                                            tensor: pi.buffer,
                                            byte_offset: pi.byte_offset,
                                        }
                                        .extend_input(el_ty),
                                        uses: vec![p_reg.to_string()],
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }

                if rhs.contains("call ") {
                    if let Some((fn_name, raw_args)) = extract_call_target_and_args(rhs) {
                        if fn_name.contains("get.block.idx") || fn_name.contains("GetBlockIdx") {
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr: SymExpr::Var("block_idx".to_string()),
                                uses: Vec::new(),
                            });
                            continue;
                        }
                        if fn_name.contains("get.sub.block.idx")
                            || fn_name.contains("GetSubBlockIdx")
                        {
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr: SymExpr::Var("sub_block_idx".to_string()),
                                uses: Vec::new(),
                            });
                            continue;
                        }
                        if fn_name.starts_with("llvm.fmuladd.")
                            || fn_name.starts_with("llvm.fma.")
                            || fn_name.starts_with("llvm.fabs.")
                            || fn_name.starts_with("llvm.exp10.")
                            || fn_name.starts_with("llvm.exp2.")
                            || fn_name.starts_with("llvm.exp.")
                            || fn_name.starts_with("llvm.log.")
                            || fn_name.starts_with("llvm.log10.")
                            || fn_name.starts_with("llvm.log2.")
                            || fn_name.starts_with("llvm.sqrt.")
                            || fn_name.starts_with("llvm.maxnum.")
                            || fn_name.starts_with("llvm.minnum.")
                        {
                            if !fn_name.ends_with(".f32") {
                                bb_insts.push(CfgInst::UnsupportedEffect {
                                    reason: format!("Unsupported intrinsic format {fn_name}"),
                                });
                                continue;
                            }
                            let args = parse_call_args(&raw_args);
                            let vals: Vec<String> = args.into_iter().map(|(_, v)| v).collect();
                            let uses: Vec<String> = vals
                                .iter()
                                .filter(|v| v.starts_with('%'))
                                .cloned()
                                .collect();
                            let mk_v = |s: &str| -> ValueExpr {
                                if s.starts_with('%') {
                                    ValueExpr::Var(s.to_string())
                                } else {
                                    ValueExpr::F32(s.to_string())
                                }
                            };
                            if (fn_name.starts_with("llvm.fmuladd.")
                                || fn_name.starts_with("llvm.fma."))
                                && vals.len() >= 3
                            {
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: lhs,
                                    val: ValueExpr::Binary {
                                        op: "fma".to_string(),
                                        lhs: Box::new(ValueExpr::Binary {
                                            op: "fma_pair".to_string(),
                                            lhs: Box::new(mk_v(&vals[0])),
                                            rhs: Box::new(mk_v(&vals[1])),
                                            commutative: true,
                                        }),
                                        rhs: Box::new(mk_v(&vals[2])),
                                        commutative: false,
                                    },
                                    uses,
                                });
                            } else if (fn_name.starts_with("llvm.maxnum.")
                                || fn_name.starts_with("llvm.minnum."))
                                && vals.len() >= 2
                            {
                                let tag = if fn_name.starts_with("llvm.maxnum.") {
                                    "max"
                                } else {
                                    "min"
                                };
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: lhs,
                                    val: ValueExpr::Binary {
                                        op: tag.to_string(),
                                        lhs: Box::new(mk_v(&vals[0])),
                                        rhs: Box::new(mk_v(&vals[1])),
                                        commutative: true,
                                    },
                                    uses,
                                });
                            } else if !vals.is_empty() {
                                let u_tag = if fn_name.starts_with("llvm.fabs.") {
                                    "abs"
                                } else if fn_name.starts_with("llvm.exp10.") {
                                    "exp10"
                                } else if fn_name.starts_with("llvm.exp2.") {
                                    "exp2"
                                } else if fn_name.starts_with("llvm.exp.") {
                                    "exp"
                                } else if fn_name.starts_with("llvm.log10.") {
                                    "log10"
                                } else if fn_name.starts_with("llvm.log2.") {
                                    "log2"
                                } else if fn_name.starts_with("llvm.log.") {
                                    "ln"
                                } else {
                                    "sqrt"
                                };
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: lhs,
                                    val: ValueExpr::Unary {
                                        op: u_tag.to_string(),
                                        arg: Box::new(mk_v(&vals[0])),
                                    },
                                    uses,
                                });
                            } else {
                                bb_insts.push(CfgInst::OpaqueCompute {
                                    dst: Some(lhs),
                                    mnemonic: fn_name,
                                    uses,
                                });
                            }
                            continue;
                        }
                    }
                }
            }

            if ln.starts_with("store ") {
                let s_parts = split_top_commas(&ln["store ".len()..]);
                if s_parts.len() >= 2 {
                    let val_toks: Vec<&str> = s_parts[0].split_whitespace().collect();
                    let p_reg = s_parts[1].split_whitespace().last().map_or("", |v| v);
                    if val_toks.len() >= 2 {
                        let el_ty = val_toks[0];
                        let v_reg = val_toks[val_toks.len() - 1];
                        match ptr_env.get(p_reg).cloned() {
                            None => {
                                bb_insts.push(CfgInst::UnsupportedEffect {
                                    reason: format!("Unresolved pointer '{}' in store", p_reg),
                                });
                            }
                            Some(pi) => {
                                let eb = llvm_elem_bytes(el_ty)?;
                                op_counter += 1;
                                units_used.insert("PIPE_S".to_string());
                                let mut uses = vec![p_reg.to_string()];
                                let v_e = if v_reg.starts_with('%') {
                                    uses.push(v_reg.to_string());
                                    let v = ValueExpr::Var(v_reg.to_string());
                                    Some(if el_ty == "float" {
                                        v
                                    } else {
                                        v.unary(&format!("store_{el_ty}"))
                                    })
                                } else if let Some(bits) = el_ty.strip_prefix('i') {
                                    Some(ValueExpr::integer_literal(
                                        v_reg,
                                        bits.parse().map_err(|_| "Invalid store width")?,
                                    )?)
                                } else if el_ty == "float" {
                                    Some(ValueExpr::F32(v_reg.to_owned()))
                                } else {
                                    let (prefix, ty) = match el_ty {
                                        "half" => ("0xH", "F16"),
                                        "bfloat" => ("0xR", "BF16"),
                                        "double" => ("0x", "F64"),
                                        _ => return Err(format!("Invalid type {el_ty}")),
                                    };
                                    let value = if let Some(raw) = v_reg.strip_prefix(prefix) {
                                        u64::from_str_radix(raw, 16)
                                            .map_err(|_| "Invalid floating literal")?
                                    } else if ty == "F64" {
                                        v_reg
                                            .parse::<f64>()
                                            .map_err(|_| "Invalid double")?
                                            .to_bits()
                                    } else {
                                        bb_insts.push(CfgInst::UnsupportedEffect {
                                            reason: format!("Unsupported {el_ty} literal {v_reg}"),
                                        });
                                        continue;
                                    };
                                    Some(ValueExpr::Bits {
                                        ty: ty.into(),
                                        width: (eb * 8) as u32,
                                        value,
                                    })
                                };
                                bb_insts.push(CfgInst::MemAccess {
                                    op_id: op_counter,
                                    unit: "PIPE_S".to_string(),
                                    kind: MemKind::Write,
                                    space: pi.space,
                                    buffer: pi.buffer,
                                    logical_lo: pi.byte_offset.clone(),
                                    logical_hi: SymExpr::add(
                                        pi.byte_offset.clone(),
                                        SymExpr::Const(eb),
                                    ),
                                    physical_lo: pi.byte_offset.clone(),
                                    physical_hi: SymExpr::add(pi.byte_offset, SymExpr::Const(eb)),
                                    alignment_req: eb,
                                    inst_guard: BoolExpr::Lit(true),
                                    dcci_covered: dcci_active,
                                    proxy_fenced: false,
                                    value_expr: v_e,
                                    uses: vec![p_reg.to_string()],
                                    val_uses: uses,
                                });
                            }
                        }
                    }
                }
                continue;
            }

            if ln.contains("call ") {
                let (fn_name, raw_args) = match extract_call_target_and_args(ln) {
                    Some(pair) => pair,
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Malformed LLVM call: {}", ln),
                        });
                        continue;
                    }
                };
                if fn_name.starts_with("llvm.lifetime.")
                    || fn_name.starts_with("llvm.dbg.")
                    || fn_name.starts_with("llvm.assume")
                {
                    continue;
                }
                let args = parse_call_args(&raw_args);

                if (fn_name == "llvm.cce.copy.gm.to.ubuf"
                    || fn_name == "llvm.cce.copy.ubuf.to.gm"
                    || fn_name == "llvm.cce.copy.ubuf.to.gm.align")
                    && args.len() >= 3
                {
                    let mut uses = Vec::new();
                    let dst_p = resolve_llvm_ptr_arg(
                        &args[0].0, &args[0].1, &ptr_env, contract, &mut uses,
                    )?;
                    let src_p = resolve_llvm_ptr_arg(
                        &args[1].0, &args[1].1, &ptr_env, contract, &mut uses,
                    )?;
                    let byte_len = parse_llvm_sym_tok(&args[2].1, contract, &mut uses);
                    let padded = fn_name.ends_with(".align");
                    let pipe = if fn_name.contains("gm.to.ubuf") {
                        "PIPE_MTE2".to_string()
                    } else {
                        "PIPE_MTE3".to_string()
                    };
                    units_used.insert(pipe.clone());
                    let gran = arch.dma_min_granularity_bytes;
                    let phys_len = if padded {
                        byte_len.clone()
                    } else {
                        SymExpr::align_up(byte_len.clone(), gran)
                    };
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: pipe.clone(),
                        kind: MemKind::Read,
                        space: src_p.space.clone(),
                        buffer: src_p.buffer.clone(),
                        logical_lo: src_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(src_p.byte_offset.clone(), byte_len.clone()),
                        physical_lo: src_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(src_p.byte_offset.clone(), phys_len.clone()),
                        alignment_req: if src_p.space != "gm" {
                            gran
                        } else {
                            src_p.elem_bytes
                        },
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: None,
                        uses: uses.clone(),
                        val_uses: Vec::new(),
                    });
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: pipe,
                        kind: MemKind::Write,
                        space: dst_p.space.clone(),
                        buffer: dst_p.buffer,
                        logical_lo: dst_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(dst_p.byte_offset.clone(), byte_len),
                        physical_lo: dst_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(dst_p.byte_offset, phys_len),
                        alignment_req: if dst_p.space != "gm" {
                            gran
                        } else {
                            dst_p.elem_bytes
                        },
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: Some(ValueExpr::Input {
                            tensor: src_p.buffer,
                            byte_offset: src_p.byte_offset,
                        }),
                        uses,
                        val_uses: Vec::new(),
                    });
                    continue;
                }

                if (fn_name == "llvm.cce.vadd"
                    || fn_name == "llvm.cce.vmul"
                    || fn_name == "llvm.cce.vcmax")
                    && args.len() >= 3
                {
                    let has_two = fn_name == "llvm.cce.vadd" || fn_name == "llvm.cce.vmul";
                    if has_two && args.len() < 4 {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Insufficient vector args in {}", ln),
                        });
                        continue;
                    }
                    let mut uses = Vec::new();
                    let dst_p = resolve_llvm_ptr_arg(
                        &args[0].0, &args[0].1, &ptr_env, contract, &mut uses,
                    )?;
                    let src0_p = resolve_llvm_ptr_arg(
                        &args[1].0, &args[1].1, &ptr_env, contract, &mut uses,
                    )?;
                    let rep_arg = if has_two { &args[3] } else { &args[2] };
                    let rep_expr = parse_llvm_sym_tok(&rep_arg.1, contract, &mut uses);
                    let byte_len = if rep_arg.0.contains("i8") {
                        if arch.vector_repeat_bytes < 1 {
                            bb_insts.push(CfgInst::UnsupportedEffect {
                                reason: format!(
                                    "Architecture '{}' does not define positive vector_repeat_bytes for '{}'",
                                    arch.arch_id, fn_name
                                ),
                            });
                            continue;
                        }
                        bb_insts.push(CfgInst::CastCheck {
                            site: format!("llvm:{}:repeat_times", fn_name),
                            expr: rep_expr.clone(),
                            bits: 8,
                            signed: false,
                            inst_guard: BoolExpr::Lit(true),
                            uses: uses.clone(),
                        });
                        SymExpr::mul(rep_expr, SymExpr::Const(arch.vector_repeat_bytes))
                    } else {
                        rep_expr
                    };
                    let src0_align = arch
                        .sram_alignment(&src0_p.space)
                        .map_or(arch.dma_min_granularity_bytes, |a| a);
                    let dst_align = arch
                        .sram_alignment(&dst_p.space)
                        .map_or(arch.dma_min_granularity_bytes, |a| a);
                    units_used.insert("PIPE_V".to_string());
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: "PIPE_V".to_string(),
                        kind: MemKind::Read,
                        space: src0_p.space,
                        buffer: src0_p.buffer.clone(),
                        logical_lo: src0_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(src0_p.byte_offset.clone(), byte_len.clone()),
                        physical_lo: src0_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(src0_p.byte_offset.clone(), byte_len.clone()),
                        alignment_req: src0_align,
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: None,
                        uses: uses.clone(),
                        val_uses: Vec::new(),
                    });
                    let mut v_res = ValueExpr::Input {
                        tensor: src0_p.buffer,
                        byte_offset: src0_p.byte_offset,
                    };
                    if has_two {
                        let src1_p = resolve_llvm_ptr_arg(
                            &args[2].0, &args[2].1, &ptr_env, contract, &mut uses,
                        )?;
                        let src1_align = arch
                            .sram_alignment(&src1_p.space)
                            .map_or(arch.dma_min_granularity_bytes, |a| a);
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: "PIPE_V".to_string(),
                            kind: MemKind::Read,
                            space: src1_p.space,
                            buffer: src1_p.buffer.clone(),
                            logical_lo: src1_p.byte_offset.clone(),
                            logical_hi: SymExpr::add(src1_p.byte_offset.clone(), byte_len.clone()),
                            physical_lo: src1_p.byte_offset.clone(),
                            physical_hi: SymExpr::add(src1_p.byte_offset.clone(), byte_len.clone()),
                            alignment_req: src1_align,
                            inst_guard: BoolExpr::Lit(true),
                            dcci_covered: dcci_active,
                            proxy_fenced: false,
                            value_expr: None,
                            uses: uses.clone(),
                            val_uses: Vec::new(),
                        });
                        let op_tag = fn_name.split('.').last().map_or("vop", |v| v).to_string();
                        v_res = ValueExpr::Binary {
                            op: op_tag,
                            lhs: Box::new(v_res),
                            rhs: Box::new(ValueExpr::Input {
                                tensor: src1_p.buffer,
                                byte_offset: src1_p.byte_offset,
                            }),
                            commutative: true,
                        };
                    }
                    let out_bytes = if fn_name == "llvm.cce.vcmax" {
                        SymExpr::Const(dst_align)
                    } else {
                        byte_len
                    };
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: "PIPE_V".to_string(),
                        kind: MemKind::Write,
                        space: dst_p.space,
                        buffer: dst_p.buffer,
                        logical_lo: dst_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(dst_p.byte_offset.clone(), out_bytes.clone()),
                        physical_lo: dst_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(dst_p.byte_offset, out_bytes),
                        alignment_req: dst_align,
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: Some(v_res),
                        uses,
                        val_uses: Vec::new(),
                    });
                    continue;
                }

                if (fn_name == "llvm.cce.mmad" || fn_name == "llvm.cce.fixpipe") && args.len() >= 3
                {
                    let unit = if fn_name == "llvm.cce.mmad" {
                        "PIPE_M".to_string()
                    } else {
                        "PIPE_FIX".to_string()
                    };
                    units_used.insert(unit.clone());
                    let mut uses = Vec::new();
                    let dst_p = resolve_llvm_ptr_arg(
                        &args[0].0, &args[0].1, &ptr_env, contract, &mut uses,
                    )?;
                    let src_p = resolve_llvm_ptr_arg(
                        &args[1].0, &args[1].1, &ptr_env, contract, &mut uses,
                    )?;
                    let byte_len = parse_llvm_sym_tok(&args[args.len() - 1].1, contract, &mut uses);
                    let src_align = match arch.sram_pools.get(&src_p.space) {
                        Some(pool) => pool.alignment_bytes,
                        None => 32,
                    };
                    let dst_align = match arch.sram_pools.get(&dst_p.space) {
                        Some(pool) => pool.alignment_bytes,
                        None => 32,
                    };
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: unit.clone(),
                        kind: MemKind::Read,
                        space: src_p.space,
                        buffer: src_p.buffer.clone(),
                        logical_lo: src_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(src_p.byte_offset.clone(), byte_len.clone()),
                        physical_lo: src_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(src_p.byte_offset.clone(), byte_len.clone()),
                        alignment_req: src_align,
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: None,
                        uses: uses.clone(),
                        val_uses: Vec::new(),
                    });
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit,
                        kind: MemKind::Write,
                        space: dst_p.space,
                        buffer: dst_p.buffer,
                        logical_lo: dst_p.byte_offset.clone(),
                        logical_hi: SymExpr::add(dst_p.byte_offset.clone(), byte_len.clone()),
                        physical_lo: dst_p.byte_offset.clone(),
                        physical_hi: SymExpr::add(dst_p.byte_offset, byte_len),
                        alignment_req: dst_align,
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci_active,
                        proxy_fenced: false,
                        value_expr: Some(ValueExpr::Input {
                            tensor: src_p.buffer,
                            byte_offset: src_p.byte_offset,
                        }),
                        uses,
                        val_uses: Vec::new(),
                    });
                    continue;
                }

                if (fn_name == "llvm.cce.set.flag" || fn_name == "llvm.cce.wait.flag")
                    && args.len() >= 3
                {
                    let src_id = args[0].1.parse::<i64>().map_err(|_| "Bad pipe id")?;
                    let dst_id = args[1].1.parse::<i64>().map_err(|_| "Bad pipe id")?;
                    let ev_id = args[2].1.parse::<i64>().map_err(|_| "Bad event id")?;
                    let lag = if args.len() >= 4 {
                        args[3].1.parse::<i64>().map_err(|_| "Bad lag")?
                    } else {
                        0
                    };
                    let src_p_name = pipe_name(src_id)?.to_string();
                    let dst_p_name = pipe_name(dst_id)?.to_string();
                    let kind = if fn_name.contains("set.flag") {
                        SyncKind::Signal
                    } else {
                        SyncKind::Wait
                    };
                    op_counter += 1;
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind,
                        src_unit: src_p_name.clone(),
                        dst_unit: dst_p_name.clone(),
                        channel: format!("{}_{}_ev{}", src_p_name, dst_p_name, ev_id),
                        slot_index: None,
                        sem_class: "hard_event".to_string(),
                        flag_id: ev_id,
                        mode_id: 0,
                        explicit_lag: lag,
                        inst_guard: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                    continue;
                }

                if fn_name == "llvm.cce.pipe.barrier" && !args.is_empty() {
                    let p_id = args[0].1.parse::<i64>().map_err(|_| "Bad pipe id")?;
                    let p_name = pipe_name(p_id)?.to_string();
                    op_counter += 1;
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: SyncKind::Barrier,
                        src_unit: p_name.clone(),
                        dst_unit: p_name.clone(),
                        channel: format!("bar_{}", p_name),
                        slot_index: None,
                        sem_class: "hard_event".to_string(),
                        flag_id: 0,
                        mode_id: 0,
                        explicit_lag: 0,
                        inst_guard: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                    continue;
                }

                if (fn_name == "llvm.cce.crosscore.set.flag"
                    || fn_name == "llvm.cce.crosscore.wait.flag")
                    && args.len() >= 3
                {
                    let mode_id = args[0].1.parse::<i64>().map_err(|_| "Bad mode id")?;
                    let pipe_id = args[1].1.parse::<i64>().map_err(|_| "Bad pipe id")?;
                    let flag_id = args[2].1.parse::<i64>().map_err(|_| "Bad flag id")?;
                    let p_name = pipe_name(pipe_id)?.to_string();
                    let is_sig = fn_name.contains("set.flag");
                    let src_u = if is_sig {
                        p_name.clone()
                    } else {
                        "CROSSCORE".to_string()
                    };
                    let dst_u = if is_sig {
                        "CROSSCORE".to_string()
                    } else {
                        p_name
                    };
                    op_counter += 1;
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: if is_sig {
                            SyncKind::Signal
                        } else {
                            SyncKind::Wait
                        },
                        src_unit: src_u,
                        dst_unit: dst_u,
                        channel: format!("cc_m{}_f{}", mode_id, flag_id),
                        slot_index: None,
                        sem_class: "crosscore_flag".to_string(),
                        flag_id,
                        mode_id,
                        explicit_lag: 0,
                        inst_guard: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                    continue;
                }

                if fn_name == "llvm.cce.sync.all" {
                    bb_insts.push(CfgInst::GlobalBarrier);
                    continue;
                }

                if fn_name == "llvm.cce.dcci" {
                    dcci_active = true;
                    op_counter += 1;
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: SyncKind::Dcci,
                        src_unit: "PIPE_S".to_string(),
                        dst_unit: "PIPE_MTE2".to_string(),
                        channel: "dcci".to_string(),
                        slot_index: None,
                        sem_class: "hard_event".to_string(),
                        flag_id: 0,
                        mode_id: 0,
                        explicit_lag: 0,
                        inst_guard: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                    continue;
                }

                bb_insts.push(CfgInst::UnsupportedEffect {
                    reason: format!("Unrecognized CCE LLVM intrinsic: {}", fn_name),
                });
                continue;
            }

            bb_insts.push(CfgInst::UnsupportedEffect {
                reason: format!("Unrecognized LLVM IR instruction: {}", ln),
            });
        }

        if let Some(ref prev_site) = active_site {
            loc_table.register_insts(&bb_insts[stamped_inst_len..], prev_site);
        }

        dcci_out[bb] = dcci_active;
        blocks[bb].insts = bb_insts;
    }

    let core_role = if kernel_name.ends_with("_mix_aic") {
        CoreRole::MixAic
    } else if kernel_name.ends_with("_mix_aiv") {
        CoreRole::MixAiv
    } else {
        CoreRole::Single
    };
    let mut prog = CfgProgram {
        name: kernel_name,
        frontend: "ascend_llvm".to_string(),
        core_role,
        entry: 0,
        blocks,
        units_used,
        structured_loops: Vec::new(),
        abi_bindings,
        launch_reqs: LaunchRequirements::empty(),
        locations: loc_table,
        sync_parities: BTreeMap::new(),
        tma_transfers: Vec::new(),
    };
    prog.recompute_cfg_edges();
    Ok(prog)
}
