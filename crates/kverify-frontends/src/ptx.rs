use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, MemKind, PtrInfo, SyncKind, Terminator,
};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};

use crate::ssa_builder::{build_cytron_ssa, RawBlock, RawStmt, RawTerm};

fn strip_ptx_comments_and_flatten(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut cleaned = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_block_comment = false;
    let mut in_line_comment = false;

    while i < bytes.len() {
        if in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                in_block_comment = false;
                cleaned.push(' ');
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    cleaned.push('\n');
                }
                i += 1;
            }
        } else if in_line_comment {
            if bytes[i] == b'\n' {
                in_line_comment = false;
                cleaned.push('\n');
            }
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            in_block_comment = true;
            i += 2;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
        } else {
            cleaned.push(bytes[i] as char);
            i += 1;
        }
    }

    let mut raw_lines = Vec::new();
    for raw_ln in cleaned.lines() {
        let line = raw_ln.trim();
        if line.is_empty() {
            continue;
        }
        if (line.starts_with('{') || line.ends_with('}')) && line.contains(';') {
            if line.starts_with('{') {
                raw_lines.push("{".to_string());
            }
            let inner = line.trim_matches(|c| c == '{' || c == '}').trim();
            for part in inner.split(';') {
                let p = part.trim();
                if !p.is_empty() {
                    raw_lines.push(format!("{};", p));
                }
            }
            if line.ends_with('}') {
                raw_lines.push("}".to_string());
            }
        } else {
            raw_lines.push(line.to_string());
        }
    }

    let mut brace_depth = 0i32;
    let mut scope_counter = 0usize;
    let mut scoped_chunks: Vec<(usize, usize, usize, BTreeSet<String>)> = Vec::new();
    let mut open_stack: Vec<(usize, usize, BTreeSet<String>)> = Vec::new();

    for (idx, ln) in raw_lines.iter().enumerate() {
        let opens = ln.chars().filter(|&c| c == '{').count() as i32;
        let closes = ln.chars().filter(|&c| c == '}').count() as i32;
        if opens > 0 && ln == "{" {
            brace_depth += 1;
            if brace_depth >= 2 {
                scope_counter += 1;
                open_stack.push((scope_counter, idx, BTreeSet::new()));
            }
        } else if opens > closes {
            for _ in 0..(opens - closes) {
                brace_depth += 1;
                if brace_depth >= 2 {
                    scope_counter += 1;
                    open_stack.push((scope_counter, idx, BTreeSet::new()));
                }
            }
        }
        if ln.ends_with(':') && !ln.contains(' ') {
            if let Some(top) = open_stack.last_mut() {
                top.2.insert(ln[..ln.len() - 1].to_string());
            }
        }
        if closes > 0 && ln == "}" {
            if brace_depth >= 2 {
                if let Some((sid, s_start, lbls)) = open_stack.pop() {
                    scoped_chunks.push((sid, s_start, idx, lbls));
                }
            }
            brace_depth = (brace_depth - 1).max(0);
        } else if closes > opens {
            for _ in 0..(closes - opens) {
                if brace_depth >= 2 {
                    if let Some((sid, s_start, lbls)) = open_stack.pop() {
                        scoped_chunks.push((sid, s_start, idx, lbls));
                    }
                }
                brace_depth = (brace_depth - 1).max(0);
            }
        }
    }

    for (sid, s_start, s_end, lbls) in scoped_chunks {
        if lbls.is_empty() {
            continue;
        }
        for ln in raw_lines.iter_mut().take(s_end + 1).skip(s_start) {
            if ln.ends_with(':') && !ln.contains(' ') {
                let name = &ln[..ln.len() - 1];
                if lbls.contains(name) {
                    *ln = format!("{}__iasm_{}:", name, sid);
                }
            } else if ln.contains("bra ") || ln.contains("bra.uni ") {
                let trimmed_semi = ln.trim_end_matches(';').trim();
                if let Some(last_sp) = trimmed_semi.rfind(char::is_whitespace) {
                    let tgt = trimmed_semi[last_sp + 1..].trim();
                    if lbls.contains(tgt) {
                        *ln = format!("{} {}__iasm_{};", &trimmed_semi[..last_sp], tgt, sid);
                    }
                }
            }
        }
    }

    raw_lines
}

fn split_ptx_operands(rest: &str) -> Vec<String> {
    let body = rest.trim_end_matches(';').trim();
    if body.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in body.chars() {
        if ch == '[' || ch == '{' {
            depth += 1;
            cur.push(ch);
        } else if ch == ']' || ch == '}' {
            depth -= 1;
            cur.push(ch);
        } else if ch == ',' && depth == 0 {
            let piece = cur.trim().to_string();
            if !piece.is_empty() {
                parts.push(piece);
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

fn is_reg_token(tok: &str) -> bool {
    let t = tok.trim();
    if t.is_empty() || t == "_" {
        return false;
    }
    if matches!(
        t,
        "%ctaid.x"
            | "%ctaid.y"
            | "%ctaid.z"
            | "%nctaid.x"
            | "%nctaid.y"
            | "%nctaid.z"
            | "%tid.x"
            | "%tid.y"
            | "%tid.z"
            | "%ntid.x"
            | "%ntid.y"
            | "%ntid.z"
            | "%__tid_x_2d"
            | "%__ntid_x_2d"
            | "%laneid"
            | "%warpid"
            | "%globaltimer"
            | "%step"
    ) {
        return false;
    }
    if t.starts_with('%') {
        return true;
    }
    let first = match t.bytes().next() {
        Some(b) => b,
        None => return false,
    };
    if first.is_ascii_alphabetic() {
        return !t.starts_with("0f")
            && !t.starts_with("0F")
            && !t.starts_with("0d")
            && !t.starts_with("0D")
            && !t.starts_with("0x")
            && !t.starts_with("0X");
    }
    false
}

fn extract_bracket_regs(op: &str, shared_buffers: &BTreeSet<String>, contract: &KernelContract) -> Vec<String> {
    let inner = op.trim().trim_start_matches('[').trim_end_matches(']').trim();
    let mut regs = Vec::new();
    for piece in inner.split(|c: char| c == '+' || c == ',' || c == '{' || c == '}') {
        let p = piece.trim();
        if is_reg_token(p) && !shared_buffers.contains(p) && !contract.tensors.contains_key(p) {
            regs.push(p.to_string());
        }
    }
    regs
}

fn isolate_target_entry(lines: Vec<String>, target_kernel: &str) -> Result<Vec<String>, String> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    for (idx, ln) in lines.iter().enumerate() {
        if let Some(pos) = ln.find(".entry ") {
            let after = ln[pos + 7..].trim();
            let end = after
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                .map_or(after.len(), |v| v);
            if end > 0 {
                entries.push((idx, after[..end].to_string()));
            }
        }
    }
    if entries.is_empty() {
        return Ok(lines);
    }
    let matched = entries
        .iter()
        .find(|(_, n)| n == target_kernel)
        .or_else(|| {
            entries
                .iter()
                .find(|(_, n)| n.contains(target_kernel) || target_kernel.contains(n.as_str()))
        })
        .map(|(i, _)| *i);
    let chosen_idx = match matched {
        Some(i) => i,
        None if entries.len() == 1 => entries[0].0,
        None => {
            return Err(format!(
                "Target kernel '{}' not found among {} PTX .entry definitions",
                target_kernel,
                entries.len()
            ));
        }
    };

    let mut out = Vec::new();
    for ln in lines.iter().take(chosen_idx) {
        if ln.contains(".shared ") {
            out.push(ln.clone());
        }
    }
    let mut seen_open = false;
    let mut depth = 0i32;
    for ln in lines.iter().skip(chosen_idx) {
        let opens = ln.chars().filter(|&c| c == '{').count() as i32;
        let closes = ln.chars().filter(|&c| c == '}').count() as i32;
        if opens > 0 {
            seen_open = true;
        }
        depth += opens - closes;
        out.push(ln.clone());
        if seen_open && depth <= 0 {
            break;
        }
    }
    Ok(out)
}

fn extract_canonical_param(raw: &str) -> Option<(String, i64)> {
    let trimmed = raw.trim();
    let (sym, off) = match trimmed.find('+') {
        Some(idx) => {
            let o = trimmed[idx + 1..].trim().parse::<i64>().ok()?;
            (trimmed[..idx].trim(), o)
        }
        None => (trimmed, 0i64),
    };
    let pos = sym.rfind("_param_")?;
    let digits = &sym[pos + 7..];
    if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
        Some((format!("param_{}", digits), off))
    } else {
        None
    }
}

fn extract_entry_name(lines: &[String], fallback: &str) -> String {
    for ln in lines {
        for kw in &[".entry ", ".func "] {
            if let Some(pos) = ln.find(kw) {
                let after = ln[pos + kw.len()..].trim();
                let end = after
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .map_or(after.len(), |v| v);
                if end > 0 {
                    return after[..end].to_string();
                }
            }
        }
    }
    fallback.to_string()
}

fn bind_ptx_params(
    lines: &[String],
    contract: &KernelContract,
) -> (BTreeMap<String, String>, BTreeSet<String>) {
    let mut decls: Vec<(String, String)> = Vec::new();
    let mut fp_declared_params: BTreeSet<String> = BTreeSet::new();
    let mut in_sig = false;
    for ln in lines {
        if ln.contains(".entry ") || ln.contains(".func ") {
            in_sig = true;
        }
        if in_sig {
            let mut search_slice = ln.as_str();
            while let Some(p_idx) = search_slice.find(".param ") {
                let after = &search_slice[p_idx + 7..];
                let end_idx = after
                    .find(|c: char| c == ',' || c == ')')
                    .map_or(after.len(), |v| v);
                let seg = after[..end_idx].trim();
                let toks: Vec<&str> = seg.split_whitespace().collect();
                if toks.len() >= 2 {
                    let last_tok = toks[toks.len() - 1];
                    let raw_name = match last_tok.find('[') {
                        Some(bi) => last_tok[..bi].trim(),
                        None => last_tok.trim(),
                    };
                    let mods = toks[..toks.len() - 1].join(" ");
                    if !raw_name.is_empty() {
                        if mods.contains(".f16")
                            || mods.contains(".bf16")
                            || mods.contains(".f32")
                            || mods.contains(".f64")
                        {
                            fp_declared_params.insert(raw_name.to_string());
                        }
                        decls.push((mods, raw_name.to_string()));
                    }
                }
                search_slice = &after[end_idx..];
            }
            if ln.contains('{') || (ln.ends_with(')') && !decls.is_empty()) {
                in_sig = false;
            }
        }
    }

    let mut param_map = BTreeMap::new();
    let mut used_tensors = BTreeSet::new();
    let mut used_dims = BTreeSet::new();

    let mut indirect_max_dims = BTreeSet::new();
    for t in contract.tensors.values() {
        if let Some(ref dom) = t.index_domain {
            indirect_max_dims.insert(dom.max_exclusive_dim.clone());
        }
    }

    let mut scalar_priority_dims = Vec::new();
    for d in &contract.dim_order {
        if d != &contract.block_dim_expr && !indirect_max_dims.contains(d) {
            scalar_priority_dims.push(d.clone());
        }
    }

    for (_, raw_p) in &decls {
        for cand in &contract.tensor_order {
            let sfx = format!("_{}", cand);
            if raw_p == cand || raw_p.ends_with(&sfx) {
                param_map.insert(raw_p.clone(), cand.clone());
                used_tensors.insert(cand.clone());
                break;
            }
        }
        if !param_map.contains_key(raw_p) {
            for cand in &contract.scalar_order {
                let sfx = format!("_{}", cand);
                if raw_p == cand || raw_p.ends_with(&sfx) {
                    param_map.insert(raw_p.clone(), cand.clone());
                    break;
                }
            }
        }
        if !param_map.contains_key(raw_p) {
            for cand in &contract.dim_order {
                let sfx = format!("_{}", cand);
                if raw_p == cand || raw_p.ends_with(&sfx) {
                    param_map.insert(raw_p.clone(), cand.clone());
                    used_dims.insert(cand.clone());
                    break;
                }
            }
        }
    }

    let rem_tensors: Vec<String> = contract
        .tensor_order
        .iter()
        .filter(|t| !used_tensors.contains(*t))
        .cloned()
        .collect();
    let rem_dims: Vec<String> = scalar_priority_dims
        .into_iter()
        .filter(|d| !used_dims.contains(d))
        .collect();

    let mut t_i = 0usize;
    let mut d_i = 0usize;
    for (mods, raw_p) in &decls {
        if param_map.contains_key(raw_p) {
            continue;
        }
        let is_ptr = mods.contains(".u64") || mods.contains(".b64") || mods.contains(".ptr");
        let is_fp = mods.contains(".f16")
            || mods.contains(".bf16")
            || mods.contains(".f32")
            || mods.contains(".f64");
        if is_ptr && t_i < rem_tensors.len() {
            param_map.insert(raw_p.clone(), rem_tensors[t_i].clone());
            t_i += 1;
        } else if !is_fp && d_i < rem_dims.len() {
            param_map.insert(raw_p.clone(), rem_dims[d_i].clone());
            d_i += 1;
        }
    }

    (param_map, fp_declared_params)
}

fn discover_shared_buffers(lines: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for ln in lines {
        if let Some(pos) = ln.find(".shared ") {
            let after = ln[pos + 8..].trim_end_matches(';').trim();
            for tok in after.split_whitespace().rev() {
                if let Some(br) = tok.find('[') {
                    let name = tok[..br].trim();
                    if !name.is_empty() && !name.starts_with('.') {
                        out.insert(name.to_string());
                        break;
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct PtxParsedInst {
    mnemonic: String,
    ops: Vec<String>,
    raw_text: String,
}

fn type_bytes(mnemonic: &str) -> i64 {
    let vec_mul = if mnemonic.contains(".v4.") {
        4
    } else if mnemonic.contains(".v2.") {
        2
    } else {
        1
    };
    let elem = if mnemonic.contains(".b8") || mnemonic.contains(".u8") || mnemonic.contains(".s8") {
        1
    } else if mnemonic.contains(".b16")
        || mnemonic.contains(".u16")
        || mnemonic.contains(".s16")
        || mnemonic.contains(".f16")
        || mnemonic.contains(".bf16")
    {
        2
    } else if mnemonic.contains(".b64")
        || mnemonic.contains(".u64")
        || mnemonic.contains(".s64")
        || mnemonic.contains(".f64")
    {
        8
    } else if mnemonic.contains(".b128") {
        16
    } else {
        4
    };
    vec_mul * elem
}

fn is_pure_float_or_tensor_compute(mnemonic: &str) -> bool {
    if (mnemonic.ends_with(".f32")
        || mnemonic.ends_with(".f64")
        || mnemonic.ends_with(".f16")
        || mnemonic.ends_with(".bf16")
        || mnemonic.contains(".bf16x2."))
        && !mnemonic.starts_with("ld.")
        && !mnemonic.starts_with("st.")
        && !mnemonic.starts_with("setp.")
        && !mnemonic.starts_with("selp.")
        && !mnemonic.starts_with("cvt.")
        && !mnemonic.starts_with("atom.")
    {
        return true;
    }
    let prefixes = [
        "fma.",
        "rcp.",
        "sqrt.",
        "rsqrt.",
        "sin.",
        "cos.",
        "lg2.",
        "ex2.",
        "tanh.",
        "mma.sync.",
        "shfl.sync.",
        "prmt.",
        "mov.f",
    ];
    prefixes.iter().any(|p| mnemonic.starts_with(p))
}

fn classify_defs_uses(
    mnemonic: &str,
    ops: &[String],
    shared_buffers: &BTreeSet<String>,
    contract: &KernelContract,
) -> (Vec<String>, Vec<String>, bool, bool) {
    let is_poll = mnemonic.starts_with("mbarrier.try_wait")
        || mnemonic.starts_with("mbarrier.test_wait")
        || mnemonic.starts_with("nanosleep");
    let is_mem = mnemonic.starts_with("ld.global")
        || mnemonic.starts_with("st.global")
        || mnemonic.starts_with("ld.shared")
        || mnemonic.starts_with("st.shared")
        || mnemonic.starts_with("stmatrix.")
        || mnemonic.starts_with("atom.global")
        || mnemonic.starts_with("atom.shared")
        || mnemonic.starts_with("cp.async.bulk")
        || mnemonic.starts_with("cp.reduce.async.bulk")
        || mnemonic.starts_with("cp.async.cg")
        || mnemonic.starts_with("cp.async.ca")
        || mnemonic.starts_with("tcgen05.mma")
        || mnemonic.starts_with("wgmma.mma_async");

    let no_def_prefixes = [
        "st.",
        "stmatrix.",
        "bar.sync",
        "bar.warp.sync",
        "fence.",
        "cp.async.",
        "cp.reduce.async.",
        "mbarrier.init",
        "tcgen05.mma",
        "tcgen05.alloc",
        "tcgen05.dealloc",
        "tcgen05.fence",
        "tcgen05.commit",
        "tcgen05.wait",
        "wgmma.mma_async",
        "wgmma.fence",
        "wgmma.commit_group",
        "wgmma.wait_group",
        "prefetch.",
        "setmaxnreg.",
        "trap",
        "nanosleep",
        "griddepcontrol",
    ];

    let mut defs = Vec::new();
    let mut uses = Vec::new();

    if mnemonic.starts_with("mbarrier.arrive") {
        if !ops.is_empty() && !ops[0].contains('[') && is_reg_token(&ops[0]) {
            defs.push(ops[0].clone());
        }
        for op in ops.iter().skip(if defs.is_empty() { 0 } else { 1 }) {
            if op.contains('[') {
                uses.extend(extract_bracket_regs(op, shared_buffers, contract));
            } else if is_reg_token(op) && !shared_buffers.contains(op) {
                uses.push(op.clone());
            }
        }
        return (defs, uses, is_poll, is_mem);
    }

    if mnemonic.starts_with("mbarrier.try_wait")
        || mnemonic.starts_with("mbarrier.test_wait")
        || mnemonic.starts_with("mbarrier.pending_count")
    {
        if !ops.is_empty() && !ops[0].contains('[') && is_reg_token(&ops[0]) {
            defs.push(ops[0].clone());
        }
        for op in ops.iter().skip(if defs.is_empty() { 0 } else { 1 }) {
            if op.contains('[') {
                uses.extend(extract_bracket_regs(op, shared_buffers, contract));
            } else if is_reg_token(op) && !shared_buffers.contains(op) {
                uses.push(op.clone());
            }
        }
        return (defs, uses, is_poll, is_mem);
    }

    if mnemonic.starts_with("ld.param") {
        if !ops.is_empty() {
            let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
            for sub in d0.split(',') {
                let st = sub.trim();
                if is_reg_token(st) {
                    defs.push(st.to_string());
                }
            }
        }
        if ops.len() >= 2 && ops[1].contains('[') {
            uses.extend(extract_bracket_regs(&ops[1], shared_buffers, contract));
        }
        return (defs, uses, is_poll, is_mem);
    }

    let has_no_def = no_def_prefixes.iter().any(|p| mnemonic.starts_with(p));
    let start_use_idx = if !has_no_def && !ops.is_empty() && !ops[0].contains('[') {
        let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
        for sub in d0.split(|c: char| c == ',' || c == '|') {
            let st = sub.trim();
            if is_reg_token(st) && !shared_buffers.contains(st) {
                defs.push(st.to_string());
            }
        }
        1
    } else {
        0
    };

    for op in ops.iter().skip(start_use_idx) {
        if op.contains('[') {
            uses.extend(extract_bracket_regs(op, shared_buffers, contract));
        } else {
            let cleaned = op.trim_matches(|c| c == '{' || c == '}');
            for sub in cleaned.split(',') {
                let st = sub.trim();
                if is_reg_token(st)
                    && !shared_buffers.contains(st)
                    && !contract.tensors.contains_key(st)
                    && !contract.dims.contains_key(st)
                {
                    uses.push(st.to_string());
                }
            }
        }
    }

    (defs, uses, is_poll, is_mem)
}

fn cta_2d_ntid_x(contract: &KernelContract, arch: &HardwareSpec) -> i64 {
    if let Some(nx) = contract.launch_grid.as_ref().and_then(|g| g.ntid_x) {
        if nx >= 1 && contract.threads_per_block % nx == 0 {
            return nx;
        }
    }
    let warp = arch.warp_threads.max(1);
    if warp > 1 && contract.threads_per_block >= warp && contract.threads_per_block % warp == 0 {
        warp
    } else {
        contract.threads_per_block.max(1)
    }
}

fn cta_ntid_z(contract: &KernelContract) -> i64 {
    contract
        .launch_grid
        .as_ref()
        .and_then(|g| g.ntid_z)
        .map_or(1, |nz| nz.max(1))
}

fn cta_2d_ntid_y(contract: &KernelContract, arch: &HardwareSpec) -> i64 {
    if let Some(ny) = contract.launch_grid.as_ref().and_then(|g| g.ntid_y) {
        if ny >= 1 {
            return ny;
        }
    }
    let nx = cta_2d_ntid_x(contract, arch);
    let nz = cta_ntid_z(contract);
    (contract.threads_per_block / (nx * nz).max(1)).max(1)
}

fn parse_atom_sym(
    raw_tok: &str,
    use_map: &BTreeMap<String, String>,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> SymExpr {
    let t = raw_tok.trim();
    let has_nd_grid = contract.has_nd_grid();
    let warp = arch.warp_threads.max(1);
    if t == "%ctaid.x" {
        if has_nd_grid {
            return SymExpr::Var("ctaid_x".to_string());
        }
        return SymExpr::Var("block_idx".to_string());
    }
    if t == "%ctaid.y" {
        if has_nd_grid {
            return SymExpr::Var("ctaid_y".to_string());
        }
        return SymExpr::Const(0);
    }
    if t == "%ctaid.z" {
        if has_nd_grid {
            return SymExpr::Var("ctaid_z".to_string());
        }
        return SymExpr::Const(0);
    }
    if t == "%tid.z" {
        let nz = cta_ntid_z(contract);
        if nz <= 1 {
            return SymExpr::Const(0);
        }
        let nx = cta_2d_ntid_x(contract, arch);
        let ny = cta_2d_ntid_y(contract, arch);
        return SymExpr::FloorDiv(Box::new(SymExpr::Var("tid".to_string())), (nx * ny).max(1));
    }
    if t == "%nctaid.x" {
        return kverify_ir::expr::parse_contract_expr(contract.grid_x_expr())
            .map_or(SymExpr::Const(1), |e| e);
    }
    if t == "%nctaid.y" {
        if has_nd_grid {
            if let Some(gy) = contract.grid_y_expr() {
                if let Ok(e) = kverify_ir::expr::parse_contract_expr(gy) {
                    return e;
                }
            }
        }
        return SymExpr::Const(1);
    }
    if t == "%nctaid.z" {
        if has_nd_grid {
            if let Some(gz) = contract.grid_z_expr() {
                if let Ok(e) = kverify_ir::expr::parse_contract_expr(gz) {
                    return e;
                }
            }
        }
        return SymExpr::Const(1);
    }
    if t == "%ntid.z" {
        return SymExpr::Const(cta_ntid_z(contract));
    }
    if t == "%tid.x" {
        return SymExpr::Var("tid".to_string());
    }
    if t == "%__tid_x_2d" {
        let nx = cta_2d_ntid_x(contract, arch);
        return SymExpr::Mod(Box::new(SymExpr::Var("tid".to_string())), nx);
    }
    if t == "%tid.y" {
        let nx = cta_2d_ntid_x(contract, arch);
        let ny = cta_2d_ntid_y(contract, arch);
        let nz = cta_ntid_z(contract);
        let q = SymExpr::FloorDiv(Box::new(SymExpr::Var("tid".to_string())), nx);
        if nz > 1 {
            return SymExpr::Mod(Box::new(q), ny);
        }
        return q;
    }
    if t == "%ntid.x" {
        return SymExpr::Const(contract.threads_per_block);
    }
    if t == "%__ntid_x_2d" {
        return SymExpr::Const(cta_2d_ntid_x(contract, arch));
    }
    if t == "%ntid.y" {
        return SymExpr::Const(cta_2d_ntid_y(contract, arch));
    }
    if t == "%laneid" {
        return SymExpr::Mod(Box::new(SymExpr::Var("tid".to_string())), warp);
    }
    if t == "%warpid" {
        return SymExpr::FloorDiv(Box::new(SymExpr::Var("tid".to_string())), warp);
    }
    if t == "%globaltimer" {
        return SymExpr::Const(0);
    }
    if t == "%step" {
        return SymExpr::Var("step".to_string());
    }
    if let Ok(v) = t.parse::<i64>() {
        return SymExpr::Const(v);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if let Ok(v) = i64::from_str_radix(hex, 16) {
            return SymExpr::Const(v);
        }
    }
    if t.starts_with("0f") || t.starts_with("0F") || t.starts_with("0d") || t.starts_with("0D") {
        return SymExpr::Const(0);
    }
    if let Some(ssa_r) = use_map.get(t) {
        return SymExpr::Var(ssa_r.clone());
    }
    let clean = t.trim_start_matches('%');
    if contract.dims.contains_key(clean) {
        return SymExpr::Var(clean.to_string());
    }
    SymExpr::Var(t.to_string())
}

fn resolve_mem_operand(
    tok: &str,
    use_map: &BTreeMap<String, String>,
    ptr_env: &BTreeMap<String, PtrInfo>,
    shared_buffers: &BTreeSet<String>,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Option<PtrInfo> {
    let inner = tok.trim().trim_start_matches('[').trim_end_matches(']').trim();
    if let (Some(c_idx), Some(ob_idx), Some(cb_idx)) =
        (inner.find(','), inner.find('{'), inner.find('}'))
    {
        if c_idx < ob_idx && ob_idx < cb_idx {
            let base_raw = inner[..c_idx].trim();
            let coords_str = inner[ob_idx + 1..cb_idx].trim();
            let first_coord = coords_str.split(',').next().map_or("0", |v| v).trim();
            let coord_e = parse_atom_sym(first_coord, use_map, contract, arch);
            let base_ssa = match use_map.get(base_raw) {
                Some(s) => s.as_str(),
                None => base_raw,
            };
            if let Some(p) = ptr_env.get(base_ssa) {
                let byte_off = SymExpr::add(
                    p.byte_offset.clone(),
                    SymExpr::mul(coord_e, SymExpr::Const(p.elem_bytes)),
                );
                return Some(PtrInfo {
                    space: p.space.clone(),
                    buffer: p.buffer.clone(),
                    byte_offset: byte_off,
                    byte_len: p.byte_len.clone(),
                    elem_bytes: p.elem_bytes,
                });
            }
        }
    }
    let (base_raw, off_expr) = match inner.find('+') {
        Some(idx) => {
            let b = inner[..idx].trim();
            let o = inner[idx + 1..].trim();
            (b, parse_atom_sym(o, use_map, contract, arch))
        }
        None => (inner, SymExpr::Const(0)),
    };
    let base_ssa = match use_map.get(base_raw) {
        Some(s) => s.as_str(),
        None => base_raw,
    };
    if let Some(p) = ptr_env.get(base_ssa) {
        return Some(PtrInfo {
            space: p.space.clone(),
            buffer: p.buffer.clone(),
            byte_offset: SymExpr::add(p.byte_offset.clone(), off_expr),
            byte_len: p.byte_len.clone(),
            elem_bytes: p.elem_bytes,
        });
    }
    if shared_buffers.contains(base_raw) {
        return Some(PtrInfo {
            space: "smem".to_string(),
            buffer: base_raw.to_string(),
            byte_offset: off_expr,
            byte_len: None,
            elem_bytes: 1,
        });
    }
    if let Some(tb) = contract.tensors.get(base_raw) {
        return Some(PtrInfo {
            space: "gm".to_string(),
            buffer: base_raw.to_string(),
            byte_offset: off_expr,
            byte_len: None,
            elem_bytes: tb.elem_bytes,
        });
    }
    None
}

fn resolve_mbar_channel_and_slot(
    ops: &[String],
    use_map: &BTreeMap<String, String>,
    ptr_env: &BTreeMap<String, PtrInfo>,
    shared_buffers: &BTreeSet<String>,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> (String, Option<SymExpr>) {
    let br_op = match ops.iter().find(|o| o.contains('[')) {
        Some(s) => s.as_str(),
        None => match ops.first() {
            Some(s) => s.as_str(),
            None => "mbar_0",
        },
    };
    if let Some(p) = resolve_mem_operand(br_op, use_map, ptr_env, shared_buffers, contract, arch) {
        let slot = match p.byte_offset {
            SymExpr::Const(0) => None,
            other => Some(SymExpr::FloorDiv(Box::new(other), 8)),
        };
        return (p.buffer, slot);
    }
    let inner = br_op.trim().trim_start_matches('[').trim_end_matches(']').trim();
    match inner.find('+') {
        Some(idx) => {
            let base = inner[..idx].trim().to_string();
            let off = parse_atom_sym(inner[idx + 1..].trim(), use_map, contract, arch);
            (base, Some(SymExpr::FloorDiv(Box::new(off), 8)))
        }
        None => (inner.to_string(), None),
    }
}

pub fn parse_ptx_to_cfg(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    let mut lines =
        isolate_target_entry(strip_ptx_comments_and_flatten(text), &contract.kernel_name)?;
    let uses_2d_tid = lines
        .iter()
        .any(|l| l.contains("%tid.y") || l.contains("%ntid.y"));
    if uses_2d_tid {
        for ln in &mut lines {
            if ln.contains("%tid.x") {
                *ln = ln.replace("%tid.x", "%__tid_x_2d");
            }
            if ln.contains("%ntid.x") {
                *ln = ln.replace("%ntid.x", "%__ntid_x_2d");
            }
        }
    }
    let kernel_name = extract_entry_name(&lines, &contract.kernel_name);
    let (param_map, fp_declared_params) = bind_ptx_params(&lines, contract);
    let shared_buffers = discover_shared_buffers(&lines);

    #[derive(Debug, Clone)]
    enum FlatItem {
        Label(String),
        Branch {
            pred: Option<(String, bool)>,
            target: String,
        },
        Return {
            pred: Option<(String, bool)>,
        },
        Inst {
            pred: Option<(String, bool)>,
            payload_id: usize,
        },
    }

    let mut payloads: Vec<PtxParsedInst> = Vec::new();
    let mut flat: Vec<FlatItem> = Vec::new();
    let mut in_body = false;

    for ln in &lines {
        if ln.contains('{') && !in_body {
            in_body = true;
            if ln == "{" {
                continue;
            }
        }
        if !in_body {
            if ln.contains(".entry ") || ln.contains(".func ") {
                continue;
            }
            continue;
        }
        if ln == "{" || ln == "}" || ln.starts_with(')') || ln.starts_with('.') {
            continue;
        }
        if ln.contains(".param ") && (ln.ends_with(',') || ln.ends_with(')')) {
            continue;
        }
        if ln.ends_with(':') && !ln.contains(' ') {
            flat.push(FlatItem::Label(ln[..ln.len() - 1].to_string()));
            continue;
        }

        let (pred, stmt_body) = if let Some(after_at) = ln.strip_prefix('@') {
            let mut sp = after_at.splitn(2, char::is_whitespace);
            let p_raw = match sp.next() {
                Some(s) => s.trim(),
                None => "",
            };
            let rest = match sp.next() {
                Some(s) => s.trim(),
                None => "",
            };
            let (neg, pname) = match p_raw.strip_prefix('!') {
                Some(stripped) => (true, stripped.to_string()),
                None => (false, p_raw.to_string()),
            };
            (Some((pname, neg)), rest)
        } else {
            (None, ln.as_str())
        };

        if stmt_body.starts_with('.') {
            continue;
        }

        let clean_stmt = stmt_body.trim_end_matches(';').trim();
        if clean_stmt.is_empty() || clean_stmt == "{" || clean_stmt == "}" {
            continue;
        }
        let (mnemonic, ops) = match clean_stmt.find(|c: char| c.is_whitespace() || c == '{') {
            Some(pos) if pos > 0 => (
                clean_stmt[..pos].to_string(),
                split_ptx_operands(clean_stmt[pos..].trim()),
            ),
            None => (clean_stmt.to_string(), Vec::new()),
            _ => continue,
        };

        if mnemonic == "ret" || mnemonic == "exit" {
            flat.push(FlatItem::Return { pred });
            continue;
        }
        if mnemonic == "bra" || mnemonic == "bra.uni" {
            if let Some(tgt) = ops.first() {
                flat.push(FlatItem::Branch {
                    pred,
                    target: tgt.clone(),
                });
            }
            continue;
        }

        let pid = payloads.len();
        payloads.push(PtxParsedInst {
            mnemonic,
            ops,
            raw_text: clean_stmt.to_string(),
        });
        flat.push(FlatItem::Inst {
            pred,
            payload_id: pid,
        });
    }

    #[derive(Debug, Clone)]
    enum PendingTerm {
        Fallthrough,
        JumpLabel(String),
        BranchLabel {
            cond_reg: String,
            negated: bool,
            target: String,
        },
        Return,
    }

    let mut temp_blocks: Vec<(String, Vec<RawStmt>, PendingTerm)> = Vec::new();
    let mut cur_label = "entry".to_string();
    let mut cur_stmts: Vec<RawStmt> = Vec::new();
    let mut auto_idx = 0usize;

    for item in flat {
        match item {
            FlatItem::Label(lbl) => {
                if !cur_stmts.is_empty() || temp_blocks.is_empty() {
                    if !cur_stmts.is_empty() {
                        temp_blocks.push((cur_label, cur_stmts, PendingTerm::Fallthrough));
                        cur_stmts = Vec::new();
                    }
                    cur_label = lbl;
                } else {
                    cur_label = lbl;
                }
            }
            FlatItem::Inst { pred, payload_id } => {
                let p = &payloads[payload_id];
                let (defs, mut uses, is_poll, is_mem) =
                    classify_defs_uses(&p.mnemonic, &p.ops, &shared_buffers, contract);
                if pred.is_some() && p.mnemonic.starts_with("ld.global") {
                    for d in &defs {
                        if !uses.contains(d) {
                            uses.push(d.clone());
                        }
                    }
                }
                cur_stmts.push(RawStmt {
                    payload_id,
                    pred_reg: pred,
                    defs,
                    uses,
                    is_spin_poll: is_poll,
                    is_data_mem_or_mma: is_mem,
                });
            }
            FlatItem::Branch { pred, target } => match pred {
                None => {
                    temp_blocks.push((cur_label, cur_stmts, PendingTerm::JumpLabel(target)));
                    cur_stmts = Vec::new();
                    auto_idx += 1;
                    cur_label = format!("__ptx_split_{}", auto_idx);
                }
                Some((creg, neg)) => {
                    temp_blocks.push((
                        cur_label,
                        cur_stmts,
                        PendingTerm::BranchLabel {
                            cond_reg: creg,
                            negated: neg,
                            target,
                        },
                    ));
                    cur_stmts = Vec::new();
                    auto_idx += 1;
                    cur_label = format!("__ptx_split_{}", auto_idx);
                }
            },
            FlatItem::Return { pred } => match pred {
                None => {
                    temp_blocks.push((cur_label, cur_stmts, PendingTerm::Return));
                    cur_stmts = Vec::new();
                    auto_idx += 1;
                    cur_label = format!("__ptx_split_{}", auto_idx);
                }
                Some((creg, neg)) => {
                    auto_idx += 1;
                    let ret_lbl = format!("__ptx_ret_{}", auto_idx);
                    temp_blocks.push((
                        cur_label,
                        cur_stmts,
                        PendingTerm::BranchLabel {
                            cond_reg: creg,
                            negated: neg,
                            target: ret_lbl.clone(),
                        },
                    ));
                    temp_blocks.push((ret_lbl, Vec::new(), PendingTerm::Return));
                    cur_stmts = Vec::new();
                    auto_idx += 1;
                    cur_label = format!("__ptx_split_{}", auto_idx);
                }
            },
        }
    }
    if !cur_stmts.is_empty() || temp_blocks.is_empty() {
        temp_blocks.push((cur_label, cur_stmts, PendingTerm::Return));
    }

    let mut label_to_id: BTreeMap<String, BlockId> = BTreeMap::new();
    for (idx, (lbl, _, _)) in temp_blocks.iter().enumerate() {
        label_to_id.insert(lbl.clone(), idx);
    }

    let n_bbs = temp_blocks.len();
    let mut raw_blocks: Vec<RawBlock> = Vec::with_capacity(n_bbs);
    for (idx, (lbl, stmts, pterm)) in temp_blocks.into_iter().enumerate() {
        let next_bb = if idx + 1 < n_bbs { idx + 1 } else { idx };
        let term = match pterm {
            PendingTerm::Fallthrough => {
                if idx + 1 < n_bbs {
                    RawTerm::Jump(next_bb)
                } else {
                    RawTerm::Return
                }
            }
            PendingTerm::JumpLabel(t) => match label_to_id.get(&t) {
                Some(&tid) => RawTerm::Jump(tid),
                None => RawTerm::Return,
            },
            PendingTerm::BranchLabel {
                cond_reg,
                negated,
                target,
            } => match label_to_id.get(&target) {
                Some(&tid) => RawTerm::Branch {
                    cond_reg,
                    negated,
                    then_bb: tid,
                    else_bb: next_bb,
                },
                None => RawTerm::Jump(next_bb),
            },
            PendingTerm::Return => RawTerm::Return,
        };
        raw_blocks.push(RawBlock {
            id: idx,
            label: lbl,
            stmts,
            term,
        });
    }

    let ssa_blocks = build_cytron_ssa(raw_blocks);
    let mut succs = vec![Vec::new(); ssa_blocks.len()];
    let mut preds = vec![Vec::new(); ssa_blocks.len()];
    for sb in &ssa_blocks {
        for dst in sb.term.successors() {
            if dst < ssa_blocks.len() {
                succs[sb.id].push(dst);
                if !preds[dst].contains(&sb.id) {
                    preds[dst].push(sb.id);
                }
            }
        }
    }
    let dom = compute_dominators_from_adj(ssa_blocks.len(), 0, &succs, &preds);

    let mut ptr_env: BTreeMap<String, PtrInfo> = BTreeMap::new();
    let mut param_ptr_env: BTreeMap<String, (String, i64)> = BTreeMap::new();
    let mut narrow_env: BTreeMap<String, (SymExpr, u32, bool, String)> = BTreeMap::new();
    let mut saw_inline_mbar_tx = false;
    let mut wg_pred_unit: BTreeMap<String, String> = BTreeMap::new();
    let mut sym_preview: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut proxy_fence_out: Vec<bool> = vec![false; ssa_blocks.len()];
    let mut cfg_blocks: Vec<BasicBlock> = ssa_blocks
        .iter()
        .map(|sb| BasicBlock {
            id: sb.id,
            label: sb.label.clone(),
            phis: sb.phis.clone(),
            insts: Vec::new(),
            term: match &sb.term {
                RawTerm::Jump(t) => Terminator::Jump(*t),
                RawTerm::Return => Terminator::Return,
                RawTerm::Branch {
                    cond_reg,
                    negated,
                    then_bb,
                    else_bb,
                } => Terminator::Branch {
                    cond_reg: if *negated {
                        None
                    } else {
                        Some(cond_reg.clone())
                    },
                    cond_expr: if *negated {
                        BoolExpr::Not(Box::new(BoolExpr::Var(cond_reg.clone())))
                    } else {
                        BoolExpr::Var(cond_reg.clone())
                    },
                    then_bb: *then_bb,
                    else_bb: *else_bb,
                },
            },
            preds: preds[sb.id].clone(),
            succs: succs[sb.id].clone(),
        })
        .collect();

    let mut units_used: BTreeSet<String> = BTreeSet::new();
    let mut op_counter = 0usize;
    let mut fp_pred_guards: BTreeMap<String, String> = BTreeMap::new();

    for &bb in &dom.rpo {
        let mut proxy_fenced = match dom.idom[bb] {
            Some(p) if p != bb => proxy_fence_out[p],
            _ => false,
        };
        let mut pending_expect_tx: Option<(String, Option<SymExpr>, Option<SymExpr>)> = None;

        for phi in &ssa_blocks[bb].phis {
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

        let mut bb_insts: Vec<CfgInst> = Vec::new();

        for (stmt_idx, sst) in ssa_blocks[bb].stmts.iter().enumerate() {
            let p = &payloads[sst.payload_id];
            let mnem = p.mnemonic.as_str();
            let ops = &p.ops;

            let (inst_guard, pred_regs, unit_hint) = match &sst.pred_reg {
                None => (BoolExpr::Lit(true), Vec::new(), "WARP_GROUP_0".to_string()),
                Some((pr, neg)) => {
                    let g = if *neg {
                        BoolExpr::Not(Box::new(BoolExpr::Var(pr.clone())))
                    } else {
                        BoolExpr::Var(pr.clone())
                    };
                    let u = match wg_pred_unit.get(pr) {
                        Some(mapped_u) if !*neg => mapped_u.clone(),
                        _ => "WARP_GROUP_0".to_string(),
                    };
                    (g, vec![pr.clone()], u)
                }
            };

            let get_def = |orig: &str| -> String {
                match sst.def_map.get(orig) {
                    Some(s) => s.clone(),
                    None => orig.to_string(),
                }
            };

            let collect_uses = |extra: &[String]| -> Vec<String> {
                let mut u: Vec<String> = sst.use_map.values().cloned().collect();
                for e in extra {
                    if !u.contains(e) {
                        u.push(e.clone());
                    }
                }
                u
            };

            if mnem.starts_with("ld.param") && ops.len() >= 2 {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let raw_dsts: Vec<&str> = d0
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                let inner_p = ops[1].trim().trim_start_matches('[').trim_end_matches(']').trim();
                let (b_tok, off_val) = match inner_p.find('+') {
                    Some(idx) => (
                        inner_p[..idx].trim(),
                        inner_p[idx + 1..].trim().parse::<i64>().map_or(0, |v| v),
                    ),
                    None => (inner_p, 0i64),
                };
                let b_ssa = match sst.use_map.get(b_tok) {
                    Some(s) => s.clone(),
                    None => b_tok.to_string(),
                };
                let (canon_pk, total_base_off, raw_sym_opt) =
                    if let Some((pk, poff)) = param_ptr_env.get(&b_ssa) {
                        (Some(pk.clone()), poff + off_val, None)
                    } else if let Some((pk, poff)) = extract_canonical_param(inner_p) {
                        (Some(pk), poff, Some(b_tok.to_string()))
                    } else {
                        (None, off_val, Some(inner_p.to_string()))
                    };
                let elem_step = if mnem.contains(".b8") || mnem.contains(".u8") || mnem.contains(".s8") {
                    1i64
                } else if mnem.contains(".b16") || mnem.contains(".u16") || mnem.contains(".s16") {
                    2i64
                } else if mnem.contains(".b64") || mnem.contains(".u64") || mnem.contains(".s64") || mnem.contains(".f64") {
                    8i64
                } else {
                    4i64
                };
                let is_fp_param = mnem.contains(".f16")
                    || mnem.contains(".bf16")
                    || mnem.contains(".f32")
                    || mnem.contains(".f64")
                    || fp_declared_params.contains(b_tok)
                    || fp_declared_params.contains(inner_p);

                for (lane_i, orig_d) in raw_dsts.iter().enumerate() {
                    let dst = get_def(orig_d);
                    let cur_off = total_base_off + (lane_i as i64) * elem_step;
                    let mut cands: Vec<String> = Vec::new();
                    if let Some(ref pk) = canon_pk {
                        cands.push(format!("{}+{}", pk, cur_off));
                        if cur_off == 0 {
                            cands.push(pk.clone());
                        }
                    }
                    if let Some(ref rsym) = raw_sym_opt {
                        if cur_off == 0 {
                            if let Some(m) = param_map.get(rsym) {
                                if !cands.contains(m) {
                                    cands.push(m.clone());
                                }
                            }
                        }
                        let with_off = if cur_off == 0 {
                            rsym.clone()
                        } else {
                            format!("{}+{}", rsym, cur_off)
                        };
                        if !cands.contains(&with_off) {
                            cands.push(with_off);
                        }
                    }
                    let primary = match cands.first() {
                        Some(s) => s.clone(),
                        None => inner_p.to_string(),
                    };
                    if is_fp_param {
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Const(format!("fp_param:{}", primary)),
                            uses: collect_uses(&[]),
                        });
                    } else if let Some(tkey) = cands.iter().find(|k| contract.tensors.contains_key(*k)) {
                        let tb = &contract.tensors[tkey];
                        let pinfo = PtrInfo {
                            space: "gm".to_string(),
                            buffer: tkey.clone(),
                            byte_offset: SymExpr::Const(0),
                            byte_len: None,
                            elem_bytes: tb.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), pinfo.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: pinfo,
                            uses: collect_uses(&[]),
                        });
                    } else if let Some(skey) = cands.iter().find(|k| contract.scalar_bindings.contains_key(*k)) {
                        let raw_bind = &contract.scalar_bindings[skey].expr;
                        let ve = match kverify_ir::expr::parse_contract_expr(raw_bind) {
                            Ok(SymExpr::Const(c)) => SymExpr::Const(c),
                            _ => SymExpr::Var(skey.clone()),
                        };
                        sym_preview.insert(dst.clone(), ve.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: ve,
                            uses: collect_uses(&[]),
                        });
                    } else {
                        let ve = match cands.iter().find(|k| contract.dims.contains_key(*k)) {
                            Some(d) => SymExpr::Var(d.clone()),
                            None => SymExpr::UnknownVal(format!(
                                "Unbound PTX scalar parameter '{}'",
                                primary
                            )),
                        };
                        sym_preview.insert(dst.clone(), ve.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: ve,
                            uses: collect_uses(&[]),
                        });
                    }
                }
                continue;
            }

            if (mnem.starts_with("cvta.to.global")
                || mnem.starts_with("cvta.to.shared")
                || mnem.starts_with("cvta.shared")
                || mnem.starts_with("cvta.global")
                || mnem.starts_with("cvta.param"))
                && ops.len() >= 2
            {
                let dst = get_def(&ops[0]);
                let src_raw = ops[1].trim();
                let src_ssa = match sst.use_map.get(src_raw) {
                    Some(s) => s.clone(),
                    None => src_raw.to_string(),
                };
                if let Some(pp) = param_ptr_env.get(&src_ssa).cloned() {
                    param_ptr_env.insert(dst.clone(), pp);
                }
                if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&[]),
                    });
                } else if shared_buffers.contains(src_raw) {
                    let pi = PtrInfo {
                        space: "smem".to_string(),
                        buffer: src_raw.to_string(),
                        byte_offset: SymExpr::Const(0),
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: Vec::new(),
                    });
                } else {
                    let se = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr: se,
                        uses: collect_uses(&[]),
                    });
                }
                continue;
            }

            if mnem == "mov.pred" && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let src_raw = ops[1].trim();
                let be = if src_raw == "1" || src_raw == "-1" || src_raw == "true" {
                    BoolExpr::Lit(true)
                } else if src_raw == "0" || src_raw == "false" {
                    BoolExpr::Lit(false)
                } else {
                    let s_ssa = match sst.use_map.get(src_raw) {
                        Some(s) => s.clone(),
                        None => src_raw.to_string(),
                    };
                    BoolExpr::Var(s_ssa)
                };
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: be,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("mov.") && !mnem.starts_with("mov.f") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let src_raw = ops[1].trim();
                let src_ssa = match sst.use_map.get(src_raw) {
                    Some(s) => s.clone(),
                    None => src_raw.to_string(),
                };
                if let Some(pp) = param_ptr_env.get(&src_ssa).cloned() {
                    param_ptr_env.insert(dst.clone(), pp);
                } else if let Some((pk, poff)) = extract_canonical_param(src_raw) {
                    param_ptr_env.insert(dst.clone(), (pk.clone(), poff));
                    let t_cand = param_map
                        .get(src_raw)
                        .cloned()
                        .or_else(|| if contract.tensors.contains_key(&pk) { Some(pk) } else { None });
                    if let Some(tname) = t_cand {
                        if let Some(tb) = contract.tensors.get(&tname) {
                            let pi = PtrInfo {
                                space: "gm".to_string(),
                                buffer: tname,
                                byte_offset: SymExpr::Const(0),
                                byte_len: None,
                                elem_bytes: tb.elem_bytes,
                            };
                            ptr_env.insert(dst.clone(), pi.clone());
                            bb_insts.push(CfgInst::AssignPtr {
                                dst,
                                ptr: pi,
                                uses: Vec::new(),
                            });
                            continue;
                        }
                    }
                }
                if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&[]),
                    });
                } else if shared_buffers.contains(src_raw) {
                    let pi = PtrInfo {
                        space: "smem".to_string(),
                        buffer: src_raw.to_string(),
                        byte_offset: SymExpr::Const(0),
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: Vec::new(),
                    });
                } else {
                    if let Some(nw) = narrow_env.get(&src_ssa).cloned() {
                        narrow_env.insert(dst.clone(), nw);
                    }
                    let se = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                    let se_res = match &se {
                        SymExpr::Var(vn) => match sym_preview.get(vn) {
                            Some(prev) => prev.clone(),
                            None => se.clone(),
                        },
                        _ => se.clone(),
                    };
                    sym_preview.insert(dst.clone(), se_res);
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr: se,
                        uses: collect_uses(&[]),
                    });
                }
                continue;
            }

            if mnem.starts_with("shfl.sync.idx.") && ops.len() >= 3 {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let main_d = d0.split('|').next().map_or("", |v| v).trim();
                if is_reg_token(main_d) {
                    let dst = get_def(main_d);
                    let src_raw = ops[1].trim();
                    let src_ssa = match sst.use_map.get(src_raw) {
                        Some(s) => s.clone(),
                        None => src_raw.to_string(),
                    };
                    if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                        ptr_env.insert(dst.clone(), pi.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: pi,
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                    let lane_raw = ops[2].trim();
                    let lane_e = match sst.use_map.get(lane_raw).and_then(|s| sym_preview.get(s)) {
                        Some(le) => le.clone(),
                        None => parse_atom_sym(lane_raw, &sst.use_map, contract, arch),
                    };
                    if lane_e == SymExpr::Const(0) {
                        let se = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                        sym_preview.insert(dst.clone(), se.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: se,
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
            }

            if mnem.starts_with("selp.f") && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let tv = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => ValueExpr::Var(s.clone()),
                    None => ValueExpr::Const(ops[1].trim().to_string()),
                };
                let fv = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => ValueExpr::Var(s.clone()),
                    None => ValueExpr::Const(ops[2].trim().to_string()),
                };
                let p_raw = ops[3].trim();
                let (neg, pname) = match p_raw.strip_prefix('!') {
                    Some(s) => (true, s),
                    None => (false, p_raw),
                };
                let p_ssa = match sst.use_map.get(pname) {
                    Some(s) => s.clone(),
                    None => pname.to_string(),
                };
                let cond_tag = match fp_pred_guards.get(&p_ssa) {
                    Some(tag) => tag.clone(),
                    None => p_ssa,
                };
                let (then_arm, else_arm) = if neg { (fv, tv) } else { (tv, fv) };
                bb_insts.push(CfgInst::AssignVal {
                    dst,
                    val: ValueExpr::Select {
                        cond: cond_tag,
                        then_val: Box::new(then_arm),
                        else_val: Box::new(else_arm),
                    },
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("selp.") && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let tv = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let fv = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let p_raw = ops[3].trim();
                let (neg, pname) = match p_raw.strip_prefix('!') {
                    Some(s) => (true, s),
                    None => (false, p_raw),
                };
                let p_ssa = match sst.use_map.get(pname) {
                    Some(s) => s.clone(),
                    None => pname.to_string(),
                };
                let cond_e = if neg {
                    BoolExpr::Not(Box::new(BoolExpr::Var(p_ssa)))
                } else {
                    BoolExpr::Var(p_ssa)
                };
                let expr = SymExpr::Ite {
                    cond: Box::new(cond_e),
                    then_val: Box::new(tv),
                    else_val: Box::new(fv),
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }
            if is_pure_float_or_tensor_compute(mnem) {
                let dst_opt = if !ops.is_empty() && is_reg_token(&ops[0]) {
                    Some(get_def(&ops[0]))
                } else {
                    None
                };
                if (mnem.starts_with("add.")
                    || mnem.starts_with("sub.")
                    || mnem.starts_with("mul.")
                    || mnem.starts_with("div.")
                    || mnem.starts_with("max.")
                    || mnem.starts_with("min."))
                    && ops.len() >= 3
                {
                    if let Some(dst) = dst_opt {
                        let a_ssa = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        let b_ssa = match sst.use_map.get(ops[2].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[2].trim().to_string()),
                        };
                        let op_tag = mnem.split('.').next().map_or("op", |v| v).to_string();
                        let comm = op_tag == "add" || op_tag == "mul" || op_tag == "max" || op_tag == "min";
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Binary {
                                op: op_tag,
                                lhs: Box::new(a_ssa),
                                rhs: Box::new(b_ssa),
                                commutative: comm,
                            },
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                if mnem.starts_with("fma.") && ops.len() >= 4 {
                    if let Some(dst) = dst_opt {
                        let a_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        let b_v = match sst.use_map.get(ops[2].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[2].trim().to_string()),
                        };
                        let c_v = match sst.use_map.get(ops[3].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[3].trim().to_string()),
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Binary {
                                op: "add".to_string(),
                                lhs: Box::new(ValueExpr::Binary {
                                    op: "mul".to_string(),
                                    lhs: Box::new(a_v),
                                    rhs: Box::new(b_v),
                                    commutative: true,
                                }),
                                rhs: Box::new(c_v),
                                commutative: true,
                            },
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                if mnem.starts_with("mov.f") && ops.len() >= 2 {
                    if let Some(dst) = dst_opt {
                        let src_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: src_v,
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                if mnem.starts_with("shfl.sync.") && ops.len() >= 2 {
                    let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                    let main_d = d0.split('|').next().map_or("", |v| v).trim();
                    let shfl_dst = if is_reg_token(main_d) {
                        Some(get_def(main_d))
                    } else {
                        dst_opt.clone()
                    };
                    if let Some(dst) = shfl_dst {
                        let src_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Unary {
                                op: "shfl_reduce".to_string(),
                                arg: Box::new(src_v),
                            },
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                if (mnem.starts_with("neg.")
                    || mnem.starts_with("abs.")
                    || mnem.starts_with("ex2.")
                    || mnem.starts_with("lg2.")
                    || mnem.starts_with("sqrt.")
                    || mnem.starts_with("rsqrt.")
                    || mnem.starts_with("rcp."))
                    && ops.len() >= 2
                {
                    if let Some(dst) = dst_opt {
                        let src_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        let u_op = if mnem.starts_with("neg.") {
                            "neg"
                        } else if mnem.starts_with("abs.") {
                            "abs"
                        } else if mnem.starts_with("ex2.") {
                            "exp"
                        } else if mnem.starts_with("lg2.") {
                            "ln"
                        } else if mnem.starts_with("sqrt.") {
                            "sqrt"
                        } else if mnem.starts_with("rsqrt.") {
                            "rsqrt"
                        } else {
                            "rcp"
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Unary {
                                op: u_op.to_string(),
                                arg: Box::new(src_v),
                            },
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                bb_insts.push(CfgInst::OpaqueCompute {
                    dst: dst_opt,
                    mnemonic: mnem.to_string(),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if (mnem == "and.pred" || mnem == "or.pred" || mnem == "xor.pred") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let pa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => BoolExpr::Var(s.clone()),
                    None => BoolExpr::Lit(true),
                };
                let pb = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => BoolExpr::Var(s.clone()),
                    None => BoolExpr::Lit(true),
                };
                let expr = if mnem == "and.pred" {
                    BoolExpr::And(Box::new(pa), Box::new(pb))
                } else if mnem == "or.pred" {
                    BoolExpr::Or(Box::new(pa), Box::new(pb))
                } else {
                    BoolExpr::Xor(Box::new(pa), Box::new(pb))
                };
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem == "not.pred" && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let pa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => BoolExpr::Var(s.clone()),
                    None => BoolExpr::Lit(true),
                };
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: BoolExpr::Not(Box::new(pa)),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if (mnem.starts_with("add.") || mnem.starts_with("or.")) && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let a_ssa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => s.clone(),
                    None => ops[1].trim().to_string(),
                };
                let b_ssa = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => s.clone(),
                    None => ops[2].trim().to_string(),
                };
                if mnem.starts_with("add.") {
                    if let Some((pk, base_off)) = param_ptr_env.get(&a_ssa).cloned() {
                        if let SymExpr::Const(delta) = parse_atom_sym(&ops[2], &sst.use_map, contract, arch) {
                            param_ptr_env.insert(dst.clone(), (pk, base_off + delta));
                        }
                    }
                }
                if let Some(pa) = ptr_env.get(&a_ssa).cloned() {
                    let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    let np = PtrInfo {
                        space: pa.space,
                        buffer: pa.buffer,
                        byte_offset: SymExpr::add(pa.byte_offset, eb),
                        byte_len: pa.byte_len,
                        elem_bytes: pa.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&[]),
                    });
                } else if let Some(pb) = ptr_env.get(&b_ssa).cloned() {
                    let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                    let np = PtrInfo {
                        space: pb.space,
                        buffer: pb.buffer,
                        byte_offset: SymExpr::add(pb.byte_offset, ea),
                        byte_len: pb.byte_len,
                        elem_bytes: pb.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&[]),
                    });
                } else {
                    let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                    let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    let sum_raw = SymExpr::add(ea, eb);
                    let expr = if mnem.contains(".s32") {
                        let site = format!("ptx:{}:{}", mnem, dst);
                        narrow_env.insert(dst.clone(), (sum_raw.clone(), 32, true, site.clone()));
                        SymExpr::NarrowCast {
                            expr: Box::new(sum_raw),
                            bits: 32,
                            signed: true,
                            site,
                        }
                    } else {
                        sum_raw
                    };
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&[]),
                    });
                }
                continue;
            }

            if mnem.starts_with("sub.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let expr = SymExpr::sub(ea, eb);
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("neg.") && !mnem.starts_with("neg.f") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let expr = SymExpr::sub(SymExpr::Const(0), ea);
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("mul.hi.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let (expr, inst_uses) = if mnem.contains(".u16") {
                    let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                    let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    (
                        SymExpr::FloorDiv(Box::new(SymExpr::mul(ea, eb)), 65536),
                        collect_uses(&[]),
                    )
                } else {
                    (
                        SymExpr::Var(format!("__f2i_mulhi_{}", dst)),
                        pred_regs.clone(),
                    )
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: inst_uses,
                });
                continue;
            }

            if (mnem.starts_with("mul.lo.") || mnem.starts_with("mul.wide.")) && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let mut ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let mut eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if mnem.contains(".u32") {
                    if let SymExpr::Const(c) = ea {
                        if c < 0 {
                            ea = SymExpr::Const((c as i32 as u32) as i64);
                        }
                    }
                    if let SymExpr::Const(c) = eb {
                        if c < 0 {
                            eb = SymExpr::Const((c as i32 as u32) as i64);
                        }
                    }
                }
                if mnem.starts_with("mul.wide.") {
                    let w_signed = mnem.contains(".s32");
                    for raw_op in &[&ops[1], &ops[2]] {
                        if let Some(op_ssa) = sst.use_map.get(raw_op.trim()) {
                            if let Some((n_expr, bits, _, site)) = narrow_env.get(op_ssa) {
                                if *bits <= 32 {
                                    bb_insts.push(CfgInst::CastCheck {
                                        site: site.clone(),
                                        expr: n_expr.clone(),
                                        bits: 32,
                                        signed: w_signed,
                                        inst_guard: inst_guard.clone(),
                                        uses: collect_uses(&pred_regs),
                                    });
                                }
                            }
                        }
                    }
                }
                let prod_raw = SymExpr::mul(ea, eb);
                let expr = if mnem.starts_with("mul.lo.")
                    && (mnem.contains(".s32") || mnem.contains(".u32"))
                {
                    let sgn = mnem.contains(".s32");
                    let site = format!("ptx:{}:{}", mnem, dst);
                    narrow_env.insert(dst.clone(), (prod_raw.clone(), 32, sgn, site.clone()));
                    SymExpr::NarrowCast {
                        expr: Box::new(prod_raw),
                        bits: 32,
                        signed: sgn,
                        site,
                    }
                } else {
                    prod_raw
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if (mnem.starts_with("mad.lo.") || mnem.starts_with("mad.wide.")) && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if mnem.starts_with("mad.wide.") {
                    let w_signed = mnem.contains(".s32");
                    for raw_op in &[&ops[1], &ops[2]] {
                        if let Some(op_ssa) = sst.use_map.get(raw_op.trim()) {
                            if let Some((n_expr, bits, _, site)) = narrow_env.get(op_ssa) {
                                if *bits <= 32 {
                                    bb_insts.push(CfgInst::CastCheck {
                                        site: site.clone(),
                                        expr: n_expr.clone(),
                                        bits: 32,
                                        signed: w_signed,
                                        inst_guard: inst_guard.clone(),
                                        uses: collect_uses(&pred_regs),
                                    });
                                }
                            }
                        }
                    }
                }
                let prod = SymExpr::mul(ea, eb);
                let c_ssa = match sst.use_map.get(ops[3].trim()) {
                    Some(s) => s.clone(),
                    None => ops[3].trim().to_string(),
                };
                if let Some(pc) = ptr_env.get(&c_ssa).cloned() {
                    let np = PtrInfo {
                        space: pc.space,
                        buffer: pc.buffer,
                        byte_offset: SymExpr::add(pc.byte_offset, prod),
                        byte_len: pc.byte_len,
                        elem_bytes: pc.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&[]),
                    });
                } else {
                    let ec = parse_atom_sym(&ops[3], &sst.use_map, contract, arch);
                    let sum_raw = SymExpr::add(prod, ec);
                    let expr = if mnem.starts_with("mad.lo.")
                        && (mnem.contains(".s32") || mnem.contains(".u32"))
                    {
                        let sgn = mnem.contains(".s32");
                        let site = format!("ptx:{}:{}", mnem, dst);
                        narrow_env.insert(dst.clone(), (sum_raw.clone(), 32, sgn, site.clone()));
                        SymExpr::NarrowCast {
                            expr: Box::new(sum_raw),
                            bits: 32,
                            signed: sgn,
                            site,
                        }
                    } else {
                        sum_raw
                    };
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&[]),
                    });
                }
                continue;
            }

            if mnem.starts_with("shl.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let sh_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if let SymExpr::Const(sh) = sh_e {
                    if sh >= 0 && sh < 63 {
                        let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                        let is_w64 = mnem.contains(".b64")
                            || mnem.contains(".u64")
                            || mnem.contains(".s64");
                        if is_w64 {
                            if let Some(a_ssa) = sst.use_map.get(ops[1].trim()) {
                                if let Some((n_expr, bits, sgn, site)) = narrow_env.get(a_ssa) {
                                    if *bits <= 32 {
                                        bb_insts.push(CfgInst::CastCheck {
                                            site: site.clone(),
                                            expr: n_expr.clone(),
                                            bits: 32,
                                            signed: *sgn,
                                            inst_guard: inst_guard.clone(),
                                            uses: collect_uses(&pred_regs),
                                        });
                                    }
                                }
                            }
                        }
                        let raw_sh = SymExpr::mul(ea, SymExpr::Const(1i64 << sh));
                        let expr = if mnem.contains(".b32")
                            || mnem.contains(".u32")
                            || mnem.contains(".s32")
                        {
                            let sgn = mnem.contains(".s32");
                            let site = format!("ptx:{}:{}", mnem, dst);
                            narrow_env.insert(dst.clone(), (raw_sh.clone(), 32, sgn, site.clone()));
                            SymExpr::NarrowCast {
                                expr: Box::new(raw_sh),
                                bits: 32,
                                signed: sgn,
                                site,
                            }
                        } else {
                            raw_sh
                        };
                        sym_preview.insert(dst.clone(), expr.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr,
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: SymExpr::UnknownVal(p.raw_text.clone()),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("shr.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let sh_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if let SymExpr::Const(sh) = sh_e {
                    if sh >= 0 && sh < 63 {
                        let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                        let expr = SymExpr::FloorDiv(Box::new(ea), 1i64 << sh);
                        sym_preview.insert(dst.clone(), expr.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr,
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                let dyn_shr = SymExpr::Var(format!("__f2i_shr_{}", dst));
                sym_preview.insert(dst.clone(), dyn_shr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: dyn_shr,
                    uses: pred_regs.clone(),
                });
                continue;
            }

            if mnem.starts_with("div.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let den_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if !matches!(den_e, SymExpr::Const(d) if d > 0) {
                    bb_insts.push(CfgInst::CastCheck {
                        site: format!("ptx:{}:{}", mnem, dst),
                        expr: den_e.clone(),
                        bits: 0,
                        signed: true,
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                let expr = match den_e {
                    SymExpr::Const(den) if den > 0 => SymExpr::FloorDiv(Box::new(ea), den),
                    SymExpr::Const(0) => SymExpr::Const(0),
                    SymExpr::Const(_) => SymExpr::UnknownVal(p.raw_text.clone()),
                    other => SymExpr::SymDiv(Box::new(ea), Box::new(other)),
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("rem.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let den_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if !matches!(den_e, SymExpr::Const(d) if d > 0) {
                    bb_insts.push(CfgInst::CastCheck {
                        site: format!("ptx:{}:{}", mnem, dst),
                        expr: den_e.clone(),
                        bits: 0,
                        signed: true,
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                let expr = match den_e {
                    SymExpr::Const(den) if den > 0 => SymExpr::Mod(Box::new(ea), den),
                    SymExpr::Const(0) => SymExpr::Const(0),
                    SymExpr::Const(_) => SymExpr::UnknownVal(p.raw_text.clone()),
                    other => SymExpr::SymMod(Box::new(ea), Box::new(other)),
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if (mnem.starts_with("max.") || mnem.starts_with("min."))
                && !mnem.contains(".f")
                && ops.len() >= 3
            {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let cmp_op = if mnem.starts_with("max.") {
                    CmpOp::Ge
                } else {
                    CmpOp::Le
                };
                let expr = SymExpr::Ite {
                    cond: Box::new(BoolExpr::Cmp {
                        op: cmp_op,
                        lhs: Box::new(ea.clone()),
                        rhs: Box::new(eb.clone()),
                    }),
                    then_val: Box::new(ea),
                    else_val: Box::new(eb),
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("and.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let expr = SymExpr::BitAnd(Box::new(ea), Box::new(eb));
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("xor.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let expr = SymExpr::BitXor(Box::new(ea), Box::new(eb));
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("bfe.") && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let ex = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let epos = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let elen = parse_atom_sym(&ops[3], &sst.use_map, contract, arch);
                let expr = match (epos, elen) {
                    (SymExpr::Const(pos), SymExpr::Const(len))
                        if (0..62).contains(&pos) && (1..62).contains(&len) =>
                    {
                        let shifted = if pos == 0 {
                            ex
                        } else {
                            SymExpr::FloorDiv(Box::new(ex), 1i64 << pos)
                        };
                        SymExpr::Mod(Box::new(shifted), 1i64 << len)
                    }
                    _ => SymExpr::UnknownVal(p.raw_text.clone()),
                };
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("not.b") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let expr = SymExpr::sub(SymExpr::Const(-1), ea);
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("elect.sync") && !ops.is_empty() {
                let d0 = ops[0].trim();
                for sub in d0.split('|') {
                    let st = sub.trim();
                    if is_reg_token(st) {
                        let d_ssa = get_def(st);
                        if st.starts_with("%p") {
                            bb_insts.push(CfgInst::AssignBool {
                                dst: d_ssa,
                                expr: BoolExpr::Cmp {
                                    op: CmpOp::Eq,
                                    lhs: Box::new(SymExpr::Mod(
                                        Box::new(SymExpr::Var("tid".to_string())),
                                        arch.warp_threads.max(1),
                                    )),
                                    rhs: Box::new(SymExpr::Const(0)),
                                },
                                uses: Vec::new(),
                            });
                        } else {
                            bb_insts.push(CfgInst::AssignSym {
                                dst: d_ssa,
                                expr: SymExpr::Const(0),
                                uses: Vec::new(),
                            });
                        }
                    }
                }
                continue;
            }

            if mnem.starts_with("cvt.") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                if (mnem.contains(".s32.f32") || mnem.contains(".u32.f32")) && ops.len() == 2 {
                    let expr = SymExpr::Var(format!("__f2i_{}", dst));
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: pred_regs.clone(),
                    });
                    continue;
                }
                if mnem.contains(".f16")
                    || mnem.contains(".bf16")
                    || mnem.contains(".f32")
                    || mnem.contains(".f64")
                    || mnem.contains(".tf32")
                    || mnem.contains(".e4m3")
                    || mnem.contains(".e5m2")
                {
                    let m_parts: Vec<&str> = mnem.split('.').collect();
                    let src_ty = m_parts.last().copied().map_or("", |v| v);
                    let dst_ty = if m_parts.len() >= 2 {
                        m_parts[m_parts.len() - 2]
                    } else {
                        ""
                    };
                    let src_is_int = matches!(
                        src_ty,
                        "s8" | "u8" | "s16" | "u16" | "s32" | "u32" | "s64" | "u64"
                    );
                    if src_is_int {
                        let se = parse_atom_sym(ops[1].trim(), &sst.use_map, contract, arch);
                        let se_resolved = match &se {
                            SymExpr::Var(vn) => match sym_preview.get(vn) {
                                Some(prev) => prev.clone(),
                                None => se,
                            },
                            _ => se,
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::FromInt(se_resolved),
                            uses: collect_uses(&[]),
                        });
                    } else {
                        let src_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::Const(ops[1].trim().to_string()),
                        };
                        let cvt_op = if dst_ty.contains("e4m3") && !mnem.contains("satfinite") {
                            "trunc_fp8_e4m3"
                        } else {
                            "copy"
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Unary {
                                op: cvt_op.to_string(),
                                arg: Box::new(src_v),
                            },
                            uses: collect_uses(&[]),
                        });
                    }
                    continue;
                }
                let src_raw = ops[1].trim();
                let src_ssa = match sst.use_map.get(src_raw) {
                    Some(s) => s.clone(),
                    None => src_raw.to_string(),
                };
                if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&[]),
                    });
                    continue;
                }
                let inner = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                if mnem.starts_with("cvt.s64.s32") || mnem.starts_with("cvt.u64.u32") {
                    let sgn = mnem.contains(".s32");
                    let check_e = match narrow_env.get(&src_ssa) {
                        Some((ne, _, _, _)) => ne.clone(),
                        None => inner.clone(),
                    };
                    bb_insts.push(CfgInst::CastCheck {
                        site: format!("ptx:{}:{}", mnem, dst),
                        expr: check_e,
                        bits: 32,
                        signed: sgn,
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: inner,
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("setp.") && ops.len() >= 3 {
                let parts: Vec<&str> = mnem.split('.').collect();
                let dst = get_def(&ops[0]);
                if parts.len() < 2 {
                    bb_insts.push(CfgInst::AssignBool {
                        dst,
                        expr: BoolExpr::UnknownPred(p.raw_text.clone()),
                        uses: collect_uses(&[]),
                    });
                    continue;
                }
                match CmpOp::from_token(parts[1]) {
                    Err(_) => {
                        bb_insts.push(CfgInst::AssignBool {
                            dst,
                            expr: BoolExpr::UnknownPred(p.raw_text.clone()),
                            uses: collect_uses(&[]),
                        });
                    }
                    Ok(cmp_op) => {
                        let lhs_e = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                        let rhs_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                        let lhs_is_tid = match &lhs_e {
                            SymExpr::Var(vn) => {
                                vn == "tid"
                                    || sym_preview.get(vn) == Some(&SymExpr::Var("tid".to_string()))
                            }
                            _ => false,
                        };
                        if lhs_is_tid {
                            if let SymExpr::Const(cv) = rhs_e {
                                if (cmp_op == CmpOp::Ge || cmp_op == CmpOp::Gt) && cv >= 128 {
                                    wg_pred_unit.insert(dst.clone(), "WARP_GROUP_1".to_string());
                                } else if (cmp_op == CmpOp::Lt
                                    || cmp_op == CmpOp::Le
                                    || cmp_op == CmpOp::Eq)
                                    && cv <= 128
                                {
                                    wg_pred_unit.insert(dst.clone(), "WARP_GROUP_0".to_string());
                                }
                            }
                        }
                        let mut bexpr = BoolExpr::Cmp {
                            op: cmp_op,
                            lhs: Box::new(lhs_e),
                            rhs: Box::new(rhs_e),
                        };
                        if ops.len() >= 4 && parts.len() >= 4 {
                            let c_ssa = match sst.use_map.get(ops[3].trim()) {
                                Some(s) => BoolExpr::Var(s.clone()),
                                None => BoolExpr::Lit(true),
                            };
                            if parts[2] == "and" {
                                bexpr = BoolExpr::And(Box::new(bexpr), Box::new(c_ssa));
                            } else if parts[2] == "or" {
                                bexpr = BoolExpr::Or(Box::new(bexpr), Box::new(c_ssa));
                            }
                        }
                        let lhs_raw = ops[1].trim();
                        let rhs_raw = ops[2].trim();
                        let lhs_ssa = match sst.use_map.get(lhs_raw) {
                            Some(s) => s.clone(),
                            None => lhs_raw.to_string(),
                        };
                        if mnem.contains(".f32") || mnem.contains(".f16") || mnem.contains(".bf16") {
                            if rhs_raw.eq_ignore_ascii_case("0fff800000") || rhs_raw == "-8388608" {
                                if cmp_op == CmpOp::Eq {
                                    fp_pred_guards.insert(dst.clone(), format!("eq_neginf:{}", lhs_ssa));
                                } else if cmp_op == CmpOp::Ne {
                                    fp_pred_guards.insert(dst.clone(), format!("ne_neginf:{}", lhs_ssa));
                                }
                            } else if rhs_raw.eq_ignore_ascii_case("0f00000000")
                                || rhs_raw.eq_ignore_ascii_case("0f80000000")
                                || rhs_raw == "0"
                            {
                                if cmp_op == CmpOp::Eq {
                                    fp_pred_guards.insert(dst.clone(), format!("eq_zero:{}", lhs_ssa));
                                } else if cmp_op == CmpOp::Ne {
                                    fp_pred_guards.insert(dst.clone(), format!("ne_zero:{}", lhs_ssa));
                                }
                            }
                        } else if mnem.contains(".u32")
                            && cmp_op == CmpOp::Lt
                            && rhs_raw == "2139095040"
                        {
                            fp_pred_guards.insert(dst.clone(), format!("isfinite_pos:{}", lhs_ssa));
                        }
                        bb_insts.push(CfgInst::AssignBool {
                            dst,
                            expr: bexpr,
                            uses: collect_uses(&[]),
                        });
                    }
                }
                continue;
            }

            if mnem.starts_with("fence.proxy.async") {
                proxy_fenced = true;
                op_counter += 1;
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::ProxyFence,
                    src_unit: unit_hint.clone(),
                    dst_unit: unit_hint,
                    channel: "proxy_async".to_string(),
                    slot_index: None,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("bar.sync") {
                op_counter += 1;
                let bar_id = ops
                    .first()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .map_or(0, |v| v);
                let sync_units = ["WARP_GROUP_0", "WARP_GROUP_1", "TMA_ENGINE"];
                for ua in &sync_units {
                    for ub in &sync_units {
                        bb_insts.push(CfgInst::SyncEvent {
                            op_id: op_counter,
                            kind: SyncKind::Barrier,
                            src_unit: (*ua).to_string(),
                            dst_unit: (*ub).to_string(),
                            channel: format!("bar_{}", bar_id),
                            slot_index: None,
                            sem_class: "named_barrier".to_string(),
                            flag_id: bar_id,
                            mode_id: 0,
                            explicit_lag: 0,
                            inst_guard: BoolExpr::Lit(true),
                            uses: Vec::new(),
                        });
                    }
                }
                continue;
            }

            if mnem.starts_with("griddepcontrol")
                || mnem.starts_with("nanosleep")
                || mnem == "trap"
                || mnem.starts_with("bar.warp.sync")
                || mnem.starts_with("fence.mbarrier_init")
                || mnem.starts_with("prefetch.")
                || mnem.starts_with("setmaxnreg.")
                || mnem.starts_with("wgmma.fence")
                || mnem.starts_with("wgmma.commit_group")
                || mnem.starts_with("wgmma.wait_group")
                || mnem.starts_with("tcgen05.alloc")
                || mnem.starts_with("tcgen05.dealloc")
                || mnem.starts_with("tcgen05.fence")
                || mnem.starts_with("tcgen05.wait")
                || mnem.starts_with("mbarrier.init")
                || mnem.starts_with("cp.async.commit_group")
                || mnem.starts_with("cp.async.bulk.commit_group")
            {
                continue;
            }

            if mnem.starts_with("tcgen05.ld.") {
                for d_ssa in sst.def_map.values() {
                    bb_insts.push(CfgInst::OpaqueCompute {
                        dst: Some(d_ssa.clone()),
                        mnemonic: mnem.to_string(),
                        uses: collect_uses(&[]),
                    });
                }
                continue;
            }

            if mnem.starts_with("tcgen05.commit") && !ops.is_empty() {
                let (mbar_done, done_slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                op_counter += 1;
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Signal,
                    src_unit: "TCGEN05_ENGINE".to_string(),
                    dst_unit: "TMA_ENGINE".to_string(),
                    channel: mbar_done,
                    slot_index: done_slot,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: -1,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("cp.async.wait_group")
                || mnem.starts_with("cp.async.bulk.wait_group")
            {
                op_counter += 1;
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Barrier,
                    src_unit: "TMA_ENGINE".to_string(),
                    dst_unit: unit_hint,
                    channel: "cp_async_group".to_string(),
                    slot_index: None,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: 0,
                    inst_guard: BoolExpr::Lit(true),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("cp.async.mbarrier.arrive") {
                op_counter += 1;
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Signal,
                    src_unit: "TMA_ENGINE".to_string(),
                    dst_unit: "WARP_GROUP_0".to_string(),
                    channel: chan,
                    slot_index: slot,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: 0,
                    inst_guard: BoolExpr::Lit(true),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if mnem.starts_with("mbarrier.arrive") {
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                if mnem.contains("expect_tx") {
                    if saw_inline_mbar_tx {
                        saw_inline_mbar_tx = false;
                        op_counter += 1;
                        let consumer_eng = if chan.contains("full") {
                            if arch.units.iter().any(|u| u == "TCGEN05_ENGINE") {
                                "TCGEN05_ENGINE".to_string()
                            } else {
                                "WGMMA_ENGINE".to_string()
                            }
                        } else {
                            unit_hint.clone()
                        };
                        bb_insts.push(CfgInst::SyncEvent {
                            op_id: op_counter,
                            kind: SyncKind::Signal,
                            src_unit: "TMA_ENGINE".to_string(),
                            dst_unit: consumer_eng,
                            channel: chan,
                            slot_index: slot,
                            sem_class: "mbarrier".to_string(),
                            flag_id: 0,
                            mode_id: 0,
                            explicit_lag: 0,
                            inst_guard,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let tx_bytes = ops
                        .last()
                        .filter(|o| !o.contains('['))
                        .map(|o| parse_atom_sym(o, &sst.use_map, contract, arch));
                    pending_expect_tx = Some((chan, slot, tx_bytes));
                    continue;
                }
                op_counter += 1;
                let lag = if chan.contains("empty") { -1 } else { 0 };
                let (src_u, dst_u) = if chan.contains("empty") {
                    let consumer_eng = if arch.units.iter().any(|u| u == "TCGEN05_ENGINE") {
                        "TCGEN05_ENGINE".to_string()
                    } else if arch.units.iter().any(|u| u == "WGMMA_ENGINE") {
                        "WGMMA_ENGINE".to_string()
                    } else {
                        unit_hint.clone()
                    };
                    (consumer_eng, "TMA_ENGINE".to_string())
                } else if chan.contains("full") {
                    (unit_hint.clone(), "TCGEN05_ENGINE".to_string())
                } else {
                    (unit_hint.clone(), unit_hint.clone())
                };
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Signal,
                    src_unit: src_u,
                    dst_unit: dst_u,
                    channel: chan,
                    slot_index: slot,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: lag,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("mbarrier.try_wait")
                || mnem.starts_with("mbarrier.test_wait")
                || mnem.starts_with("mbarrier.pending_count")
            {
                if !ops.is_empty() && !ops[0].contains('[') && is_reg_token(&ops[0]) {
                    let dst_p = get_def(&ops[0]);
                    bb_insts.push(CfgInst::AssignBool {
                        dst: dst_p,
                        expr: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                }
                op_counter += 1;
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let lag = if chan.contains("empty") { -1 } else { 0 };
                let (src_u, dst_u) = if chan.contains("empty") {
                    let consumer_eng = if arch.units.iter().any(|u| u == "TCGEN05_ENGINE") {
                        "TCGEN05_ENGINE".to_string()
                    } else {
                        "WGMMA_ENGINE".to_string()
                    };
                    (consumer_eng, "TMA_ENGINE".to_string())
                } else if chan.contains("full") {
                    let consumer_eng = if arch.units.iter().any(|u| u == "TCGEN05_ENGINE") {
                        "TCGEN05_ENGINE".to_string()
                    } else {
                        "WGMMA_ENGINE".to_string()
                    };
                    ("TMA_ENGINE".to_string(), consumer_eng)
                } else {
                    ("TMA_ENGINE".to_string(), unit_hint.clone())
                };
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Wait,
                    src_unit: src_u,
                    dst_unit: dst_u,
                    channel: chan,
                    slot_index: slot,
                    sem_class: "mbarrier".to_string(),
                    flag_id: 0,
                    mode_id: 0,
                    explicit_lag: lag,
                    inst_guard: BoolExpr::Lit(true),
                    uses: collect_uses(&[]),
                });
                continue;
            }

            if (mnem.starts_with("cp.async.bulk")
                || mnem.starts_with("cp.reduce.async.bulk")
                || mnem.starts_with("cp.async.cg")
                || mnem.starts_with("cp.async.ca"))
                && ops.len() >= 2
            {
                let dst_ptr = resolve_mem_operand(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let src_ptr = resolve_mem_operand(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let smem_align = arch
                    .sram_alignment("smem")
                    .map_or(arch.dma_min_granularity_bytes, |a| a);
                let is_tensor_bulk = mnem.starts_with("cp.async.bulk.tensor")
                    || mnem.starts_with("cp.reduce.async.bulk.tensor");
                let mut expect_bytes_opt = pending_expect_tx
                    .as_ref()
                    .and_then(|(_, _, b_opt)| b_opt.clone());
                if expect_bytes_opt.is_none()
                    && mnem.contains("mbarrier::complete_tx")
                    && ops.len() >= 3
                    && ops[2].contains('[')
                {
                    let (target_chan, target_slot) = resolve_mbar_channel_and_slot(
                        &ops[2..3],
                        &sst.use_map,
                        &ptr_env,
                        &shared_buffers,
                        contract,
                        arch,
                    );
                    let mut fwd_sym = sym_preview.clone();
                    for nxt in &ssa_blocks[bb].stmts[stmt_idx + 1..] {
                        let np = &payloads[nxt.payload_id];
                        let nmn = np.mnemonic.as_str();
                        if nmn.starts_with("mov.") && np.ops.len() >= 2 {
                            let ndst = match nxt.def_map.get(&np.ops[0]) {
                                Some(s) => s.clone(),
                                None => np.ops[0].clone(),
                            };
                            let nval = parse_atom_sym(&np.ops[1], &nxt.use_map, contract, arch);
                            let nres = match &nval {
                                SymExpr::Var(vn) => match fwd_sym.get(vn) {
                                    Some(prev) => prev.clone(),
                                    None => nval,
                                },
                                _ => nval,
                            };
                            fwd_sym.insert(ndst, nres);
                        } else if nmn.starts_with("mbarrier.arrive") && nmn.contains("expect_tx") {
                            let (nchan, nslot) = resolve_mbar_channel_and_slot(
                                &np.ops,
                                &nxt.use_map,
                                &ptr_env,
                                &shared_buffers,
                                contract,
                                arch,
                            );
                            if nchan == target_chan && nslot == target_slot {
                                if let Some(last_op) = np.ops.last().filter(|o| !o.contains('[')) {
                                    let raw_tx = parse_atom_sym(last_op, &nxt.use_map, contract, arch);
                                    let res_tx = match &raw_tx {
                                        SymExpr::Var(vn) => match fwd_sym.get(vn) {
                                            Some(prev) => prev.clone(),
                                            None => raw_tx,
                                        },
                                        _ => raw_tx,
                                    };
                                    expect_bytes_opt = Some(res_tx);
                                }
                                break;
                            }
                        }
                    }
                }
                let contract_slice_opt = src_ptr
                    .as_ref()
                    .filter(|p| p.space == "gm")
                    .or_else(|| dst_ptr.as_ref().filter(|p| p.space == "gm"))
                    .and_then(|gp| contract.tensors.get(&gp.buffer))
                    .and_then(|tb| tb.logical_slice_bytes_per_block_expr.as_ref())
                    .and_then(|es| kverify_ir::expr::parse_contract_expr(es).ok());
                let nbytes = if is_tensor_bulk {
                    if let Some(cs) = contract_slice_opt {
                        cs
                    } else if let Some(eb) = expect_bytes_opt {
                        eb
                    } else {
                        SymExpr::Const(smem_align)
                    }
                } else if ops.len() >= 3 && !ops[2].contains('[') {
                    parse_atom_sym(&ops[2], &sst.use_map, contract, arch)
                } else if let Some(eb) = expect_bytes_opt {
                    eb
                } else {
                    bb_insts.push(CfgInst::UnsupportedEffect {
                        reason: format!(
                            "Asynchronous copy without explicit byte length or expect_tx in '{}'",
                            p.raw_text
                        ),
                    });
                    continue;
                };
                units_used.insert("TMA_ENGINE".to_string());
                let is_bulk = mnem.starts_with("cp.async.bulk")
                    || mnem.starts_with("cp.reduce.async.bulk");
                let cp_align = if is_bulk || mnem.starts_with("cp.async.cg") {
                    smem_align
                } else {
                    match &nbytes {
                        SymExpr::Const(v) if *v == 4 || *v == 8 || *v == smem_align => *v,
                        _ => 4,
                    }
                };
                let fenced_flag = if is_bulk { proxy_fenced } else { true };
                if let Some(sp) = src_ptr {
                    if !(is_tensor_bulk && sp.space == "gm") {
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: "TMA_ENGINE".to_string(),
                            kind: MemKind::Read,
                            space: sp.space.clone(),
                            buffer: sp.buffer,
                            logical_lo: sp.byte_offset.clone(),
                            logical_hi: SymExpr::add(sp.byte_offset.clone(), nbytes.clone()),
                            physical_lo: sp.byte_offset.clone(),
                            physical_hi: SymExpr::add(sp.byte_offset, nbytes.clone()),
                            alignment_req: if sp.space != "gm" { cp_align } else { 4 },
                            inst_guard: inst_guard.clone(),
                            dcci_covered: false,
                            proxy_fenced: fenced_flag,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                    }
                }
                if let Some(dp) = dst_ptr {
                    if !(is_tensor_bulk && dp.space == "gm") {
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: "TMA_ENGINE".to_string(),
                            kind: MemKind::Write,
                            space: dp.space.clone(),
                            buffer: dp.buffer,
                            logical_lo: dp.byte_offset.clone(),
                            logical_hi: SymExpr::add(dp.byte_offset.clone(), nbytes.clone()),
                            physical_lo: dp.byte_offset.clone(),
                            physical_hi: SymExpr::add(dp.byte_offset, nbytes),
                            alignment_req: if dp.space != "gm" { cp_align } else { 4 },
                            inst_guard: inst_guard.clone(),
                            dcci_covered: false,
                            proxy_fenced: fenced_flag,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                    }
                }
                if mnem.contains("mbarrier::complete_tx")
                    && pending_expect_tx.is_none()
                    && ops.len() >= 3
                    && ops[2].contains('[')
                {
                    saw_inline_mbar_tx = true;
                }
                if let Some((mbar_chan, mbar_slot, _)) = pending_expect_tx.take() {
                    op_counter += 1;
                    let consumer_eng = if mbar_chan.contains("full") {
                        if arch.units.iter().any(|u| u == "TCGEN05_ENGINE") {
                            "TCGEN05_ENGINE".to_string()
                        } else {
                            "WGMMA_ENGINE".to_string()
                        }
                    } else {
                        unit_hint.clone()
                    };
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: SyncKind::Signal,
                        src_unit: "TMA_ENGINE".to_string(),
                        dst_unit: consumer_eng,
                        channel: mbar_chan,
                        slot_index: mbar_slot,
                        sem_class: "mbarrier".to_string(),
                        flag_id: 0,
                        mode_id: 0,
                        explicit_lag: 0,
                        inst_guard,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if (mnem.starts_with("tcgen05.mma") || mnem.starts_with("wgmma.mma_async"))
                && ops.len() >= 2
            {
                let eng = if mnem.starts_with("tcgen05") {
                    "TCGEN05_ENGINE".to_string()
                } else {
                    "WGMMA_ENGINE".to_string()
                };
                units_used.insert(eng.clone());
                let smem_ptr = resolve_mem_operand(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let smem_align = arch
                    .sram_alignment("smem")
                    .map_or(arch.dma_min_granularity_bytes, |a| a);
                let nbytes = if ops.len() >= 3 {
                    parse_atom_sym(&ops[2], &sst.use_map, contract, arch)
                } else {
                    SymExpr::Const(smem_align)
                };
                if let Some(sp) = smem_ptr {
                    op_counter += 1;
                    bb_insts.push(CfgInst::MemAccess {
                        op_id: op_counter,
                        unit: eng.clone(),
                        kind: MemKind::Read,
                        space: sp.space,
                        buffer: sp.buffer,
                        logical_lo: sp.byte_offset.clone(),
                        logical_hi: SymExpr::add(sp.byte_offset.clone(), nbytes.clone()),
                        physical_lo: sp.byte_offset.clone(),
                        physical_hi: SymExpr::add(sp.byte_offset, nbytes),
                        alignment_req: smem_align,
                        inst_guard: inst_guard.clone(),
                        dcci_covered: false,
                        proxy_fenced,
                        value_expr: None,
                        uses: collect_uses(&pred_regs),
                        val_uses: Vec::new(),
                    });
                }
                if ops.len() >= 4 && ops[3].contains('[') {
                    let (mbar_done, done_slot) = resolve_mbar_channel_and_slot(
                        &ops[3..4],
                        &sst.use_map,
                        &ptr_env,
                        &shared_buffers,
                        contract,
                        arch,
                    );
                    op_counter += 1;
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: SyncKind::Signal,
                        src_unit: eng,
                        dst_unit: "TMA_ENGINE".to_string(),
                        channel: mbar_done,
                        slot_index: done_slot,
                        sem_class: "mbarrier".to_string(),
                        flag_id: 0,
                        mode_id: 0,
                        explicit_lag: -1,
                        inst_guard,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("stmatrix.") && mnem.contains(".shared") && ops.len() >= 2 {
                units_used.insert(unit_hint.clone());
                match resolve_mem_operand(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                ) {
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved pointer in '{}'", p.raw_text),
                        });
                    }
                    Some(pi) => {
                        let smem_align = arch
                            .sram_alignment(&pi.space)
                            .map_or(arch.dma_min_granularity_bytes, |a| a);
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: unit_hint,
                            kind: MemKind::Write,
                            space: pi.space,
                            buffer: pi.buffer,
                            logical_lo: pi.byte_offset.clone(),
                            logical_hi: SymExpr::add(
                                pi.byte_offset.clone(),
                                SymExpr::Const(smem_align),
                            ),
                            physical_lo: pi.byte_offset.clone(),
                            physical_hi: SymExpr::add(pi.byte_offset, SymExpr::Const(smem_align)),
                            alignment_req: smem_align,
                            inst_guard,
                            dcci_covered: false,
                            proxy_fenced,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                        proxy_fenced = false;
                    }
                }
                continue;
            }

            if (mnem.starts_with("atom.shared") || mnem.starts_with("atom.global")) && ops.len() >= 2 {
                let addr_idx = if ops[0].contains('[') { 0 } else { 1 };
                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                if !ops[0].contains('[') {
                    for d_ssa in sst.def_map.values() {
                        bb_insts.push(CfgInst::AssignSym {
                            dst: d_ssa.clone(),
                            expr: SymExpr::Const(0),
                            uses: Vec::new(),
                        });
                    }
                }
                if addr_idx < ops.len() {
                    if let Some(pi) = resolve_mem_operand(
                        &ops[addr_idx],
                        &sst.use_map,
                        &ptr_env,
                        &shared_buffers,
                        contract,
                        arch,
                    ) {
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: unit_hint,
                            kind: MemKind::Read,
                            space: pi.space,
                            buffer: pi.buffer,
                            logical_lo: pi.byte_offset.clone(),
                            logical_hi: SymExpr::add(pi.byte_offset.clone(), SymExpr::Const(width)),
                            physical_lo: pi.byte_offset.clone(),
                            physical_hi: SymExpr::add(pi.byte_offset, SymExpr::Const(width)),
                            alignment_req: width.min(8),
                            inst_guard,
                            dcci_covered: false,
                            proxy_fenced,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                    }
                }
                continue;
            }

            if (mnem.starts_with("ld.global") || mnem.starts_with("ld.shared")) && ops.len() >= 2 {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let dst_list: Vec<String> = d0
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| is_reg_token(s))
                    .map(|s| get_def(s))
                    .collect();
                let dst = match dst_list.first() {
                    Some(d) => d.clone(),
                    None => get_def(&ops[0]),
                };
                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                match resolve_mem_operand(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                ) {
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved pointer in '{}'", p.raw_text),
                        });
                    }
                    Some(pi) => {
                        let align_w = match arch.sram_pools.get(&pi.space) {
                            Some(pool) if mnem.contains(".bulk") => pool.alignment_bytes,
                            _ => width,
                        };
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: unit_hint,
                            kind: MemKind::Read,
                            space: pi.space.clone(),
                            buffer: pi.buffer.clone(),
                            logical_lo: pi.byte_offset.clone(),
                            logical_hi: SymExpr::add(pi.byte_offset.clone(), SymExpr::Const(width)),
                            physical_lo: pi.byte_offset.clone(),
                            physical_hi: SymExpr::add(
                                pi.byte_offset.clone(),
                                SymExpr::Const(width),
                            ),
                            alignment_req: align_w,
                            inst_guard,
                            dcci_covered: false,
                            proxy_fenced,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                        let has_idx_dom = contract
                            .tensors
                            .get(&pi.buffer)
                            .and_then(|t| t.index_domain.as_ref())
                            .is_some();
                        if has_idx_dom {
                            let all_dsts = if dst_list.is_empty() { vec![dst] } else { dst_list };
                            let n_lanes = (all_dsts.len() as i64).max(1);
                            let lane_step = (width / n_lanes).max(1);
                            for (lane_k, d_each) in all_dsts.into_iter().enumerate() {
                                let lane_off = SymExpr::add(
                                    pi.byte_offset.clone(),
                                    SymExpr::Const((lane_k as i64) * lane_step),
                                );
                                bb_insts.push(CfgInst::AssignSym {
                                    dst: d_each,
                                    expr: SymExpr::UninterpretedLoad {
                                        tensor: pi.buffer.clone(),
                                        index: Box::new(lane_off),
                                    },
                                    uses: collect_uses(&[]),
                                });
                            }
                        } else {
                            let all_dsts = if dst_list.is_empty() { vec![dst] } else { dst_list };
                            let raw_d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                            let orig_dsts: Vec<&str> = raw_d0
                                .split(',')
                                .map(|s| s.trim())
                                .filter(|s| is_reg_token(s))
                                .collect();
                            for (d_idx, d_each) in all_dsts.into_iter().enumerate() {
                                let base_in = ValueExpr::Input {
                                    tensor: pi.buffer.clone(),
                                    byte_offset: pi.byte_offset.clone(),
                                };
                                let val = if sst.pred_reg.is_some() {
                                    let prev_opt = orig_dsts
                                        .get(d_idx)
                                        .and_then(|od| sst.use_map.get(*od))
                                        .cloned();
                                    match prev_opt {
                                        Some(prev_ssa) => ValueExpr::Binary {
                                            op: "pad_merge".to_string(),
                                            lhs: Box::new(base_in),
                                            rhs: Box::new(ValueExpr::Var(prev_ssa)),
                                            commutative: false,
                                        },
                                        None => base_in,
                                    }
                                } else {
                                    base_in
                                };
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: d_each,
                                    val,
                                    uses: collect_uses(&[]),
                                });
                            }
                        }
                    }
                }
                continue;
            }

            if (mnem.starts_with("st.global") || mnem.starts_with("st.shared")) && ops.len() >= 2 {
                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                match resolve_mem_operand(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                ) {
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved pointer in '{}'", p.raw_text),
                        });
                    }
                    Some(pi) => {
                        let raw_st_v = ops[1].trim();
                        let inner_st = raw_st_v.trim_matches(|c| c == '{' || c == '}').trim();
                        let st_toks: Vec<&str> = inner_st
                            .split(',')
                            .map(|s| s.trim())
                            .filter(|s| !s.is_empty())
                            .collect();
                        let mut val_uses_vec: Vec<String> = Vec::new();
                        let mut lane_exprs: Vec<ValueExpr> = Vec::new();
                        for tk in &st_toks {
                            if let Some(sv) = sst.use_map.get(*tk) {
                                if !val_uses_vec.contains(sv) {
                                    val_uses_vec.push(sv.clone());
                                }
                                lane_exprs.push(ValueExpr::Var(sv.clone()));
                            } else if tk.parse::<i64>().is_ok() || tk.starts_with("0f") || tk.starts_with("0F") {
                                lane_exprs.push(ValueExpr::Const((*tk).to_string()));
                            }
                        }
                        let v_expr = if lane_exprs.is_empty() {
                            None
                        } else {
                            let mut iter_l = lane_exprs.into_iter();
                            let first_l = iter_l.next();
                            match first_l {
                                None => None,
                                Some(mut acc_l) => {
                                    for nxt_l in iter_l {
                                        acc_l = ValueExpr::Binary {
                                            op: "vec_pack".to_string(),
                                            lhs: Box::new(acc_l),
                                            rhs: Box::new(nxt_l),
                                            commutative: false,
                                        };
                                    }
                                    Some(acc_l)
                                }
                            }
                        };
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: unit_hint,
                            kind: MemKind::Write,
                            space: pi.space,
                            buffer: pi.buffer,
                            logical_lo: pi.byte_offset.clone(),
                            logical_hi: SymExpr::add(pi.byte_offset.clone(), SymExpr::Const(width)),
                            physical_lo: pi.byte_offset.clone(),
                            physical_hi: SymExpr::add(pi.byte_offset, SymExpr::Const(width)),
                            alignment_req: width,
                            inst_guard,
                            dcci_covered: false,
                            proxy_fenced,
                            value_expr: v_expr,
                            uses: {
                                let mut addr_u = Vec::new();
                                for r in extract_bracket_regs(&ops[0], &shared_buffers, contract) {
                                    if let Some(sr) = sst.use_map.get(&r) {
                                        addr_u.push(sr.clone());
                                    }
                                }
                                for pr in &pred_regs {
                                    if !addr_u.contains(pr) {
                                        addr_u.push(pr.clone());
                                    }
                                }
                                addr_u
                            },
                            val_uses: val_uses_vec,
                        });
                        if mnem.starts_with("st.shared") {
                            proxy_fenced = false;
                        }
                    }
                }
                continue;
            }

            bb_insts.push(CfgInst::UnsupportedEffect {
                reason: format!("Unrecognized PTX instruction: {}", mnem),
            });
        }

        proxy_fence_out[bb] = proxy_fenced;
        cfg_blocks[bb].insts = bb_insts;
    }

    let mut prog = CfgProgram {
        name: kernel_name,
        frontend: "ptx".to_string(),
        entry: 0,
        blocks: cfg_blocks,
        units_used,
        structured_loops: Vec::new(),
    };
    prog.recompute_cfg_edges();
    Ok(prog)
}
