mod division;
use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiBindingMode, KernelContract, LaunchAxisSpec, LaunchGridSpec};
use kverify_core::report::{AbiParamBinding, IrSiteRecord, SourceLocation};
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, CoreRole, IrLocationTable, LaunchRequirements,
    LifecycleKind, MemKind, PtrInfo, SyncKind, Terminator, TmaTransferRecord,
};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{collect_sym_vars, BoolExpr, CmpOp, SymExpr, ValueExpr};

use crate::ssa_builder::{build_cytron_ssa, RawBlock, RawStmt, RawTerm};

#[derive(Debug, Clone)]
struct PtxLineOrigin {
    ir_line: usize,
    ir_col: Option<usize>,
    source: Option<SourceLocation>,
    inlined_at: Vec<SourceLocation>,
}

fn strip_ptx_comments_and_flatten(text: &str) -> Result<Vec<(String, PtxLineOrigin)>, String> {
    let surface = crate::ptx_lexer::parse_ptx_module_surface(text)?;
    let mut raw_lines: Vec<String> = Vec::with_capacity(surface.len());
    let mut origins: Vec<PtxLineOrigin> = Vec::with_capacity(surface.len());
    for st in surface {
        origins.push(PtxLineOrigin {
            ir_line: st.span.line,
            ir_col: Some(st.span.col),
            source: st.resolved_source.clone(),
            inlined_at: st.resolved_inlined_at.clone(),
        });
        raw_lines.push(st.into_canonical());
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

    Ok(raw_lines.into_iter().zip(origins).collect())
}

fn split_ptx_operands(rest: &str) -> Vec<String> {
    crate::ptx_lexer::split_ptx_operand_list(rest)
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
            | "%cluster_ctaid.x"
            | "%cluster_ctaid.y"
            | "%cluster_ctaid.z"
            | "%cluster_nctaid.x"
            | "%cluster_nctaid.y"
            | "%cluster_nctaid.z"
            | "%clusterid.x"
            | "%clusterid.y"
            | "%clusterid.z"
            | "%nclusterid.x"
            | "%nclusterid.y"
            | "%nclusterid.z"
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

fn extract_bracket_regs(
    op: &str,
    shared_buffers: &SharedArena,
    contract: &KernelContract,
) -> Vec<String> {
    let inner = op
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    let mut regs = Vec::new();
    for piece in inner.split(|c: char| c == '+' || c == '-' || c == ',' || c == '{' || c == '}') {
        let p = piece.trim();
        if is_reg_token(p) && !shared_buffers.contains(p) && !contract.tensors.contains_key(p) {
            regs.push(p.to_string());
        }
    }
    regs
}

fn alpha_rename_func_line(
    ln: &str,
    inl_id: usize,
    formal_to_actual: &BTreeMap<String, String>,
    func_labels: &BTreeSet<String>,
    shared_syms: &BTreeSet<String>,
    ret_label: &str,
) -> Option<String> {
    let t = ln.trim();
    if t.is_empty()
        || t.starts_with(".reg ")
        || t.starts_with(".param ")
        || t.starts_with(".loc ")
        || t.starts_with(".pragma ")
    {
        return None;
    }
    if t.ends_with(':') && !t.contains(' ') {
        let lbl = &t[..t.len() - 1];
        return Some(format!("{}__inl_{}:", lbl, inl_id));
    }
    let (pred_prefix, body) = if let Some(after_at) = t.strip_prefix('@') {
        let mut sp = after_at.splitn(2, char::is_whitespace);
        let p_raw = sp.next().map_or("", |v| v).trim();
        let rest = sp.next().map_or("", |v| v).trim();
        let (neg_s, pr) = match p_raw.strip_prefix('!') {
            Some(s) => ("!", s),
            None => ("", p_raw),
        };
        let renamed_p = if is_reg_token(pr) && !shared_syms.contains(pr) {
            format!("{}__inl_{}", pr, inl_id)
        } else {
            pr.to_string()
        };
        (format!("@{}{} ", neg_s, renamed_p), rest)
    } else {
        (String::new(), t)
    };
    let clean = body.trim_end_matches(';').trim();
    if clean == "ret" || clean == "exit" {
        return Some(format!("{}bra {};", pred_prefix, ret_label));
    }
    if clean.starts_with("ld.param.") {
        if let Some(pos) = clean.find(char::is_whitespace) {
            let mn = &clean[..pos];
            let ops = split_ptx_operands(clean[pos..].trim());
            if ops.len() >= 2 {
                let inner_p = ops[1]
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .trim();
                let p_base = inner_p.split('+').next().map_or(inner_p, |v| v).trim();
                if let Some(actual_reg) = formal_to_actual.get(p_base) {
                    let ty_suf = mn.strip_prefix("ld.param.").map_or("b64", |v| v);
                    let mov_ty = if ty_suf.contains("64") {
                        "b64"
                    } else if ty_suf.contains("16") {
                        "b16"
                    } else if ty_suf.contains("f32") {
                        "f32"
                    } else {
                        "b32"
                    };
                    let d_tok = ops[0].trim();
                    let d_ren = if is_reg_token(d_tok) {
                        format!("{}__inl_{}", d_tok, inl_id)
                    } else {
                        d_tok.to_string()
                    };
                    return Some(format!(
                        "{}mov.{} {}, {};",
                        pred_prefix, mov_ty, d_ren, actual_reg
                    ));
                }
            }
        }
    }
    let mut out = String::with_capacity(clean.len() + 32);
    let bytes = clean.as_bytes();
    let mut i = 0usize;
    let mut saw_mnem = false;
    while i < bytes.len() {
        let b = bytes[i];
        if !saw_mnem {
            if b.is_ascii_whitespace() || b == b'{' || b == b'[' {
                saw_mnem = true;
            }
            out.push(b as char);
            i += 1;
            continue;
        }
        if b == b'%' || b == b'$' || b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'$'
                    || bytes[i] == b'.')
            {
                i += 1;
            }
            let tok = std::str::from_utf8(&bytes[start..i]).map_or("", |v| v);
            if func_labels.contains(tok) {
                out.push_str(&format!("{}__inl_{}", tok, inl_id));
            } else if is_reg_token(tok)
                && !shared_syms.contains(tok)
                && !formal_to_actual.contains_key(tok)
            {
                out.push_str(&format!("{}__inl_{}", tok, inl_id));
            } else {
                out.push_str(tok);
            }
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    Some(format!("{}{};", pred_prefix, out))
}

fn isolate_target_entry(
    pairs: Vec<(String, PtxLineOrigin)>,
    target_kernel: &str,
) -> Result<Vec<(String, PtxLineOrigin)>, String> {
    let lines: Vec<String> = pairs.iter().map(|(l, _)| l.clone()).collect();
    let origins: Vec<PtxLineOrigin> = pairs.into_iter().map(|(_, o)| o).collect();
    let mut func_defs: BTreeMap<String, (Vec<String>, Vec<(String, PtxLineOrigin)>)> =
        BTreeMap::new();
    let mut shared_syms: BTreeSet<String> = BTreeSet::new();
    for ln in &lines {
        if let Some(pos) = ln.find(".shared ") {
            let after = ln[pos + 8..].trim_end_matches(';').trim();
            for tok in after.split_whitespace().rev() {
                if let Some(br) = tok.find('[') {
                    let name = tok[..br].trim();
                    if !name.is_empty() && !name.starts_with('.') {
                        shared_syms.insert(name.to_string());
                        break;
                    }
                }
            }
        }
    }

    let mut idx_scan = 0usize;
    while idx_scan < lines.len() {
        let ln = &lines[idx_scan];
        if let Some(pos) = ln.find(".func ") {
            if !ln.contains(".entry ") {
                let mut after = ln[pos + 6..].trim();
                if after.starts_with('(') {
                    if let Some(rp) = after.find(')') {
                        after = after[rp + 1..].trim();
                    }
                }
                let end = after
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                    .map_or(after.len(), |v| v);
                let fname = after[..end].to_string();
                let mut sig_end = idx_scan;
                let mut has_body = false;
                let mut formals: Vec<String> = Vec::new();
                while sig_end < lines.len() {
                    let sl = &lines[sig_end];
                    let mut s_slice = sl.as_str();
                    while let Some(pi) = s_slice.find(".param ") {
                        let aft = &s_slice[pi + 7..];
                        let ei = aft
                            .find(|c: char| c == ',' || c == ')')
                            .map_or(aft.len(), |v| v);
                        let seg = aft[..ei].trim();
                        if let Some(last_t) = seg.split_whitespace().last() {
                            let pname = last_t.split('[').next().map_or(last_t, |v| v).trim();
                            if !pname.is_empty() {
                                formals.push(pname.to_string());
                            }
                        }
                        s_slice = &aft[ei..];
                    }
                    if sl.contains('{') {
                        has_body = true;
                        break;
                    }
                    if sl.ends_with(';') && !sl.contains(".param ") {
                        break;
                    }
                    if sl.ends_with(");") {
                        break;
                    }
                    sig_end += 1;
                }
                if has_body && !fname.is_empty() {
                    let mut body_lines = Vec::new();
                    let mut depth = 0i32;
                    let mut started = false;
                    let mut cur = sig_end;
                    while cur < lines.len() {
                        let bl = &lines[cur];
                        let opens = bl.chars().filter(|&c| c == '{').count() as i32;
                        let closes = bl.chars().filter(|&c| c == '}').count() as i32;
                        if opens > 0 {
                            started = true;
                        }
                        depth += opens - closes;
                        if started {
                            if cur > sig_end && !(depth <= 0 && bl == "}") {
                                body_lines.push((bl.clone(), origins[cur].clone()));
                            }
                            if depth <= 0 {
                                break;
                            }
                        }
                        cur += 1;
                    }
                    func_defs.insert(fname, (formals, body_lines));
                    idx_scan = cur + 1;
                    continue;
                }
            }
        }
        idx_scan += 1;
    }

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
        return Ok(lines.into_iter().zip(origins).collect());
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

    let mut raw_entry: Vec<(String, PtxLineOrigin)> = Vec::new();
    let mut seen_open = false;
    let mut depth = 0i32;
    for (idx, ln) in lines.iter().enumerate() {
        let opens = ln.chars().filter(|&c| c == '{').count() as i32;
        let closes = ln.chars().filter(|&c| c == '}').count() as i32;
        if idx < chosen_idx {
            if depth == 0 && (ln.contains(".shared ") || ln.contains(".const ")) {
                raw_entry.push((ln.clone(), origins[idx].clone()));
            }
            depth += opens - closes;
            continue;
        }
        if idx == chosen_idx && depth != 0 {
            return Err(format!("Invalid PTX scope before {target_kernel}"));
        }
        if opens > 0 {
            seen_open = true;
        }
        depth += opens - closes;
        raw_entry.push((ln.clone(), origins[idx].clone()));
        if seen_open && depth <= 0 {
            break;
        }
    }

    if func_defs.is_empty() {
        return Ok(raw_entry);
    }

    let mut out = Vec::with_capacity(raw_entry.len());
    let mut call_param_vals: BTreeMap<String, String> = BTreeMap::new();
    let mut inl_counter = 0usize;
    for (ln, ln_orig) in raw_entry {
        let t = ln.trim();
        if t.starts_with("st.param.") {
            if let Some(pos) = t.find(char::is_whitespace) {
                let ops = split_ptx_operands(t[pos..].trim());
                if ops.len() >= 2 {
                    let p_inner = ops[0]
                        .trim()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .trim();
                    let p_name = p_inner.split('+').next().map_or(p_inner, |v| v).trim();
                    call_param_vals.insert(p_name.to_string(), ops[1].trim().to_string());
                    continue;
                }
            }
        }
        let unpred = if let Some(after_at) = t.strip_prefix('@') {
            after_at
                .splitn(2, char::is_whitespace)
                .nth(1)
                .map_or("", |v| v)
                .trim()
        } else {
            t
        };
        if unpred.starts_with("call.uni ") || unpred.starts_with("call ") {
            let clean_c = unpred.trim_end_matches(';').trim();
            let after_kw = clean_c
                .find(char::is_whitespace)
                .map_or("", |p| clean_c[p..].trim());
            let after_ret = if after_kw.starts_with('(') {
                match after_kw.find("),") {
                    Some(rp) => after_kw[rp + 2..].trim(),
                    None => after_kw,
                }
            } else {
                after_kw
            };
            let callee_end = after_ret
                .find(|c: char| c == ',' || c.is_whitespace() || c == '(')
                .map_or(after_ret.len(), |v| v);
            let callee = after_ret[..callee_end].trim();
            if let Some((formals, fbody)) = func_defs.get(callee) {
                let mut actual_names: Vec<String> = Vec::new();
                if let Some(lp) = after_ret[callee_end..].find('(') {
                    let args_sub = &after_ret[callee_end + lp + 1..];
                    if let Some(rp) = args_sub.find(')') {
                        for a in args_sub[..rp].split(',') {
                            let at = a.trim();
                            if !at.is_empty() {
                                actual_names.push(at.to_string());
                            }
                        }
                    }
                }
                let mut formal_to_actual: BTreeMap<String, String> = BTreeMap::new();
                for (k, f_param) in formals.iter().enumerate() {
                    if let Some(act_p) = actual_names.get(k) {
                        if let Some(reg_v) = call_param_vals.get(act_p) {
                            formal_to_actual.insert(f_param.clone(), reg_v.clone());
                        }
                    }
                }
                inl_counter += 1;
                let ret_lbl = format!("__inl_ret_{}", inl_counter);
                let mut flabels = BTreeSet::new();
                for (fl, _) in fbody {
                    let ft = fl.trim();
                    if ft.ends_with(':') && !ft.contains(' ') {
                        flabels.insert(ft[..ft.len() - 1].to_string());
                    }
                }
                let call_site_loc = ln_orig.source.clone();
                for (fl, fl_orig) in fbody {
                    if let Some(ren) = alpha_rename_func_line(
                        fl,
                        inl_counter,
                        &formal_to_actual,
                        &flabels,
                        &shared_syms,
                        &ret_lbl,
                    ) {
                        let mut merged_orig = fl_orig.clone();
                        if let Some(ref csl) = call_site_loc {
                            if !merged_orig.inlined_at.contains(csl) {
                                merged_orig.inlined_at.push(csl.clone());
                            }
                        }
                        for ia in &ln_orig.inlined_at {
                            if !merged_orig.inlined_at.contains(ia) {
                                merged_orig.inlined_at.push(ia.clone());
                            }
                        }
                        out.push((ren, merged_orig));
                    }
                }
                out.push((format!("{}:", ret_lbl), ln_orig));
                call_param_vals.clear();
                continue;
            }
        }
        out.push((ln, ln_orig));
    }
    Ok(out)
}

fn extract_canonical_param(raw: &str) -> Option<(String, i64)> {
    let (sym, off) = parse_param_base_and_offset(raw.trim()).ok()?;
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

fn ptx_decl_elem_bytes(mods: &str) -> Result<i64, String> {
    let mut elem_b: Option<i64> = None;
    let mut vec_mult: i64 = 1;
    for tok in mods.split_whitespace() {
        match tok {
            ".b8" | ".u8" | ".s8" | ".e4m3" | ".e5m2" => elem_b = Some(1),
            ".b16" | ".u16" | ".s16" | ".f16" | ".bf16" => elem_b = Some(2),
            ".b32" | ".u32" | ".s32" | ".f32" | ".f16x2" | ".bf16x2" | ".tf32" => elem_b = Some(4),
            ".b64" | ".u64" | ".s64" | ".f64" | ".ptr" => elem_b = Some(8),
            ".b128" => elem_b = Some(16),
            ".v2" => vec_mult = 2,
            ".v4" => vec_mult = 4,
            _ => {}
        }
    }
    let base = elem_b.ok_or_else(|| {
        format!(
            "Unrecognized PTX parameter declaration modifiers '{}'",
            mods
        )
    })?;
    base.checked_mul(vec_mult)
        .ok_or_else(|| format!("Overflowing PTX parameter declaration width '{}'", mods))
}

fn ptx_decl_byte_width(mods: &str, raw_tok: &str) -> Result<i64, String> {
    let eb = ptx_decl_elem_bytes(mods)?;
    if let Some(bi) = raw_tok.find('[') {
        let rest = &raw_tok[bi + 1..];
        let close = rest
            .find(']')
            .ok_or_else(|| format!("Unclosed array bracket in PTX parameter '{}'", raw_tok))?;
        let count_s = rest[..close].trim();
        let cnt = count_s
            .parse::<i64>()
            .ok()
            .filter(|&c| c >= 1)
            .ok_or_else(|| {
                format!(
                    "Invalid array bound '{}' in PTX parameter '{}'",
                    count_s, raw_tok
                )
            })?;
        return cnt
            .checked_mul(eb)
            .ok_or_else(|| format!("Overflowing PTX parameter array byte width '{}'", raw_tok));
    }
    Ok(eb)
}

fn bind_ptx_params(
    lines: &[String],
    contract: &KernelContract,
) -> Result<
    (
        BTreeMap<String, String>,
        BTreeSet<String>,
        Vec<AbiParamBinding>,
        Vec<String>,
    ),
    String,
> {
    let mut decls: Vec<(String, String, i64)> = Vec::new();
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
                    let mut mods = toks[..toks.len() - 1].join(" ");
                    let bw = ptx_decl_byte_width(&mods, last_tok)?;
                    if last_tok.ends_with("[128]") && mods.contains(".align 64") {
                        mods.push_str(" .tmap128");
                    }
                    if !raw_name.is_empty() {
                        if mods.contains(".f16")
                            || mods.contains(".bf16")
                            || mods.contains(".f32")
                            || mods.contains(".f64")
                        {
                            fp_declared_params.insert(raw_name.to_string());
                        }
                        decls.push((mods, raw_name.to_string(), bw));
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
    let mut param_source = BTreeMap::new();
    let mut used_tensors = BTreeSet::new();
    let mut used_dims = BTreeSet::new();
    let mut strict_errors = Vec::new();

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

    for (p_idx, (_, raw_p, _)) in decls.iter().enumerate() {
        for cand in &contract.tensor_order {
            if let Some(tb) = contract.tensors.get(cand) {
                if tb.param_index == Some(p_idx) && tb.param_offset.map_or(true, |o| o == 0) {
                    param_map.insert(raw_p.clone(), cand.clone());
                    param_source.insert(raw_p.clone(), "explicit_index".to_string());
                    used_tensors.insert(cand.clone());
                    break;
                }
            }
        }
        if param_map.contains_key(raw_p) {
            continue;
        }
        let canon_pk = extract_canonical_param(raw_p).map(|(pk, _)| pk);
        for cand in &contract.tensor_order {
            let sfx = format!("_{}", cand);
            let canon_zero = canon_pk
                .as_ref()
                .is_some_and(|pk| cand == pk || *cand == format!("{}_byte_0", pk));
            if contract.tensors[cand].param_index.is_none()
                && (raw_p == cand || raw_p.ends_with(&sfx) || canon_zero)
            {
                param_map.insert(raw_p.clone(), cand.clone());
                param_source.insert(
                    raw_p.clone(),
                    if canon_zero {
                        "canonical_offset".to_string()
                    } else {
                        "name_match".to_string()
                    },
                );
                used_tensors.insert(cand.clone());
                break;
            }
        }
        if !param_map.contains_key(raw_p) {
            for cand in &contract.scalar_order {
                let sfx = format!("_{}", cand);
                let canon_zero = canon_pk
                    .as_ref()
                    .is_some_and(|pk| cand == pk || *cand == format!("{}_byte_0", pk));
                if raw_p == cand || raw_p.ends_with(&sfx) || canon_zero {
                    param_map.insert(raw_p.clone(), cand.clone());
                    param_source.insert(
                        raw_p.clone(),
                        if canon_zero {
                            "canonical_offset".to_string()
                        } else {
                            "name_match".to_string()
                        },
                    );
                    break;
                }
            }
        }
        if !param_map.contains_key(raw_p) {
            for cand in &contract.dim_order {
                let sfx = format!("_{}", cand);
                if raw_p == cand || raw_p.ends_with(&sfx) {
                    param_map.insert(raw_p.clone(), cand.clone());
                    param_source.insert(raw_p.clone(), "name_match".to_string());
                    used_dims.insert(cand.clone());
                    break;
                }
            }
        }
    }

    let rem_tensors: Vec<String> = contract
        .tensor_order
        .iter()
        .filter(|t| {
            !used_tensors.contains(*t)
                && !t.contains("_byte_")
                && contract
                    .tensors
                    .get(*t)
                    .map_or(true, |tb| tb.param_index.is_none())
        })
        .cloned()
        .collect();
    let rem_dims: Vec<String> = scalar_priority_dims
        .into_iter()
        .filter(|d| !used_dims.contains(d))
        .collect();

    let mut t_i = 0usize;
    let mut d_i = 0usize;
    for (mods, raw_p, _) in &decls {
        if param_map.contains_key(raw_p) {
            continue;
        }
        let is_ptr = mods.contains(".u64")
            || mods.contains(".b64")
            || mods.contains(".ptr")
            || mods.contains(".tmap128");
        let is_fp = mods.contains(".f16")
            || mods.contains(".bf16")
            || mods.contains(".f32")
            || mods.contains(".f64");
        if is_ptr && t_i < rem_tensors.len() {
            param_map.insert(raw_p.clone(), rem_tensors[t_i].clone());
            param_source.insert(raw_p.clone(), "positional_order".to_string());
            if contract.abi_mode == Some(AbiBindingMode::StrictExplicit) {
                strict_errors.push(format!(
                    "Strict explicit ABI mode rejects positional tensor binding for '{}'",
                    raw_p
                ));
            }
            t_i += 1;
        } else if !is_fp && !mods.contains(".b8") && d_i < rem_dims.len() {
            param_map.insert(raw_p.clone(), rem_dims[d_i].clone());
            param_source.insert(raw_p.clone(), "positional_order".to_string());
            if contract.abi_mode == Some(AbiBindingMode::StrictExplicit) {
                strict_errors.push(format!(
                    "Strict explicit ABI mode rejects positional scalar binding for '{}'",
                    raw_p
                ));
            }
            d_i += 1;
        }
    }

    let mut abi_bindings = Vec::new();
    for (p_idx, (mods, raw_p, bw)) in decls.iter().enumerate() {
        let canon_sym = extract_canonical_param(raw_p).map_or_else(|| raw_p.clone(), |(pk, _)| pk);
        let (b_kind, target, acc, b_src) = match param_map.get(raw_p) {
            Some(tgt) => {
                let src_tag = param_source
                    .get(raw_p)
                    .cloned()
                    .map_or_else(|| "positional_order".to_string(), |v| v);
                if let Some(tb) = contract.tensors.get(tgt) {
                    (
                        "tensor_ptr".to_string(),
                        tgt.clone(),
                        Some(tb.access.clone()),
                        src_tag,
                    )
                } else if contract.scalar_bindings.contains_key(tgt) {
                    ("scalar_binding".to_string(), tgt.clone(), None, src_tag)
                } else {
                    ("dim_scalar".to_string(), tgt.clone(), None, src_tag)
                }
            }
            None => (
                "aggregate_or_unbound".to_string(),
                String::new(),
                None,
                "declared".to_string(),
            ),
        };
        abi_bindings.push(AbiParamBinding {
            param_index: p_idx,
            param_symbol: canon_sym,
            byte_offset: 0,
            byte_width: *bw,
            ir_type: mods.clone(),
            binding_kind: b_kind,
            contract_target: target,
            access: acc,
            binding_source: b_src,
        });
    }

    Ok((param_map, fp_declared_params, abi_bindings, strict_errors))
}

#[derive(Debug, Clone)]
struct SharedArena {
    arena_name: Option<String>,
    symbols: BTreeMap<String, (String, i64)>,
    static_smem_bytes: i64,
    has_extern_dynamic_smem: bool,
    extern_dynamic_smem_align: i64,
}

impl SharedArena {
    fn contains(&self, name: &str) -> bool {
        self.symbols.contains_key(name)
    }

    fn lookup(&self, name: &str) -> Option<(&str, i64)> {
        self.symbols.get(name).map(|(b, o)| (b.as_str(), *o))
    }

    fn state_space_arena(&self) -> Option<&str> {
        self.arena_name.as_deref()
    }
}

fn align_up_i64(val: i64, align: i64) -> Result<i64, String> {
    if align <= 1 {
        return Ok(val);
    }
    let rem = val.rem_euclid(align);
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem).ok_or_else(|| {
            format!("Shared memory alignment overflow at offset {val} align {align}")
        })
    }
}

fn is_shared_decl_prefix(prefix: &str) -> bool {
    prefix.split_whitespace().all(|tok| {
        matches!(
            tok,
            ".extern" | ".visible" | ".weak" | ".common" | ".global" | ".const"
        )
    })
}

fn shared_decl_elem_bytes(tok: &str) -> Option<i64> {
    match tok {
        ".b8" | ".u8" | ".s8" | ".e4m3" | ".e5m2" => Some(1),
        ".b16" | ".u16" | ".s16" | ".f16" | ".bf16" => Some(2),
        ".b32" | ".u32" | ".s32" | ".f32" | ".f16x2" | ".bf16x2" | ".tf32" => Some(4),
        ".b64" | ".u64" | ".s64" | ".f64" => Some(8),
        ".b128" => Some(16),
        _ => None,
    }
}

fn discover_shared_buffers(lines: &[String]) -> Result<SharedArena, String> {
    let mut static_decls: Vec<(String, i64, i64)> = Vec::new();
    let mut extern_decls: Vec<(String, i64)> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    for ln in lines {
        let trimmed = ln.trim();
        let Some(pos) = trimmed.find(".shared ") else {
            continue;
        };
        let prefix = &trimmed[..pos];
        if !is_shared_decl_prefix(prefix) {
            continue;
        }
        let is_extern_decl = prefix
            .split_whitespace()
            .any(|tok| matches!(tok, ".extern" | ".weak"));
        let after = trimmed[pos + 8..].trim_end_matches(';').trim();
        let toks: Vec<&str> = after.split_whitespace().collect();
        let mut align_opt: Option<i64> = None;
        let mut elem_b_opt: Option<i64> = None;
        let mut vec_mult: i64 = 1;
        let mut decl_start_idx = 0usize;
        let mut idx = 0usize;
        while idx < toks.len() {
            let tk = toks[idx];
            if tk == ".align" {
                if idx + 1 >= toks.len() {
                    return Err(format!(
                        "Missing alignment value in PTX .shared declaration '{}'",
                        trimmed
                    ));
                }
                let av = toks[idx + 1]
                    .parse::<i64>()
                    .ok()
                    .filter(|&a| a >= 1 && (a as u64).is_power_of_two())
                    .ok_or_else(|| {
                        format!(
                            "Invalid .align '{}' in PTX .shared declaration '{}'",
                            toks[idx + 1],
                            trimmed
                        )
                    })?;
                align_opt = Some(av);
                idx += 2;
                decl_start_idx = idx;
                continue;
            }
            if let Some(eb) = shared_decl_elem_bytes(tk) {
                elem_b_opt = Some(eb);
                idx += 1;
                decl_start_idx = idx;
                continue;
            }
            if tk == ".v2" {
                vec_mult = 2;
                idx += 1;
                decl_start_idx = idx;
                continue;
            }
            if tk == ".v4" {
                vec_mult = 4;
                idx += 1;
                decl_start_idx = idx;
                continue;
            }
            if tk.starts_with('.') {
                return Err(format!(
                    "Unrecognized modifier '{}' in PTX .shared declaration '{}'",
                    tk, trimmed
                ));
            }
            break;
        }
        if decl_start_idx >= toks.len() {
            return Err(format!(
                "Missing symbol name in PTX .shared declaration '{}'",
                trimmed
            ));
        }
        let base_elem = elem_b_opt.ok_or_else(|| {
            format!(
                "Missing explicit element type in PTX .shared declaration '{}'",
                trimmed
            )
        })?;
        let elem_b = base_elem.checked_mul(vec_mult).ok_or_else(|| {
            format!(
                "Overflowing element width in PTX .shared declaration '{}'",
                trimmed
            )
        })?;
        let align = align_opt.ok_or_else(|| {
            format!(
                "Missing explicit .align specifier in PTX .shared declaration '{}'",
                trimmed
            )
        })?;
        let tail = toks[decl_start_idx..].join(" ");
        let decl_head = match tail.split_once('=') {
            Some((lhs, _)) => lhs.trim(),
            None => tail.as_str(),
        };
        for item in decl_head.split(',') {
            let clean_item = item.trim();
            if clean_item.is_empty() {
                return Err(format!(
                    "Empty declarator item in PTX .shared declaration '{}'",
                    trimmed
                ));
            }
            if let Some(br) = clean_item.find('[') {
                let name = clean_item[..br].trim();
                if name.is_empty()
                    || name.starts_with('.')
                    || name.starts_with('%')
                    || name.contains('(')
                    || !seen_names.insert(name.to_string())
                {
                    return Err(format!(
                        "Invalid or duplicate symbol '{}' in PTX .shared declaration '{}'",
                        name, trimmed
                    ));
                }
                let rest = &clean_item[br + 1..];
                let close = rest.find(']').ok_or_else(|| {
                    format!("Unclosed bracket in PTX .shared declaration '{}'", trimmed)
                })?;
                let count_s = rest[..close].trim();
                if count_s.is_empty() {
                    if !is_extern_decl {
                        return Err(format!(
                            "Unsized array '{}' without .extern in PTX .shared declaration '{}'",
                            name, trimmed
                        ));
                    }
                    extern_decls.push((name.to_string(), align));
                } else {
                    let cnt = count_s
                        .parse::<i64>()
                        .ok()
                        .filter(|&c| c >= 1)
                        .ok_or_else(|| {
                            format!(
                                "Invalid array length '{}' in PTX .shared declaration '{}'",
                                count_s, trimmed
                            )
                        })?;
                    let total_b = cnt.checked_mul(elem_b).ok_or_else(|| {
                        format!(
                            "Overflowing byte size in PTX .shared declaration '{}'",
                            trimmed
                        )
                    })?;
                    static_decls.push((name.to_string(), align, total_b));
                }
            } else {
                let name = clean_item.trim();
                if name.is_empty()
                    || name.starts_with('.')
                    || name.starts_with('%')
                    || name.contains('(')
                    || !seen_names.insert(name.to_string())
                {
                    return Err(format!(
                        "Invalid or duplicate symbol '{}' in PTX .shared declaration '{}'",
                        name, trimmed
                    ));
                }
                static_decls.push((name.to_string(), align, elem_b));
            }
        }
    }

    let has_extern = !extern_decls.is_empty();
    let max_extern_align = extern_decls
        .iter()
        .map(|(_, a)| *a)
        .max()
        .map_or(1, |a| a.max(1));
    let mut static_total = 0i64;
    for (decl_name, align, byte_sz) in &static_decls {
        if *byte_sz <= 0 {
            return Err(format!(
                "Non-positive static .shared byte size {byte_sz} for '{decl_name}'"
            ));
        }
        static_total = align_up_i64(static_total, *align)?;
        static_total = static_total.checked_add(*byte_sz).ok_or_else(|| {
            format!("Static .shared layout overflow adding '{decl_name}' ({byte_sz} bytes)")
        })?;
    }

    let total_count = static_decls.len() + extern_decls.len();
    if total_count == 0 {
        return Ok(SharedArena {
            arena_name: None,
            symbols: BTreeMap::new(),
            static_smem_bytes: 0,
            has_extern_dynamic_smem: false,
            extern_dynamic_smem_align: 1,
        });
    }
    if total_count == 1 {
        let single_name = if let Some((n, _, _)) = static_decls.first() {
            n.clone()
        } else {
            extern_decls[0].0.clone()
        };
        let mut symbols = BTreeMap::new();
        symbols.insert(single_name.clone(), (single_name.clone(), 0));
        return Ok(SharedArena {
            arena_name: Some(single_name),
            symbols,
            static_smem_bytes: static_total,
            has_extern_dynamic_smem: has_extern,
            extern_dynamic_smem_align: max_extern_align,
        });
    }

    let canonical = "__smem_arena".to_string();
    let mut symbols = BTreeMap::new();
    let mut cursor = 0i64;
    for (name, align, byte_sz) in static_decls {
        cursor = align_up_i64(cursor, align)?;
        let next_cursor = cursor.checked_add(byte_sz).ok_or_else(|| {
            format!("Static .shared arena offset overflow on '{name}' ({byte_sz} bytes)")
        })?;
        symbols.insert(name, (canonical.clone(), cursor));
        cursor = next_cursor;
    }
    cursor = align_up_i64(cursor, max_extern_align)?;
    for (name, _) in extern_decls {
        let dyn_off = cursor;
        symbols.insert(name, (canonical.clone(), dyn_off));
    }
    Ok(SharedArena {
        arena_name: Some(canonical),
        symbols,
        static_smem_bytes: cursor,
        has_extern_dynamic_smem: has_extern,
        extern_dynamic_smem_align: max_extern_align,
    })
}

fn parse_ntid_triple(after: &str) -> Option<(i64, i64, i64)> {
    let clean = after.trim_end_matches(';').trim();
    let nums: Vec<i64> = clean
        .split(',')
        .map(|s| s.trim().parse::<i64>().ok().filter(|&n| n > 0))
        .collect::<Option<_>>()?;
    match nums.as_slice() {
        [x] => Some((*x, 1, 1)),
        [x, y] => Some((*x, *y, 1)),
        [x, y, z] => Some((*x, *y, *z)),
        _ => None,
    }
}

fn extract_ptx_launch_requirements(
    lines: &[String],
    shared: &SharedArena,
) -> Result<LaunchRequirements, String> {
    let mut req_ntid = None;
    let mut max_ntid = None;
    for ln in lines {
        let t = ln.trim();
        if t == "{" {
            break;
        }
        for (key, slot) in [(".reqntid", &mut req_ntid), (".maxntid", &mut max_ntid)] {
            if let Some((_, rest)) = t.split_once(key) {
                if slot.is_some() || !rest.starts_with(char::is_whitespace) {
                    return Err(format!("Invalid {key} directive"));
                }
                *slot = Some(
                    parse_ntid_triple(rest)
                        .ok_or_else(|| format!("Invalid {key} arguments {rest}"))?,
                );
            }
        }
    }
    Ok(LaunchRequirements {
        req_ntid,
        max_ntid,
        has_extern_dynamic_smem: shared.has_extern_dynamic_smem,
        extern_dynamic_smem_align: shared.extern_dynamic_smem_align,
        static_smem_bytes: shared.static_smem_bytes,
    })
}

#[derive(Debug, Clone)]
struct PtxParsedInst {
    mnemonic: String,
    ops: Vec<String>,
    raw_text: String,
    site: IrSiteRecord,
}

fn type_bytes(mnemonic: &str) -> i64 {
    let vec_mul = if mnemonic.contains(".v8.") {
        8
    } else if mnemonic.contains(".v4.") {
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
        || mnemonic.ends_with(".f16x2")
        || mnemonic.ends_with(".bf16x2")
        || mnemonic.ends_with(".f32x2")
        || mnemonic.contains(".bf16x2.")
        || mnemonic.contains(".f16x2.")
        || mnemonic.contains(".f32x2."))
        && !mnemonic.starts_with("ld.")
        && !mnemonic.starts_with("st.")
        && !mnemonic.starts_with("setp.")
        && !mnemonic.starts_with("selp.")
        && !mnemonic.starts_with("cvt.")
        && !mnemonic.starts_with("atom.")
        && !mnemonic.starts_with("red.")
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
        "copysign.",
        "redux.sync.",
        "mma.sync.",
        "movmatrix.sync.",
        "shfl.sync.",
        "prmt.",
        "mov.f",
    ];
    prefixes.iter().any(|p| mnemonic.starts_with(p))
}

fn classify_defs_uses(
    mnemonic: &str,
    ops: &[String],
    shared_buffers: &SharedArena,
    contract: &KernelContract,
) -> (Vec<String>, Vec<String>, bool, bool) {
    let is_poll = mnemonic.starts_with("mbarrier.try_wait")
        || mnemonic.starts_with("mbarrier.test_wait")
        || mnemonic.starts_with("nanosleep");
    let is_mem = (mnemonic.starts_with("ld.")
        && !mnemonic.starts_with("ld.param")
        && !mnemonic.starts_with("ld.local")
        && !mnemonic.starts_with("ld.const"))
        || (mnemonic.starts_with("st.")
            && !mnemonic.starts_with("st.param")
            && !mnemonic.starts_with("st.local"))
        || mnemonic.starts_with("stmatrix.")
        || mnemonic.starts_with("ldmatrix.")
        || mnemonic.starts_with("atom.")
        || mnemonic.starts_with("red.")
        || mnemonic.starts_with("cp.async.bulk")
        || mnemonic.starts_with("cp.reduce.async.bulk")
        || mnemonic.starts_with("cp.async.cg")
        || mnemonic.starts_with("cp.async.ca")
        || mnemonic.starts_with("tcgen05.mma")
        || mnemonic.starts_with("tcgen05.cp")
        || mnemonic.starts_with("tcgen05.ld")
        || mnemonic.starts_with("tcgen05.st")
        || mnemonic.starts_with("wgmma.mma_async");

    let no_def_prefixes = [
        "st.",
        "stmatrix.",
        "red.",
        "bar.sync",
        "bar.arrive",
        "bar.warp.sync",
        "barrier.sync",
        "barrier.arrive",
        "barrier.cluster",
        "fence.",
        "membar.",
        "cp.async.",
        "cp.reduce.async.",
        "mbarrier.init",
        "mbarrier.inval",
        "mbarrier.expect_tx",
        "mbarrier.complete_tx",
        "tcgen05.mma",
        "tcgen05.cp",
        "tcgen05.st",
        "tcgen05.alloc",
        "tcgen05.dealloc",
        "tcgen05.relinquish_alloc_permit",
        "tcgen05.fence",
        "tcgen05.commit",
        "tcgen05.wait",
        "wgmma.mma_async",
        "wgmma.fence",
        "wgmma.commit_group",
        "wgmma.wait_group",
        "tensormap.",
        "clusterlaunchcontrol.try_cancel",
        "prefetch.",
        "setmaxnreg.",
        "trap",
        "brkpt",
        "brx.idx",
        "call",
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

fn flattened_thread_width(lines: &[String]) -> Option<i64> {
    for seq in lines.windows(6) {
        let inst: Vec<_> = seq
            .iter()
            .filter_map(|l| {
                l.trim_end_matches(';')
                    .split_once(char::is_whitespace)
                    .map(|(mn, rest)| (mn, split_ptx_operands(rest)))
            })
            .collect();
        if let [("mov.u32", a), ("shl.b32", b), ("mov.u32", c), ("add.s32" | "add.u32", d), ("mov.u32", e), ("shl.b32", f)] =
            inst.as_slice()
        {
            if a.len() == 2
                && b.len() == 3
                && c.len() == 2
                && d.len() == 3
                && e.len() == 2
                && f.len() == 3
                && a[1] == "%tid.y"
                && b[1] == a[0]
                && c[1] == "%tid.x"
                && c[0] != b[0]
                && d[1] == b[0]
                && d[2] == c[0]
                && e[1] == "%ntid.y"
                && f[1] == e[0]
                && f[2] == b[2]
            {
                return 1i64.checked_shl(b[2].parse().ok()?).filter(|x| *x > 0);
            }
        }
    }
    None
}

fn cta_2d_ntid_x(contract: &KernelContract) -> Option<i64> {
    contract
        .launch_grid
        .as_ref()
        .and_then(|g| g.ntid_x)
        .filter(|&nx| nx >= 1)
}

fn cta_ntid_z(contract: &KernelContract) -> i64 {
    contract
        .launch_grid
        .as_ref()
        .and_then(|g| g.ntid_z)
        .map_or(1, |nz| nz.max(1))
}

fn cta_2d_ntid_y(contract: &KernelContract) -> Option<i64> {
    if let Some(ny) = contract
        .launch_grid
        .as_ref()
        .and_then(|g| g.ntid_y)
        .filter(|&ny| ny >= 1)
    {
        return Some(ny);
    }
    let nx = cta_2d_ntid_x(contract)?;
    let nz = cta_ntid_z(contract);
    let denom = nx.checked_mul(nz).filter(|&d| d >= 1)?;
    if contract.threads_per_block < denom || contract.threads_per_block % denom != 0 {
        return None;
    }
    Some(contract.threads_per_block / denom)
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
        let (Some(nx), Some(ny)) = (cta_2d_ntid_x(contract), cta_2d_ntid_y(contract)) else {
            return SymExpr::UnknownVal(
                "Register %tid.z requires explicit multidimensional launch_grid thread bounds"
                    .to_string(),
            );
        };
        let Some(plane) = nx.checked_mul(ny).filter(|&p| p >= 1) else {
            return SymExpr::UnknownVal("Overflowing thread plane in %tid.z".to_string());
        };
        return SymExpr::FloorDiv(Box::new(SymExpr::Var("tid".to_string())), plane);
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
    if t == "%cluster_ctaid.x" {
        let Some(cctas) = contract.cluster_ctas() else {
            return SymExpr::UnknownVal(
                "Cluster register %cluster_ctaid.x requires explicit launch_grid.cluster_ctas in contract"
                    .to_string(),
            );
        };
        if cctas <= 1 {
            return SymExpr::Const(0);
        }
        let cta_v = if has_nd_grid {
            SymExpr::Var("ctaid_x".to_string())
        } else {
            SymExpr::Var("block_idx".to_string())
        };
        return SymExpr::Mod(Box::new(cta_v), cctas);
    }
    if t == "%cluster_ctaid.y" || t == "%cluster_ctaid.z" {
        return match contract.cluster_ctas() {
            Some(_) => SymExpr::Const(0),
            None => SymExpr::UnknownVal(format!(
                "Cluster register {} requires explicit launch_grid.cluster_ctas in contract",
                t
            )),
        };
    }
    if t == "%cluster_nctaid.x" {
        return match contract.cluster_ctas() {
            Some(cctas) => SymExpr::Const(cctas),
            None => SymExpr::UnknownVal(
                "Cluster register %cluster_nctaid.x requires explicit launch_grid.cluster_ctas in contract"
                    .to_string(),
            ),
        };
    }
    if t == "%cluster_nctaid.y" || t == "%cluster_nctaid.z" {
        return match contract.cluster_ctas() {
            Some(_) => SymExpr::Const(1),
            None => SymExpr::UnknownVal(format!(
                "Cluster register {} requires explicit launch_grid.cluster_ctas in contract",
                t
            )),
        };
    }
    if t == "%clusterid.x" {
        let Some(cctas) = contract.cluster_ctas() else {
            return SymExpr::UnknownVal(
                "Cluster register %clusterid.x requires explicit launch_grid.cluster_ctas in contract"
                    .to_string(),
            );
        };
        let cta_v = if has_nd_grid {
            SymExpr::Var("ctaid_x".to_string())
        } else {
            SymExpr::Var("block_idx".to_string())
        };
        if cctas == 1 {
            return cta_v;
        }
        return SymExpr::FloorDiv(Box::new(cta_v), cctas);
    }
    if t == "%clusterid.y" || t == "%clusterid.z" {
        return match contract.cluster_ctas() {
            Some(_) => SymExpr::Const(0),
            None => SymExpr::UnknownVal(format!(
                "Cluster register {} requires explicit launch_grid.cluster_ctas in contract",
                t
            )),
        };
    }
    if t == "%nclusterid.x" {
        let Some(cctas) = contract.cluster_ctas() else {
            return SymExpr::UnknownVal(
                "Cluster register %nclusterid.x requires explicit launch_grid.cluster_ctas in contract"
                    .to_string(),
            );
        };
        let Ok(gx) = kverify_ir::expr::parse_contract_expr(contract.grid_x_expr()) else {
            return SymExpr::UnknownVal("Unparseable grid_x_expr for %nclusterid.x".to_string());
        };
        if cctas == 1 {
            return gx;
        }
        return SymExpr::FloorDiv(Box::new(gx), cctas);
    }
    if t == "%nclusterid.y" || t == "%nclusterid.z" {
        return match contract.cluster_ctas() {
            Some(_) => SymExpr::Const(1),
            None => SymExpr::UnknownVal(format!(
                "Cluster register {} requires explicit launch_grid.cluster_ctas in contract",
                t
            )),
        };
    }
    if t == "%ntid.z" {
        return SymExpr::Const(cta_ntid_z(contract));
    }
    if t == "%tid.x" {
        return SymExpr::Var("tid".to_string());
    }
    if t == "%__tid_x_2d" {
        let Some(nx) = cta_2d_ntid_x(contract) else {
            return SymExpr::UnknownVal(
                "Multidimensional %tid.x requires resolved launch_grid.ntid_x".to_string(),
            );
        };
        return SymExpr::Mod(Box::new(SymExpr::Var("tid".to_string())), nx);
    }
    if t == "%tid.y" {
        let (Some(nx), Some(ny)) = (cta_2d_ntid_x(contract), cta_2d_ntid_y(contract)) else {
            return SymExpr::UnknownVal(
                "Register %tid.y requires resolved multidimensional launch_grid thread bounds"
                    .to_string(),
            );
        };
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
        let Some(nx) = cta_2d_ntid_x(contract) else {
            return SymExpr::UnknownVal(
                "Multidimensional %ntid.x requires resolved launch_grid.ntid_x".to_string(),
            );
        };
        return SymExpr::Const(nx);
    }
    if t == "%ntid.y" {
        let Some(ny) = cta_2d_ntid_y(contract) else {
            return SymExpr::UnknownVal(
                "Register %ntid.y requires resolved multidimensional launch_grid.ntid_y"
                    .to_string(),
            );
        };
        return SymExpr::Const(ny);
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
    if let Ok(uv) = t.parse::<u64>() {
        return SymExpr::Const(uv as i64);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if let Ok(v) = i64::from_str_radix(hex, 16) {
            return SymExpr::Const(v);
        }
        if let Ok(uv) = u64::from_str_radix(hex, 16) {
            return SymExpr::Const(uv as i64);
        }
    }
    if t.starts_with("0f") || t.starts_with("0F") || t.starts_with("0d") || t.starts_with("0D") {
        return SymExpr::Const(0);
    }
    if t.starts_with('{') {
        return SymExpr::UnknownVal(t.to_string());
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

fn parse_tma_tensor_rank(mnem: &str) -> usize {
    if mnem.contains(".1d.") {
        1
    } else if mnem.contains(".2d.") {
        2
    } else if mnem.contains(".3d.") {
        3
    } else if mnem.contains(".4d.") {
        4
    } else if mnem.contains(".5d.") {
        5
    } else {
        0
    }
}

fn parse_tma_coords(
    tok: &str,
    use_map: &BTreeMap<String, String>,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Vec<SymExpr> {
    let inner = tok
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    let (Some(ob_idx), Some(cb_idx)) = (inner.find('{'), inner.find('}')) else {
        return Vec::new();
    };
    if ob_idx >= cb_idx {
        return Vec::new();
    }
    inner[ob_idx + 1..cb_idx]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|c| parse_atom_sym(c, use_map, contract, arch))
        .collect()
}

fn append_sym_vars_to_uses(expr: &SymExpr, uses: &mut Vec<String>) {
    let mut vars = BTreeSet::new();
    collect_sym_vars(expr, &mut vars);
    for v in vars {
        if !uses.contains(&v) {
            uses.push(v);
        }
    }
}

fn is_smem_dest_bulk_copy(mnem: &str) -> bool {
    (mnem.starts_with("cp.async.bulk") || mnem.starts_with("cp.reduce.async.bulk"))
        && mnem.contains(".shared")
        && !mnem.starts_with("cp.async.bulk.global")
        && !mnem.starts_with("cp.async.bulk.tensor.1d.global")
        && !mnem.starts_with("cp.async.bulk.tensor.2d.global")
        && !mnem.starts_with("cp.async.bulk.tensor.3d.global")
        && !mnem.starts_with("cp.async.bulk.tensor.4d.global")
        && !mnem.starts_with("cp.async.bulk.tensor.5d.global")
        && !mnem.starts_with("cp.reduce.async.bulk.global")
        && !mnem.starts_with("cp.reduce.async.bulk.tensor")
}

fn resolve_mem_operand(
    tok: &str,
    use_map: &BTreeMap<String, String>,
    ptr_env: &BTreeMap<String, PtrInfo>,
    shared_buffers: &SharedArena,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Option<PtrInfo> {
    let inner = tok
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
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
    if let (Some(idx), false) = (inner.find('+'), inner.is_empty()) {
        let b = inner[..idx].trim();
        let o = inner[idx + 1..].trim();
        let off_expr = parse_atom_sym(o, use_map, contract, arch);
        let base_ssa = match use_map.get(b) {
            Some(s) => s.as_str(),
            None => b,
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
        if let Some((arena_buf, base_off)) = shared_buffers.lookup(b) {
            return Some(PtrInfo {
                space: "smem".to_string(),
                buffer: arena_buf.to_string(),
                byte_offset: SymExpr::add(SymExpr::Const(base_off), off_expr),
                byte_len: None,
                elem_bytes: 1,
            });
        }
        if let Some(tb) = contract.tensors.get(b) {
            return Some(PtrInfo {
                space: "gm".to_string(),
                buffer: b.to_string(),
                byte_offset: off_expr,
                byte_len: None,
                elem_bytes: tb.elem_bytes,
            });
        }
        return None;
    }
    let (base_raw, off_expr) = match inner.rfind('-') {
        Some(idx) if idx > 0 => {
            let b = inner[..idx].trim();
            let o = inner[idx..].trim();
            (b, parse_atom_sym(o, use_map, contract, arch))
        }
        _ => (inner, SymExpr::Const(0)),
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
    if let Some((arena_buf, base_off)) = shared_buffers.lookup(base_raw) {
        return Some(PtrInfo {
            space: "smem".to_string(),
            buffer: arena_buf.to_string(),
            byte_offset: SymExpr::add(SymExpr::Const(base_off), off_expr),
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

fn resolve_mem_operand_in_space(
    tok: &str,
    use_map: &BTreeMap<String, String>,
    ptr_env: &BTreeMap<String, PtrInfo>,
    shared_buffers: &SharedArena,
    contract: &KernelContract,
    arch: &HardwareSpec,
    explicit_space: Option<&str>,
) -> Option<PtrInfo> {
    if let Some(pi) = resolve_mem_operand(tok, use_map, ptr_env, shared_buffers, contract, arch) {
        return Some(pi);
    }
    if explicit_space == Some("smem") {
        let Some(primary_buf) = shared_buffers.state_space_arena() else {
            return None;
        };
        let inner = tok
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .trim();
        let off_expr = if let Some(idx) = inner.find('+') {
            let b = inner[..idx].trim();
            let o = inner[idx + 1..].trim();
            SymExpr::add(
                parse_atom_sym(b, use_map, contract, arch),
                parse_atom_sym(o, use_map, contract, arch),
            )
        } else if let Some(idx) = inner.rfind('-') {
            if idx > 0 {
                let b = inner[..idx].trim();
                let o = inner[idx..].trim();
                SymExpr::add(
                    parse_atom_sym(b, use_map, contract, arch),
                    parse_atom_sym(o, use_map, contract, arch),
                )
            } else {
                parse_atom_sym(inner, use_map, contract, arch)
            }
        } else {
            parse_atom_sym(inner, use_map, contract, arch)
        };
        return Some(PtrInfo {
            space: "smem".to_string(),
            buffer: primary_buf.to_string(),
            byte_offset: off_expr,
            byte_len: None,
            elem_bytes: 1,
        });
    }
    None
}

fn resolve_mbar_channel_and_slot(
    ops: &[String],
    use_map: &BTreeMap<String, String>,
    ptr_env: &BTreeMap<String, PtrInfo>,
    shared_buffers: &SharedArena,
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
    if let Some(p) = resolve_mem_operand_in_space(
        br_op,
        use_map,
        ptr_env,
        shared_buffers,
        contract,
        arch,
        Some("smem"),
    ) {
        let slot = match p.byte_offset {
            SymExpr::Const(0) => None,
            other => Some(SymExpr::FloorDiv(Box::new(other), 8)),
        };
        return (p.buffer, slot);
    }
    let inner = br_op
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    match inner.find('+') {
        Some(idx) => {
            let base = inner[..idx].trim().to_string();
            let off = parse_atom_sym(inner[idx + 1..].trim(), use_map, contract, arch);
            (base, Some(SymExpr::FloorDiv(Box::new(off), 8)))
        }
        None => (inner.to_string(), None),
    }
}

fn resolve_param_scalar_sym(
    canon_pk: Option<&str>,
    cur_off: i64,
    raw_sym_opt: Option<&str>,
    fallback_name: &str,
    load: Option<(&str, &[i64])>,
    param_map: &BTreeMap<String, String>,
    contract: &KernelContract,
) -> (Vec<String>, String, SymExpr) {
    let mut cands: Vec<String> = Vec::new();
    if let Some(pk) = canon_pk {
        if let Some(index) = pk
            .strip_prefix("param_")
            .and_then(|n| n.parse::<usize>().ok())
        {
            if let Some(name) = contract.tensor_order.iter().find(|t| {
                let tb = &contract.tensors[*t];
                tb.param_index == Some(index)
                    && tb
                        .param_offset
                        .map_or_else(|| cur_off == 0, |o| o == cur_off)
            }) {
                cands.push(name.clone());
            }
        }
        cands.push(format!("{}_byte_{}", pk, cur_off));
        if cur_off == 0 {
            cands.push(pk.to_string());
        }
    }
    if let Some(rsym) = raw_sym_opt {
        if cur_off == 0 {
            if let Some(m) = param_map.get(rsym) {
                if !cands.contains(m) {
                    cands.push(m.clone());
                }
            }
        }
        let with_off = if cur_off == 0 {
            rsym.to_string()
        } else {
            format!("{}_byte_{}", rsym, cur_off)
        };
        if !cands.contains(&with_off) {
            cands.push(with_off);
        }
    }
    let primary = match cands.first() {
        Some(s) => s.clone(),
        None => fallback_name.to_string(),
    };
    let ve = if let Some(skey) = cands
        .iter()
        .find(|k| contract.scalar_bindings.contains_key(*k))
    {
        let raw_bind = &contract.scalar_bindings[skey].expr;
        match kverify_ir::expr::parse_contract_expr(raw_bind) {
            Ok(SymExpr::Const(c)) => SymExpr::Const(c),
            _ => SymExpr::Var(skey.clone()),
        }
    } else if let Some(d) = cands.iter().find(|k| contract.dims.contains_key(*k)) {
        SymExpr::Var(d.clone())
    } else {
        let field = || {
            let (mnem, extents) = load?;
            let pk = canon_pk?;
            let index = pk.strip_prefix("param_")?.parse::<usize>().ok()?;
            let extent = *extents.get(index)?;
            let ty = mnem.rsplit('.').next()?;
            let bytes = match ty {
                "b8" | "u8" | "s8" => 1,
                "b16" | "u16" | "s16" => 2,
                "b32" | "u32" | "s32" => 4,
                _ => return None,
            };
            let tensor = format!("abi({pk})");
            if extent <= bytes
                || cur_off < 0
                || cur_off.checked_add(bytes)? > extent
                || contract.tensors.contains_key(&tensor)
            {
                return None;
            }
            let mut word = SymExpr::Const(0);
            for i in (0..bytes).rev() {
                word = SymExpr::add(
                    SymExpr::mul(word, SymExpr::Const(256)),
                    SymExpr::UninterpretedLoad {
                        tensor: tensor.clone(),
                        index: Box::new(SymExpr::Const(cur_off + i)),
                        bits: 8,
                        signed: false,
                    },
                );
            }
            Some(if ty.starts_with('s') {
                SymExpr::sign_ext(word, (bytes * 8) as u32)
            } else {
                word
            })
        };
        field().unwrap_or_else(|| {
            SymExpr::UnknownVal(format!("Unbound PTX scalar parameter '{}'", primary))
        })
    };
    (cands, primary, ve)
}

fn invert_u32_magic_divisor(magic_const: i64, shift_bits: i64) -> Option<i64> {
    if !(0..32).contains(&shift_bits) {
        return None;
    }
    let m_u = (magic_const as i32 as u32) as u128;
    if m_u < (1u128 << 31) {
        return None;
    }
    let two_pow = 1u128 << (32 + shift_bits as u32);
    let d_cand = (two_pow + m_u - 1) / m_u;
    if d_cand >= 2 && d_cand <= (i32::MAX as u128) {
        let ceil_m = (two_pow + d_cand - 1) / d_cand;
        let floor_p1 = (two_pow / d_cand) + 1;
        if (ceil_m == m_u || floor_p1 == m_u)
            && u128::from(u32::MAX) * (m_u * d_cand - two_pow) < two_pow
        {
            return Some(d_cand as i64);
        }
    }
    None
}

fn parse_param_base_and_offset(inner: &str) -> Result<(&str, i64), String> {
    let Some(idx) = inner.find(['+', '-']) else {
        return Ok((inner, 0));
    };
    let base = inner[..idx].trim();
    if base.is_empty() {
        return Err(format!("Missing parameter base in {inner}"));
    }
    let magnitude = inner[idx + 1..].trim();
    let offset = magnitude
        .parse::<i64>()
        .ok()
        .and_then(|n| {
            if inner.as_bytes()[idx] == b'+' {
                Some(n)
            } else {
                n.checked_neg()
            }
        })
        .ok_or_else(|| format!("Invalid parameter offset in {inner}"))?;
    Ok((base, offset))
}

fn supported_float_arithmetic(mnem: &str) -> bool {
    let mut fields = mnem.split('.');
    let Some(base) = fields.next() else {
        return false;
    };
    if fields.next_back() != Some("f32") {
        return false;
    }
    let mut rounding = false;
    for flag in fields {
        match flag {
            "ftz" => (),
            "sat" if matches!(base, "add" | "sub" | "mul" | "fma") => (),
            "rn" | "rz" | "rm" | "rp"
                if !rounding
                    && matches!(base, "add" | "sub" | "mul" | "div" | "fma" | "sqrt" | "rcp") =>
            {
                rounding = true
            }
            "approx"
                if !rounding
                    && matches!(
                        base,
                        "div" | "sqrt" | "rcp" | "rsqrt" | "ex2" | "lg2" | "cos" | "sin"
                    ) =>
            {
                rounding = true
            }
            "full" if !rounding && base == "div" => rounding = true,
            _ => return false,
        }
    }
    true
}

fn integer_type(ty: &str) -> Option<(u32, bool)> {
    let bits = ty.strip_prefix(['s', 'u'])?.parse::<u32>().ok()?;
    matches!(bits, 8 | 16 | 32 | 64).then_some((bits, ty.starts_with('s')))
}

fn integer_cvt(mnem: &str, source: SymExpr) -> SymExpr {
    let parts = mnem.split('.').collect::<Vec<_>>();
    let ["cvt", dst, src] = parts.as_slice() else {
        return SymExpr::UnknownVal(format!("Unsupported conversion {mnem}"));
    };
    let (Some((from, signed)), Some((to, target_signed))) = (integer_type(src), integer_type(dst))
    else {
        return SymExpr::UnknownVal(format!("Unsupported conversion {mnem}"));
    };
    let value = if signed {
        SymExpr::sign_ext(source, from)
    } else {
        SymExpr::zero_ext(source, from)
    };
    if to >= from && signed == target_signed {
        value
    } else if target_signed {
        SymExpr::sign_ext(value, to)
    } else {
        SymExpr::zero_ext(value, to)
    }
}

fn float_tag(base: &str, mnem: &str) -> String {
    let mut op = base.to_owned();
    let has = |flag| mnem.split('.').any(|part| part == flag);
    if has("approx") {
        op.push_str("_approx");
    } else if has("full") {
        op.push_str("_full");
    }
    if has("ftz") {
        op.push_str("_ftz");
    }
    for (flag, mode) in [
        ("rz", "_RTZ"),
        ("rm", "_RTN"),
        ("rp", "_RTP"),
        ("sat", "_sat"),
    ] {
        if has(flag) {
            op.push_str(mode);
        }
    }
    op
}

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

fn parse_instructions(
    lines: &[String],
    origins: &[PtxLineOrigin],
) -> (Vec<FlatItem>, Vec<PtxParsedInst>) {
    let mut payloads: Vec<PtxParsedInst> = Vec::new();
    let mut flat: Vec<FlatItem> = Vec::new();
    let mut in_body = false;

    for (line_idx, ln) in lines.iter().enumerate() {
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
        let (mnemonic, ops) =
            match clean_stmt.find(|c: char| c.is_whitespace() || c == '{' || c == '[') {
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
        let orig = &origins[line_idx];
        let site = IrSiteRecord {
            ir_line: orig.ir_line,
            ir_col: orig.ir_col,
            opcode: mnemonic.clone(),
            source: orig.source.clone(),
            inlined_at: orig.inlined_at.clone(),
        };
        payloads.push(PtxParsedInst {
            mnemonic,
            ops,
            raw_text: clean_stmt.to_string(),
            site,
        });
        flat.push(FlatItem::Inst {
            pred,
            payload_id: pid,
        });
    }

    (flat, payloads)
}

pub fn parse_ptx_to_cfg(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    parse_ptx_with_witness(text, contract, arch).map(|(cfg, _)| cfg)
}

pub(crate) fn parse_ptx_with_witness(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<(CfgProgram, Option<BTreeMap<String, i64>>), String> {
    let groups = arch
        .units
        .iter()
        .filter(|u| arch.is_thread_parallel_unit(u))
        .map(String::as_str)
        .collect::<Vec<_>>();
    let &[group0, group1] = groups.as_slice() else {
        return Err("Expected two declared thread groups for PTX".into());
    };
    let isolated =
        isolate_target_entry(strip_ptx_comments_and_flatten(text)?, &contract.kernel_name)?;
    let (mut lines, origins): (Vec<String>, Vec<PtxLineOrigin>) = isolated.into_iter().unzip();
    let shared_buffers = discover_shared_buffers(&lines)?;
    let launch_reqs = extract_ptx_launch_requirements(&lines, &shared_buffers)?;
    let mut layout = contract.clone();
    let mut ambiguous = false;
    let z_used = lines
        .iter()
        .any(|l| l.contains("%tid.z") || l.contains("%ntid.z"));
    let multidimensional = z_used
        || lines
            .iter()
            .any(|l| l.contains("%tid.y") || l.contains("%ntid.y"))
        || launch_reqs.req_ntid.is_some_and(|(_, y, z)| y > 1 || z > 1)
        || contract.launch_grid.as_ref().is_some_and(|g| {
            g.ntid_y.is_some_and(|v| v > 1)
                || g.ntid_z.is_some_and(|v| v > 1)
                || g.ntid_x.is_some_and(|v| v < contract.threads_per_block)
        });
    if multidimensional {
        let grid = layout.launch_grid.get_or_insert_with(|| LaunchGridSpec {
            x: LaunchAxisSpec {
                expr: contract.block_dim_expr.clone(),
                abi_type: None,
            },
            y: None,
            z: None,
            ntid_x: None,
            ntid_y: None,
            ntid_z: None,
            cluster_ctas: None,
        });
        let n = contract.threads_per_block;
        let (x, y, z) = if let Some(required) = launch_reqs.req_ntid {
            required
        } else {
            let mut axes = [
                grid.ntid_x,
                grid.ntid_y,
                grid.ntid_z.or(if z_used { None } else { Some(1) }),
            ];
            if axes[0].is_none() && axes[1].is_none() && !z_used {
                axes[0] = flattened_thread_width(&lines);
            }
            let product = axes
                .iter()
                .flatten()
                .try_fold(1i64, |a, b| a.checked_mul(*b))
                .ok_or("Thread layout product overflow")?;
            ambiguous = n % product != 0
                || (n != product && axes.iter().filter(|x| x.is_none()).count() != 1);
            let [x, y, z] = axes.map(|v| v.map_or((n / product).max(1), |v| v));
            if ambiguous {
                (n, 1, 1)
            } else {
                (x, y, z)
            }
        };
        grid.ntid_x = Some(x);
        grid.ntid_y = Some(y);
        grid.ntid_z = Some(z);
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
    let contract = &layout;
    let (param_map, fp_declared_params, mut abi_bindings, mut strict_abi_errors) =
        bind_ptx_params(&lines, contract)?;
    if ambiguous {
        strict_abi_errors.push("Unresolved multidimensional PTX thread layout".into());
    }

    let param_extents: Vec<_> = abi_bindings.iter().map(|ab| ab.byte_width).collect();
    let (flat, payloads) = parse_instructions(&lines, &origins);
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

    for item in flat.iter().cloned() {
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
                if pred.is_some() {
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

    let mut mulhi_const_env: BTreeMap<String, (SymExpr, i64, Vec<String>)> = BTreeMap::new();

    let mut tmem_smem_slots: BTreeSet<String> = BTreeSet::new();
    let mut local_buffers: BTreeSet<String> = BTreeSet::new();
    for ln in &lines {
        if let Some(pos) = ln.find(".local ") {
            let after = ln[pos + 7..].trim_end_matches(';').trim();
            for tok in after.split_whitespace().rev() {
                let name = tok.split('[').next().map_or(tok, |v| v).trim();
                if !name.is_empty() && !name.starts_with('.') {
                    local_buffers.insert(name.to_string());
                    break;
                }
            }
        }
    }
    let mut narrow_env: BTreeMap<String, (SymExpr, u32, bool, String)> = BTreeMap::new();
    let mut val_tainted_regs: BTreeSet<String> = BTreeSet::new();
    let mut saw_inline_mbar_tx = false;
    let mut wg_pred_unit: BTreeMap<String, String> = BTreeMap::new();
    let mut sym_preview: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut proxy_fence_out: Vec<bool> = vec![true; ssa_blocks.len()];
    let mut tensormap_fence_out: Vec<bool> = vec![true; ssa_blocks.len()];
    let mut sync_parities: BTreeMap<usize, SymExpr> = BTreeMap::new();
    let mut tma_transfers: Vec<TmaTransferRecord> = Vec::new();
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
    let mut loc_table = IrLocationTable::empty();
    let mut op_counter = 0usize;
    let mut fp_pred_guards: BTreeMap<String, String> = BTreeMap::new();
    let mut fp_pred_bools: BTreeMap<String, BoolExpr> = BTreeMap::new();
    let mut recorded_abi_reads: BTreeSet<(String, i64)> = BTreeSet::new();

    for _fp_round in 0..4 {
        let mut changed = false;
        for &bb in &dom.rpo {
            for phi in &ssa_blocks[bb].phis {
                if ptr_env.contains_key(&phi.dst) {
                    continue;
                }
                for (_, inc_r) in &phi.incoming {
                    if let Some(p_inc) = ptr_env.get(inc_r).cloned() {
                        ptr_env.insert(
                            phi.dst.clone(),
                            PtrInfo {
                                space: p_inc.space,
                                buffer: p_inc.buffer,
                                byte_offset: SymExpr::Var(phi.dst.clone()),
                                byte_len: p_inc.byte_len,
                                elem_bytes: p_inc.elem_bytes,
                            },
                        );
                        changed = true;
                        break;
                    }
                }
            }
            for sst in &ssa_blocks[bb].stmts {
                let p = &payloads[sst.payload_id];
                let mn = p.mnemonic.as_str();
                let ops = &p.ops;
                if ops.is_empty() {
                    continue;
                }
                let d0 = ops[0].trim();
                let dst = match sst.def_map.get(d0) {
                    Some(s) => s.clone(),
                    None => continue,
                };
                if ptr_env.contains_key(&dst) {
                    continue;
                }
                if mn.starts_with("ld.param") && ops.len() >= 2 && !d0.starts_with('{') {
                    let inner_p = ops[1]
                        .trim()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .trim();
                    let (b_tok, off_val) = parse_param_base_and_offset(inner_p)?;
                    let b_ssa = match sst.use_map.get(b_tok) {
                        Some(s) => s.clone(),
                        None => b_tok.to_string(),
                    };
                    let (canon_pk, total_off, raw_sym_opt) =
                        if let Some((pk, poff)) = param_ptr_env.get(&b_ssa) {
                            (
                                Some(pk.clone()),
                                poff.checked_add(off_val)
                                    .ok_or("PTX parameter offset overflow")?,
                                None,
                            )
                        } else if let Some((pk, poff)) = extract_canonical_param(inner_p) {
                            (Some(pk), poff, Some(b_tok.to_string()))
                        } else {
                            (None, off_val, Some(inner_p.to_string()))
                        };
                    let (cands, _, _) = resolve_param_scalar_sym(
                        canon_pk.as_deref(),
                        total_off,
                        raw_sym_opt.as_deref(),
                        inner_p,
                        None,
                        &param_map,
                        contract,
                    );
                    if let Some(tkey) = cands.iter().find(|k| contract.tensors.contains_key(*k)) {
                        let tb = &contract.tensors[tkey];
                        ptr_env.insert(
                            dst,
                            PtrInfo {
                                space: "gm".to_string(),
                                buffer: tkey.clone(),
                                byte_offset: SymExpr::Const(0),
                                byte_len: None,
                                elem_bytes: tb.elem_bytes,
                            },
                        );
                        changed = true;
                    }
                } else if (mn.starts_with("mov.")
                    || mn.starts_with("cvta.")
                    || mn.starts_with("cvt.")
                    || mn.starts_with("mapa."))
                    && ops.len() >= 2
                    && !mn.contains(".f")
                {
                    let src_raw = ops[1].trim();
                    let src_ssa = match sst.use_map.get(src_raw) {
                        Some(s) => s.clone(),
                        None => src_raw.to_string(),
                    };
                    if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                        ptr_env.insert(dst, pi);
                        changed = true;
                    } else if let Some((arena_buf, base_off)) = shared_buffers.lookup(src_raw) {
                        ptr_env.insert(
                            dst,
                            PtrInfo {
                                space: "smem".to_string(),
                                buffer: arena_buf.to_string(),
                                byte_offset: SymExpr::Const(base_off),
                                byte_len: None,
                                elem_bytes: 1,
                            },
                        );
                        changed = true;
                    }
                } else if (mn.starts_with("add.")
                    || mn.starts_with("or.")
                    || mn.starts_with("sub.")
                    || mn.starts_with("and.")
                    || mn.starts_with("xor.")
                    || mn.starts_with("selp."))
                    && ops.len() >= 3
                    && !mn.contains(".f")
                {
                    let a_ssa = match sst.use_map.get(ops[1].trim()) {
                        Some(s) => s.clone(),
                        None => ops[1].trim().to_string(),
                    };
                    let b_ssa = match sst.use_map.get(ops[2].trim()) {
                        Some(s) => s.clone(),
                        None => ops[2].trim().to_string(),
                    };
                    let base_pi = if mn.starts_with("sub.") {
                        ptr_env.get(&a_ssa).cloned()
                    } else {
                        ptr_env
                            .get(&a_ssa)
                            .cloned()
                            .or_else(|| ptr_env.get(&b_ssa).cloned())
                    };
                    if let Some(pi) = base_pi {
                        ptr_env.insert(
                            dst.clone(),
                            PtrInfo {
                                space: pi.space,
                                buffer: pi.buffer,
                                byte_offset: SymExpr::Var(dst),
                                byte_len: pi.byte_len,
                                elem_bytes: pi.elem_bytes,
                            },
                        );
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut proxy_fence_in: Vec<bool> = vec![false; ssa_blocks.len()];
    let mut tensormap_fence_in: Vec<bool> = vec![true; ssa_blocks.len()];
    for _df_round in 0..=ssa_blocks.len() {
        let mut df_changed = false;
        for &bb in &dom.rpo {
            let (p_in, tm_in) = if bb == 0 {
                (false, true)
            } else {
                let mut p_acc = true;
                let mut tm_acc = true;
                let mut any_pred = false;
                for &pr in &preds[bb] {
                    if dom.reachable[pr] {
                        any_pred = true;
                        p_acc &= proxy_fence_out[pr];
                        tm_acc &= tensormap_fence_out[pr];
                    }
                }
                (any_pred && p_acc, tm_acc)
            };
            if proxy_fence_in[bb] != p_in || tensormap_fence_in[bb] != tm_in {
                proxy_fence_in[bb] = p_in;
                tensormap_fence_in[bb] = tm_in;
                df_changed = true;
            }
            let mut p_cur = p_in;
            let mut tm_cur = tm_in;
            for sst in &ssa_blocks[bb].stmts {
                let pay = &payloads[sst.payload_id];
                let mn = pay.mnemonic.as_str();
                if mn.starts_with("fence.proxy.async") {
                    p_cur = true;
                } else if mn.starts_with("fence.proxy.tensormap")
                    || mn.starts_with("tensormap.cp_fenceproxy")
                {
                    tm_cur = true;
                } else if mn.starts_with("tensormap.replace.") {
                    tm_cur = false;
                } else if mn.starts_with("mbarrier.init")
                    || mn.starts_with("stmatrix.")
                    || is_smem_dest_bulk_copy(mn)
                {
                    p_cur = false;
                } else if mn.starts_with("st.")
                    && !mn.starts_with("st.param")
                    && !mn.starts_with("st.local")
                    && !pay.ops.is_empty()
                    && (mn.starts_with("st.shared")
                        || resolve_mem_operand(
                            &pay.ops[0],
                            &sst.use_map,
                            &ptr_env,
                            &shared_buffers,
                            contract,
                            arch,
                        )
                        .is_some_and(|pi| pi.space == "smem"))
                {
                    p_cur = false;
                }
            }
            if proxy_fence_out[bb] != p_cur || tensormap_fence_out[bb] != tm_cur {
                proxy_fence_out[bb] = p_cur;
                tensormap_fence_out[bb] = tm_cur;
                df_changed = true;
            }
        }
        if !df_changed {
            break;
        }
    }

    for &bb in &dom.rpo {
        let mut proxy_fenced = proxy_fence_in[bb];
        let mut tensormap_fenced = tensormap_fence_in[bb];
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

            if phi
                .incoming
                .iter()
                .any(|(_, inc_r)| val_tainted_regs.contains(inc_r))
            {
                val_tainted_regs.insert(phi.dst.clone());
            }
        }

        let mut bb_insts: Vec<CfgInst> = Vec::new();
        if bb == 0 {
            for err_msg in &strict_abi_errors {
                bb_insts.push(CfgInst::UnsupportedEffect {
                    reason: err_msg.clone(),
                });
            }
        }
        let mut scanned_inst_len = 0usize;
        let mut stamped_inst_len = bb_insts.len();
        let mut active_site: Option<IrSiteRecord> = None;

        for (stmt_idx, sst) in ssa_blocks[bb].stmts.iter().enumerate() {
            if let Some(ref prev_site) = active_site {
                loc_table.register_insts(&bb_insts[stamped_inst_len..], prev_site);
            }
            stamped_inst_len = bb_insts.len();
            active_site = Some(payloads[sst.payload_id].site.clone());
            while scanned_inst_len < bb_insts.len() {
                match &bb_insts[scanned_inst_len] {
                    CfgInst::AssignVal { dst, .. } => {
                        val_tainted_regs.insert(dst.clone());
                    }
                    CfgInst::OpaqueCompute { dst: Some(dst), .. } => {
                        val_tainted_regs.insert(dst.clone());
                    }
                    CfgInst::AssignSym { dst, uses, .. } => {
                        if uses.iter().any(|u| val_tainted_regs.contains(u)) {
                            val_tainted_regs.insert(dst.clone());
                        }
                    }
                    _ => {}
                }
                scanned_inst_len += 1;
            }
            let p = &payloads[sst.payload_id];
            let mnem = p.mnemonic.as_str();
            let ops = &p.ops;

            let (inst_guard, pred_regs, unit_hint) = match &sst.pred_reg {
                None => (BoolExpr::Lit(true), Vec::new(), group0.to_string()),
                Some((pr, neg)) => {
                    let g = if *neg {
                        BoolExpr::Not(Box::new(BoolExpr::Var(pr.clone())))
                    } else {
                        BoolExpr::Var(pr.clone())
                    };
                    let u = match wg_pred_unit.get(pr) {
                        Some(mapped_u) if !*neg => mapped_u.clone(),
                        _ => group0.to_string(),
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

            let wrap_pred_sym = |orig_d: &str, expr: SymExpr| -> SymExpr {
                if sst.pred_reg.is_some() {
                    if let Some(prev_ssa) = sst.use_map.get(orig_d.trim()) {
                        return SymExpr::Ite {
                            cond: Box::new(inst_guard.clone()),
                            then_val: Box::new(expr),
                            else_val: Box::new(SymExpr::Var(prev_ssa.clone())),
                        };
                    }
                }
                expr
            };

            let wrap_pred_bool = |orig_d: &str, expr: BoolExpr| -> BoolExpr {
                if sst.pred_reg.is_some() {
                    if let Some(prev_ssa) = sst.use_map.get(orig_d.trim()) {
                        return BoolExpr::Or(
                            Box::new(BoolExpr::And(Box::new(inst_guard.clone()), Box::new(expr))),
                            Box::new(BoolExpr::And(
                                Box::new(BoolExpr::Not(Box::new(inst_guard.clone()))),
                                Box::new(BoolExpr::Var(prev_ssa.clone())),
                            )),
                        );
                    }
                }
                expr
            };

            if mnem.starts_with("ld.param") && ops.len() >= 2 {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let raw_dsts: Vec<&str> = d0
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                let inner_p = ops[1]
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .trim();
                let (b_tok, off_val) = parse_param_base_and_offset(inner_p)?;
                let b_ssa = match sst.use_map.get(b_tok) {
                    Some(s) => s.clone(),
                    None => b_tok.to_string(),
                };
                let (canon_pk, total_base_off, raw_sym_opt) =
                    if let Some((pk, poff)) = param_ptr_env.get(&b_ssa) {
                        (
                            Some(pk.clone()),
                            poff.checked_add(off_val)
                                .ok_or("PTX parameter offset overflow")?,
                            None,
                        )
                    } else if let Some((pk, poff)) = extract_canonical_param(inner_p) {
                        (Some(pk), poff, Some(b_tok.to_string()))
                    } else {
                        (None, off_val, Some(inner_p.to_string()))
                    };
                let elem_step = if mnem.contains(".b8")
                    || mnem.contains(".u8")
                    || mnem.contains(".s8")
                {
                    1i64
                } else if mnem.contains(".b16") || mnem.contains(".u16") || mnem.contains(".s16") {
                    2i64
                } else if mnem.contains(".b64")
                    || mnem.contains(".u64")
                    || mnem.contains(".s64")
                    || mnem.contains(".f64")
                {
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
                    let cur_off = total_base_off
                        .checked_add((lane_i as i64) * elem_step)
                        .ok_or("PTX parameter lane offset overflow")?;
                    let (cands, primary, ve) = resolve_param_scalar_sym(
                        canon_pk.as_deref(),
                        cur_off,
                        raw_sym_opt.as_deref(),
                        inner_p,
                        Some((mnem, &param_extents)),
                        &param_map,
                        contract,
                    );
                    if let Some(ref pk) = canon_pk {
                        if recorded_abi_reads.insert((pk.clone(), cur_off)) {
                            let p_idx_num = pk
                                .strip_prefix("param_")
                                .and_then(|s| s.parse::<usize>().ok())
                                .ok_or_else(|| format!("Invalid parameter index {pk}"))?;
                            let already_at_zero = cur_off == 0
                                && abi_bindings.iter().any(|ab| {
                                    ab.param_symbol == *pk
                                        && ab.byte_offset == 0
                                        && !ab.contract_target.is_empty()
                                });
                            if already_at_zero {
                                for ab in abi_bindings
                                    .iter_mut()
                                    .filter(|ab| ab.param_symbol == *pk && ab.byte_offset == 0)
                                {
                                    ab.byte_width = elem_step;
                                    ab.ir_type = mnem.to_string();
                                }
                            } else {
                                let (b_kind, tgt, acc, b_src) = if let Some(tk) =
                                    cands.iter().find(|k| contract.tensors.contains_key(*k))
                                {
                                    (
                                        "tensor_ptr".to_string(),
                                        tk.clone(),
                                        Some(contract.tensors[tk].access.clone()),
                                        "canonical_offset".to_string(),
                                    )
                                } else if let Some(sk) = cands
                                    .iter()
                                    .find(|k| contract.scalar_bindings.contains_key(*k))
                                {
                                    (
                                        "scalar_binding".to_string(),
                                        sk.clone(),
                                        None,
                                        "canonical_offset".to_string(),
                                    )
                                } else if let Some(dk) =
                                    cands.iter().find(|k| contract.dims.contains_key(*k))
                                {
                                    (
                                        "dim_scalar".to_string(),
                                        dk.clone(),
                                        None,
                                        "canonical_offset".to_string(),
                                    )
                                } else {
                                    (
                                        "unbound_field".to_string(),
                                        primary.clone(),
                                        None,
                                        "unbound".to_string(),
                                    )
                                };
                                abi_bindings.push(AbiParamBinding {
                                    param_index: p_idx_num,
                                    param_symbol: pk.clone(),
                                    byte_offset: cur_off,
                                    byte_width: elem_step,
                                    ir_type: mnem.to_string(),
                                    binding_kind: b_kind,
                                    contract_target: tgt,
                                    access: acc,
                                    binding_source: b_src,
                                });
                            }
                        }
                    }
                    if is_fp_param {
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::F32(format!("fp_param:{}", primary)),
                            uses: collect_uses(&pred_regs),
                        });
                    } else if let Some(tkey) =
                        cands.iter().find(|k| contract.tensors.contains_key(*k))
                    {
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
                            uses: collect_uses(&pred_regs),
                        });
                    } else {
                        let wrapped = wrap_pred_sym(orig_d, ve);
                        sym_preview.insert(dst.clone(), wrapped.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: wrapped,
                            uses: collect_uses(&pred_regs),
                        });
                    }
                }
                continue;
            }

            if (mnem.starts_with("cvta.to.global")
                || mnem.starts_with("cvta.to.shared")
                || mnem.starts_with("cvta.to.local")
                || mnem.starts_with("cvta.shared")
                || mnem.starts_with("cvta.global")
                || mnem.starts_with("cvta.local")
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
                } else if let Some((pk, poff)) = extract_canonical_param(src_raw) {
                    param_ptr_env.insert(dst.clone(), (pk.clone(), poff));
                    let t_cand = param_map.get(src_raw).cloned().or_else(|| {
                        if contract.tensors.contains_key(&pk) {
                            Some(pk)
                        } else {
                            None
                        }
                    });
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
                        uses: collect_uses(&pred_regs),
                    });
                } else if let Some((arena_buf, base_off)) = shared_buffers.lookup(src_raw) {
                    let pi = PtrInfo {
                        space: "smem".to_string(),
                        buffer: arena_buf.to_string(),
                        byte_offset: SymExpr::Const(base_off),
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: Vec::new(),
                    });
                } else if local_buffers.contains(src_raw) || mnem.contains("local") {
                    let pi = PtrInfo {
                        space: "local".to_string(),
                        buffer: src_raw.to_string(),
                        byte_offset: SymExpr::Const(0),
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&pred_regs),
                    });
                } else if mnem.starts_with("cvta.shared")
                    && shared_buffers.state_space_arena().is_some()
                {
                    let se = wrap_pred_sym(
                        &ops[0],
                        parse_atom_sym(src_raw, &sst.use_map, contract, arch),
                    );
                    let primary_buf = match shared_buffers.state_space_arena() {
                        Some(b) => b.to_string(),
                        None => "smem_0".to_string(),
                    };
                    let pi = PtrInfo {
                        space: "smem".to_string(),
                        buffer: primary_buf,
                        byte_offset: se,
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&pred_regs),
                    });
                } else {
                    let se = wrap_pred_sym(
                        &ops[0],
                        parse_atom_sym(src_raw, &sst.use_map, contract, arch),
                    );
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr: se,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("mapa.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let src_raw = ops[1].trim();
                let src_ssa = match sst.use_map.get(src_raw) {
                    Some(s) => s.clone(),
                    None => src_raw.to_string(),
                };
                let mut target_buf = "cluster_smem".to_string();
                if let Some(pi) = ptr_env.get(&src_ssa).cloned() {
                    target_buf = pi.buffer.clone();
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&pred_regs),
                    });
                } else {
                    let se = wrap_pred_sym(
                        &ops[0],
                        parse_atom_sym(src_raw, &sst.use_map, contract, arch),
                    );
                    sym_preview.insert(dst.clone(), se.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr: se,
                        uses: collect_uses(&pred_regs),
                    });
                }
                if mnem.contains("shared::cluster") {
                    op_counter += 1;
                    bb_insts.push(CfgInst::LifecycleEvent {
                        op_id: op_counter,
                        kind: LifecycleKind::ClusterSharedAccess,
                        unit: unit_hint,
                        space: "cluster".to_string(),
                        target: target_buf,
                        slot_index: None,
                        byte_len: None,
                        mode_id: 0,
                        inst_guard,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem == "mov.pred" && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let src_raw = ops[1].trim();
                let be_raw = if src_raw == "1" || src_raw == "-1" || src_raw == "true" {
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
                let be = wrap_pred_bool(&ops[0], be_raw);
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: be,
                    uses: collect_uses(&pred_regs),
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
                    let t_cand = param_map.get(src_raw).cloned().or_else(|| {
                        if contract.tensors.contains_key(&pk) {
                            Some(pk)
                        } else {
                            None
                        }
                    });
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
                        uses: collect_uses(&pred_regs),
                    });
                } else if let Some((arena_buf, base_off)) = shared_buffers.lookup(src_raw) {
                    let pi = PtrInfo {
                        space: "smem".to_string(),
                        buffer: arena_buf.to_string(),
                        byte_offset: SymExpr::Const(base_off),
                        byte_len: None,
                        elem_bytes: 1,
                    };
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: Vec::new(),
                    });
                } else if local_buffers.contains(src_raw) {
                    let pi = PtrInfo {
                        space: "local".to_string(),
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
                    if sst.pred_reg.is_none() {
                        if let Some(nw) = narrow_env.get(&src_ssa).cloned() {
                            narrow_env.insert(dst.clone(), nw);
                        }
                    }
                    let se_raw = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                    if sst.pred_reg.is_none()
                        && matches!(mnem, "mov.b16" | "mov.b32" | "mov.u32" | "mov.s32")
                    {
                        if let SymExpr::Const(n) = &se_raw {
                            let val = if mnem != "mov.b16"
                                && (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(n)
                            {
                                Some(ValueExpr::Bits {
                                    ty: "B32".into(),
                                    width: 32,
                                    value: n.rem_euclid(1i64 << 32) as u64,
                                })
                            } else if *n == 0 {
                                Some(ValueExpr::Bits {
                                    ty: "B16".into(),
                                    width: 16,
                                    value: 0,
                                })
                            } else {
                                None
                            };
                            if let Some(val) = val {
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: dst.clone(),
                                    val,
                                    uses: Vec::new(),
                                })
                            }
                        }
                    }
                    let se = wrap_pred_sym(&ops[0], se_raw);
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
                        uses: collect_uses(&pred_regs),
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
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let lane_raw = ops[2].trim();
                    let lane_e = match sst.use_map.get(lane_raw).and_then(|s| sym_preview.get(s)) {
                        Some(le) => le.clone(),
                        None => parse_atom_sym(lane_raw, &sst.use_map, contract, arch),
                    };
                    if lane_e == SymExpr::Const(0) {
                        let se = wrap_pred_sym(
                            main_d,
                            parse_atom_sym(src_raw, &sst.use_map, contract, arch),
                        );
                        sym_preview.insert(dst.clone(), se.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: se,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                }
            }

            if mnem.starts_with("selp.f") && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let tv = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => ValueExpr::Var(s.clone()),
                    None => ValueExpr::F32(ops[1].trim().to_string()),
                };
                let fv = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => ValueExpr::Var(s.clone()),
                    None => ValueExpr::F32(ops[2].trim().to_string()),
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
                    None => p_ssa.clone(),
                };
                let base_cb = match fp_pred_bools.get(&p_ssa) {
                    Some(cb) => cb.clone(),
                    None => BoolExpr::Var(p_ssa),
                };
                let (then_arm, else_arm) = if neg { (fv, tv) } else { (tv, fv) };
                bb_insts.push(CfgInst::AssignVal {
                    dst,
                    val: ValueExpr::Select {
                        cond: cond_tag,
                        cond_bool: Some(Box::new(base_cb)),
                        then_val: Box::new(then_arm),
                        else_val: Box::new(else_arm),
                    },
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("selp.") && ops.len() >= 4 {
                let dst = get_def(&ops[0]);
                let t_ssa = sst.use_map.get(ops[1].trim()).cloned();
                let f_ssa = sst.use_map.get(ops[2].trim()).cloned();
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
                let pt_opt = t_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned();
                let pf_opt = f_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned();
                if let (Some(pt), Some(pf)) = (&pt_opt, &pf_opt) {
                    if pt.space == pf.space && pt.buffer == pf.buffer {
                        let merged_off = wrap_pred_sym(
                            &ops[0],
                            SymExpr::Ite {
                                cond: Box::new(cond_e),
                                then_val: Box::new(pt.byte_offset.clone()),
                                else_val: Box::new(pf.byte_offset.clone()),
                            },
                        );
                        let np = PtrInfo {
                            space: pt.space.clone(),
                            buffer: pt.buffer.clone(),
                            byte_offset: merged_off,
                            byte_len: pt.byte_len.clone(),
                            elem_bytes: pt.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                }
                if let Some(p_single) = pt_opt.or(pf_opt) {
                    let merged_off = wrap_pred_sym(
                        &ops[0],
                        SymExpr::Ite {
                            cond: Box::new(cond_e),
                            then_val: Box::new(tv),
                            else_val: Box::new(fv),
                        },
                    );
                    let np = PtrInfo {
                        space: p_single.space,
                        buffer: p_single.buffer,
                        byte_offset: merged_off,
                        byte_len: p_single.byte_len,
                        elem_bytes: p_single.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                let expr = wrap_pred_sym(
                    &ops[0],
                    SymExpr::Ite {
                        cond: Box::new(cond_e),
                        then_val: Box::new(tv),
                        else_val: Box::new(fv),
                    },
                );
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }
            if is_pure_float_or_tensor_compute(mnem) {
                let dst_opt = if !ops.is_empty() && is_reg_token(&ops[0]) {
                    Some(get_def(&ops[0]))
                } else {
                    None
                };
                let base_tag = mnem
                    .split_once('.')
                    .ok_or_else(|| format!("Invalid floating mnemonic {mnem}"))?
                    .0;
                let binary = matches!(base_tag, "add" | "sub" | "mul" | "div" | "max" | "min");
                let unary = matches!(
                    base_tag,
                    "neg" | "abs" | "ex2" | "lg2" | "sqrt" | "rsqrt" | "sin" | "cos" | "rcp"
                );
                if (binary || unary || base_tag == "fma") && !supported_float_arithmetic(mnem) {
                    bb_insts.push(CfgInst::UnsupportedEffect {
                        reason: format!("Unsupported floating instruction {mnem}"),
                    });
                    bb_insts.push(CfgInst::OpaqueCompute {
                        dst: dst_opt,
                        mnemonic: mnem.to_string(),
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                if binary && ops.len() >= 3 {
                    if let Some(dst) = dst_opt {
                        let a_ssa = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::F32(ops[1].trim().to_string()),
                        };
                        let b_ssa = match sst.use_map.get(ops[2].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::F32(ops[2].trim().to_string()),
                        };
                        let op_tag = float_tag(base_tag, mnem);
                        let comm = base_tag == "add"
                            || base_tag == "mul"
                            || base_tag == "max"
                            || base_tag == "min";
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
                            None => ValueExpr::F32(ops[1].trim().to_string()),
                        };
                        let b_v = match sst.use_map.get(ops[2].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::F32(ops[2].trim().to_string()),
                        };
                        let c_v = match sst.use_map.get(ops[3].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::F32(ops[3].trim().to_string()),
                        };

                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Binary {
                                op: float_tag("fma", mnem),
                                lhs: Box::new(ValueExpr::Binary {
                                    op: "fma_pair".to_string(),
                                    lhs: Box::new(a_v),
                                    rhs: Box::new(b_v),
                                    commutative: true,
                                }),
                                rhs: Box::new(c_v),
                                commutative: false,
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
                            None => ValueExpr::F32(ops[1].trim().to_string()),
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
                        let src_ssa_opt = sst.use_map.get(ops[1].trim()).cloned();
                        let src_is_val = src_ssa_opt
                            .as_ref()
                            .is_some_and(|s| val_tainted_regs.contains(s) || s.starts_with("%f"));
                        if !src_is_val && mnem.starts_with("shfl.sync.down.") {
                            let sym_v = SymExpr::Var(format!("__shfl_{}", dst));
                            sym_preview.insert(dst.clone(), sym_v.clone());
                            bb_insts.push(CfgInst::AssignSym {
                                dst,
                                expr: sym_v,
                                uses: collect_uses(&[]),
                            });
                            continue;
                        }
                        let src_v = match src_ssa_opt {
                            Some(s) => ValueExpr::Var(s),
                            None => ValueExpr::F32(ops[1].trim().to_string()),
                        };
                        let shfl_op = if mnem.starts_with("shfl.sync.bfly.") && ops.len() >= 3 {
                            let m_raw = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                            let m_res = match &m_raw {
                                SymExpr::Var(vn) => match sym_preview.get(vn) {
                                    Some(prev) => prev.clone(),
                                    None => m_raw,
                                },
                                _ => m_raw,
                            };
                            match m_res.eval_const_i64() {
                                Some(mv) if (0..32).contains(&mv) => format!("shfl_bfly:{}", mv),
                                _ => "shfl_reduce".to_string(),
                            }
                        } else {
                            "shfl_reduce".to_string()
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Unary {
                                op: shfl_op,
                                arg: Box::new(src_v),
                            },
                            uses: collect_uses(&[]),
                        });
                        continue;
                    }
                }
                if unary && ops.len() >= 2 {
                    if let Some(dst) = dst_opt {
                        let src_v = match sst.use_map.get(ops[1].trim()) {
                            Some(s) => ValueExpr::Var(s.clone()),
                            None => ValueExpr::F32(ops[1].trim().to_string()),
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Unary {
                                op: float_tag(base_tag, mnem),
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
                        if let SymExpr::Const(delta) =
                            parse_atom_sym(&ops[2], &sst.use_map, contract, arch)
                        {
                            param_ptr_env.insert(
                                dst.clone(),
                                (
                                    pk,
                                    base_off
                                        .checked_add(delta)
                                        .ok_or("PTX parameter offset overflow")?,
                                ),
                            );
                        }
                    }
                }
                if let Some(pa) = ptr_env.get(&a_ssa).cloned() {
                    let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    let new_off = if mnem.starts_with("or.") {
                        SymExpr::BitOr(Box::new(pa.byte_offset), Box::new(eb))
                    } else {
                        SymExpr::add(pa.byte_offset, eb)
                    };
                    let np = PtrInfo {
                        space: pa.space,
                        buffer: pa.buffer,
                        byte_offset: new_off,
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
                    let new_off = if mnem.starts_with("or.") {
                        SymExpr::BitOr(Box::new(pb.byte_offset), Box::new(ea))
                    } else {
                        SymExpr::add(pb.byte_offset, ea)
                    };
                    let np = PtrInfo {
                        space: pb.space,
                        buffer: pb.buffer,
                        byte_offset: new_off,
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
                    let sum_raw = if mnem.starts_with("or.") {
                        SymExpr::BitOr(Box::new(ea), Box::new(eb))
                    } else {
                        SymExpr::add(ea, eb)
                    };
                    let expr = wrap_pred_sym(
                        &ops[0],
                        if mnem.contains(".s32") || mnem.contains(".u32") {
                            let sgn = mnem.contains(".s32");
                            let site = format!("ptx:{}:{}", mnem, dst);
                            if sst.pred_reg.is_none() {
                                narrow_env.insert(dst.clone(), (sum_raw.clone(), 32, sgn, site));
                            }
                            SymExpr::trunc_bits(sum_raw, 32)
                        } else {
                            sum_raw
                        },
                    );

                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("sub.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let a_ssa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => s.clone(),
                    None => ops[1].trim().to_string(),
                };
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if let Some(pa) = ptr_env.get(&a_ssa).cloned() {
                    let np = PtrInfo {
                        space: pa.space,
                        buffer: pa.buffer,
                        byte_offset: wrap_pred_sym(&ops[0], SymExpr::sub(pa.byte_offset, eb)),
                        byte_len: pa.byte_len,
                        elem_bytes: pa.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let diff_raw = SymExpr::sub(ea.clone(), eb);
                let expr = wrap_pred_sym(
                    &ops[0],
                    if mnem.contains(".s32") || mnem.contains(".u32") {
                        let sgn = mnem.contains(".s32");
                        let site = format!("ptx:{}:{}", mnem, dst);
                        if sst.pred_reg.is_none() {
                            narrow_env.insert(dst.clone(), (diff_raw.clone(), 32, sgn, site));
                        }
                        SymExpr::trunc_bits(diff_raw, 32)
                    } else {
                        diff_raw
                    },
                );

                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("neg.") && !mnem.starts_with("neg.f") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let expr = wrap_pred_sym(&ops[0], SymExpr::sub(SymExpr::Const(0), ea));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("abs.") && !mnem.contains(".f") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let abs_e = SymExpr::Ite {
                    cond: Box::new(BoolExpr::Cmp {
                        op: CmpOp::Ge,
                        lhs: Box::new(ea.clone()),
                        rhs: Box::new(SymExpr::Const(0)),
                    }),
                    then_val: Box::new(ea.clone()),
                    else_val: Box::new(SymExpr::sub(SymExpr::Const(0), ea)),
                };
                let expr = wrap_pred_sym(&ops[0], abs_e);
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("mul.hi.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                for raw_op in &[&ops[1], &ops[2]] {
                    if let Some(op_ssa) = sst.use_map.get(raw_op.trim()) {
                        if !val_tainted_regs.contains(op_ssa) {
                            if let Some((n_expr, bits, sgn, site)) = narrow_env.get(op_ssa) {
                                if *bits <= 32 && *sgn {
                                    let mut op_u = pred_regs.clone();
                                    if !op_u.contains(op_ssa) {
                                        op_u.push(op_ssa.clone());
                                    }
                                    bb_insts.push(CfgInst::CastCheck {
                                        site: site.clone(),
                                        expr: n_expr.clone(),
                                        bits: 32,
                                        signed: true,
                                        inst_guard: inst_guard.clone(),
                                        uses: op_u,
                                    });
                                }
                            }
                        }
                    }
                }
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let inst_uses = collect_uses(&pred_regs);
                if mnem == "mul.hi.u32" && sst.pred_reg.is_none() {
                    if let (SymExpr::Const(mc), x) | (x, SymExpr::Const(mc)) = (&ea, &eb) {
                        mulhi_const_env.insert(dst.clone(), (x.clone(), *mc, inst_uses.clone()));
                    }
                }
                let high = match mnem {
                    "mul.hi.u16" | "mul.hi.u32" | "mul.hi.s16" | "mul.hi.s32" => {
                        let bits = if mnem.ends_with("16") { 16 } else { 32 };
                        let extend = if mnem.contains(".s") {
                            SymExpr::sign_ext
                        } else {
                            SymExpr::trunc_bits
                        };
                        let product = SymExpr::mul(extend(ea, bits), extend(eb, bits));
                        SymExpr::FloorDiv(Box::new(product), 1i64 << bits)
                    }
                    _ => SymExpr::UnknownVal(format!("Unsupported high product {mnem}")),
                };
                let expr = wrap_pred_sym(&ops[0], high);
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
                    let is_w32 = mnem.contains(".s32") || mnem.contains(".u32");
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
                    if is_w32 {
                        ea = if w_signed {
                            SymExpr::sign_ext(ea, 32)
                        } else {
                            SymExpr::zero_ext(ea, 32)
                        };
                        eb = if w_signed {
                            SymExpr::sign_ext(eb, 32)
                        } else {
                            SymExpr::zero_ext(eb, 32)
                        };
                    }
                }
                let prod_raw = SymExpr::mul(ea, eb);
                let expr = if mnem.starts_with("mul.lo.")
                    && (mnem.contains(".s32") || mnem.contains(".u32"))
                {
                    let sgn = mnem.contains(".s32");
                    let site = format!("ptx:{}:{}", mnem, dst);
                    narrow_env.insert(dst.clone(), (prod_raw.clone(), 32, sgn, site));
                    SymExpr::trunc_bits(prod_raw, 32)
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
                let mut ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let mut eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if mnem.starts_with("mad.wide.") {
                    let w_signed = mnem.contains(".s32");
                    let is_w32 = mnem.contains(".s32") || mnem.contains(".u32");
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
                    if is_w32 {
                        ea = if w_signed {
                            SymExpr::sign_ext(ea, 32)
                        } else {
                            SymExpr::zero_ext(ea, 32)
                        };
                        eb = if w_signed {
                            SymExpr::sign_ext(eb, 32)
                        } else {
                            SymExpr::zero_ext(eb, 32)
                        };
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
                    let cancelled = if (mnem == "mad.lo.s32" || mnem == "mad.lo.u32")
                        && sst.pred_reg.is_none()
                    {
                        sst.use_map
                            .get(ops[3].trim())
                            .and_then(|name| narrow_env.get(name))
                            .and_then(|(v, bits, _, _)| {
                                if let (32, SymExpr::Sub(x, y)) = (*bits, v) {
                                    if let SymExpr::Var(name) = y.as_ref() {
                                        if narrow_env.get(name).is_some_and(|(p, width, _, _)| {
                                            *width == 32 && *p == prod
                                        }) {
                                            return Some((**x).clone());
                                        }
                                    }
                                }
                                None
                            })
                    } else {
                        None
                    };
                    let sum_raw = cancelled.unwrap_or_else(|| SymExpr::add(prod, ec));
                    let expr = if mnem.starts_with("mad.lo.")
                        && (mnem.contains(".s32") || mnem.contains(".u32"))
                    {
                        let sgn = mnem.contains(".s32");
                        let site = format!("ptx:{}:{}", mnem, dst);
                        narrow_env.insert(dst.clone(), (sum_raw.clone(), 32, sgn, site));
                        SymExpr::trunc_bits(sum_raw, 32)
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
                let sh_raw = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let sh_e = match &sh_raw {
                    SymExpr::Var(vn) => match sym_preview.get(vn) {
                        Some(prev) => prev.clone(),
                        None => sh_raw.clone(),
                    },
                    _ => sh_raw.clone(),
                };
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                if let Some(sh) = sh_e.eval_const_i64() {
                    if (0..63).contains(&sh) {
                        let is_w64 =
                            mnem.contains(".b64") || mnem.contains(".u64") || mnem.contains(".s64");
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
                            narrow_env.insert(dst.clone(), (raw_sh.clone(), 32, sgn, site));
                            SymExpr::trunc_bits(raw_sh, 32)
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
                let dyn_shl =
                    wrap_pred_sym(&ops[0], SymExpr::BitShl(Box::new(ea), Box::new(sh_raw)));
                sym_preview.insert(dst.clone(), dyn_shl.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: dyn_shl,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("shr.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let hi_ssa_opt = sst.use_map.get(ops[1].trim()).cloned();

                let shift_value = |raw| match mnem {
                    "shr.u32" => SymExpr::trunc_bits(raw, 32),
                    "shr.s32" => SymExpr::sign_ext(raw, 32),
                    _ => raw,
                };
                let sh_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if let SymExpr::Const(sh) = sh_e {
                    if let Some(ref hi_s) = hi_ssa_opt {
                        if mnem.contains(".u32") {
                            if let Some((x_e, mc, x_u)) = mulhi_const_env.get(hi_s) {
                                if let Some(dc) = invert_u32_magic_divisor(*mc, sh) {
                                    let q_raw = SymExpr::FloorDiv(
                                        Box::new(SymExpr::trunc_bits(x_e.clone(), 32)),
                                        dc,
                                    );
                                    let mut qu = x_u.clone();
                                    for pr in &pred_regs {
                                        if !qu.contains(pr) {
                                            qu.push(pr.clone());
                                        }
                                    }
                                    let expr = wrap_pred_sym(&ops[0], q_raw);
                                    sym_preview.insert(dst.clone(), expr.clone());
                                    bb_insts.push(CfgInst::AssignSym {
                                        dst,
                                        expr,
                                        uses: qu,
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                    if sh >= 0 && sh < 63 {
                        let ea = shift_value(parse_atom_sym(&ops[1], &sst.use_map, contract, arch));
                        let expr =
                            wrap_pred_sym(&ops[0], SymExpr::FloorDiv(Box::new(ea), 1i64 << sh));
                        sym_preview.insert(dst.clone(), expr.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                }
                let ea = shift_value(parse_atom_sym(&ops[1], &sst.use_map, contract, arch));
                let sh_raw = SymExpr::trunc_bits(sh_e, 32);
                let dyn_shr =
                    wrap_pred_sym(&ops[0], SymExpr::BitShr(Box::new(ea), Box::new(sh_raw)));
                sym_preview.insert(dst.clone(), dyn_shr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: dyn_shr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("div.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                if let Some(op_ssa) = sst.use_map.get(ops[1].trim()) {
                    if !val_tainted_regs.contains(op_ssa) {
                        if let Some((n_expr, bits, sgn, site)) = narrow_env.get(op_ssa) {
                            if *bits <= 32 && *sgn {
                                let mut op_u = pred_regs.clone();
                                if !op_u.contains(op_ssa) {
                                    op_u.push(op_ssa.clone());
                                }
                                bb_insts.push(CfgInst::CastCheck {
                                    site: site.clone(),
                                    expr: n_expr.clone(),
                                    bits: 32,
                                    signed: true,
                                    inst_guard: inst_guard.clone(),
                                    uses: op_u,
                                });
                            }
                        }
                    }
                }
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let den_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if !matches!(den_e, SymExpr::Const(d) if d > 0) {
                    let mut den_u = pred_regs.clone();
                    if let Some(ds) = sst.use_map.get(ops[2].trim()) {
                        if !den_u.contains(ds) {
                            den_u.push(ds.clone());
                        }
                    }
                    bb_insts.push(CfgInst::CastCheck {
                        site: format!("ptx:{}:{}", mnem, dst),
                        expr: den_e.clone(),
                        bits: 0,
                        signed: mnem.contains(".s"),
                        inst_guard: inst_guard.clone(),
                        uses: den_u,
                    });
                }
                let expr = wrap_pred_sym(
                    &ops[0],
                    match den_e {
                        _ if mnem.contains(".s") => SymExpr::trunc_divmod(ea, den_e, false),
                        SymExpr::Const(den) if den > 0 => SymExpr::FloorDiv(Box::new(ea), den),
                        SymExpr::Const(0) => SymExpr::Const(0),
                        SymExpr::Const(_) => SymExpr::UnknownVal(p.raw_text.clone()),
                        other => SymExpr::SymDiv(Box::new(ea), Box::new(other)),
                    },
                );
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("rem.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                if let Some(op_ssa) = sst.use_map.get(ops[1].trim()) {
                    if !val_tainted_regs.contains(op_ssa) {
                        if let Some((n_expr, bits, sgn, site)) = narrow_env.get(op_ssa) {
                            if *bits <= 32 && *sgn {
                                let mut op_u = pred_regs.clone();
                                if !op_u.contains(op_ssa) {
                                    op_u.push(op_ssa.clone());
                                }
                                bb_insts.push(CfgInst::CastCheck {
                                    site: site.clone(),
                                    expr: n_expr.clone(),
                                    bits: 32,
                                    signed: true,
                                    inst_guard: inst_guard.clone(),
                                    uses: op_u,
                                });
                            }
                        }
                    }
                }
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let den_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if !matches!(den_e, SymExpr::Const(d) if d > 0) {
                    let mut den_u = pred_regs.clone();
                    if let Some(ds) = sst.use_map.get(ops[2].trim()) {
                        if !den_u.contains(ds) {
                            den_u.push(ds.clone());
                        }
                    }
                    bb_insts.push(CfgInst::CastCheck {
                        site: format!("ptx:{}:{}", mnem, dst),
                        expr: den_e.clone(),
                        bits: 0,
                        signed: mnem.contains(".s"),
                        inst_guard: inst_guard.clone(),
                        uses: den_u,
                    });
                }
                let expr = wrap_pred_sym(
                    &ops[0],
                    match den_e {
                        _ if mnem.contains(".s") => SymExpr::trunc_divmod(ea, den_e, true),
                        SymExpr::Const(den) if den > 0 => SymExpr::Mod(Box::new(ea), den),
                        SymExpr::Const(0) => SymExpr::Const(0),
                        SymExpr::Const(_) => SymExpr::UnknownVal(p.raw_text.clone()),
                        other => SymExpr::SymMod(Box::new(ea), Box::new(other)),
                    },
                );
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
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
                let a_ssa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => s.clone(),
                    None => ops[1].trim().to_string(),
                };

                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let eb_prev = match &eb {
                    SymExpr::Var(vn) => sym_preview.get(vn).cloned().or_else(|| Some(eb.clone())),
                    _ => Some(eb.clone()),
                };
                let is_high_align_mask = match eb_prev.as_ref().and_then(|e| e.eval_const_i64()) {
                    Some(m) => m < 0 || (m >= 0x8000_0000 && (m & 0xFFFF_0000) != 0),
                    None => false,
                };
                if is_high_align_mask {
                    if let Some(pa) = ptr_env.get(&a_ssa).cloned() {
                        let np = PtrInfo {
                            space: pa.space,
                            buffer: pa.buffer,
                            byte_offset: wrap_pred_sym(
                                &ops[0],
                                SymExpr::BitAnd(Box::new(pa.byte_offset), Box::new(eb)),
                            ),
                            byte_len: pa.byte_len,
                            elem_bytes: pa.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                }

                let expr = wrap_pred_sym(&ops[0], SymExpr::BitAnd(Box::new(ea), Box::new(eb)));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("xor.") && ops.len() >= 3 {
                let dst = get_def(&ops[0]);
                let a_ssa = match sst.use_map.get(ops[1].trim()) {
                    Some(s) => s.clone(),
                    None => ops[1].trim().to_string(),
                };
                let b_ssa = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => s.clone(),
                    None => ops[2].trim().to_string(),
                };
                let pa_opt = ptr_env.get(&a_ssa).cloned();
                let pb_opt = ptr_env.get(&b_ssa).cloned();
                if let (Some(pa), None) = (&pa_opt, &pb_opt) {
                    let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    let np = PtrInfo {
                        space: pa.space.clone(),
                        buffer: pa.buffer.clone(),
                        byte_offset: wrap_pred_sym(
                            &ops[0],
                            SymExpr::BitXor(Box::new(pa.byte_offset.clone()), Box::new(eb)),
                        ),
                        byte_len: pa.byte_len.clone(),
                        elem_bytes: pa.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                if let (None, Some(pb)) = (&pa_opt, &pb_opt) {
                    let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                    let np = PtrInfo {
                        space: pb.space.clone(),
                        buffer: pb.buffer.clone(),
                        byte_offset: wrap_pred_sym(
                            &ops[0],
                            SymExpr::BitXor(Box::new(pb.byte_offset.clone()), Box::new(ea)),
                        ),
                        byte_len: pb.byte_len.clone(),
                        elem_bytes: pb.elem_bytes,
                    };
                    ptr_env.insert(dst.clone(), np.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: np,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let expr = wrap_pred_sym(&ops[0], SymExpr::BitXor(Box::new(ea), Box::new(eb)));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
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

            if mnem.starts_with("lop3.b32") && ops.len() >= 5 {
                let dst = get_def(&ops[0]);
                let a_ssa = sst.use_map.get(ops[1].trim()).cloned();
                let b_ssa = sst.use_map.get(ops[2].trim()).cloned();
                let c_ssa = sst.use_map.get(ops[3].trim()).cloned();
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let ec = parse_atom_sym(&ops[3], &sst.use_map, contract, arch);
                let lut_e = parse_atom_sym(&ops[4], &sst.use_map, contract, arch);
                let lut_opt = match lut_e {
                    SymExpr::Const(v) => Some(v & 0xFF),
                    _ => None,
                };
                if lut_opt == Some(0xEA) {
                    let ab = SymExpr::BitAnd(Box::new(ea), Box::new(eb));
                    if let Some(pc) = c_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned() {
                        let np = PtrInfo {
                            space: pc.space,
                            buffer: pc.buffer,
                            byte_offset: SymExpr::add(pc.byte_offset, ab),
                            byte_len: pc.byte_len,
                            elem_bytes: pc.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let expr = wrap_pred_sym(&ops[0], SymExpr::add(ab, ec));
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                if lut_opt == Some(0xF8) {
                    let bc = SymExpr::BitAnd(Box::new(eb), Box::new(ec));
                    if let Some(pa) = a_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned() {
                        let np = PtrInfo {
                            space: pa.space,
                            buffer: pa.buffer,
                            byte_offset: SymExpr::add(pa.byte_offset, bc),
                            byte_len: pa.byte_len,
                            elem_bytes: pa.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let expr = wrap_pred_sym(&ops[0], SymExpr::add(ea, bc));
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                if lut_opt == Some(0xEC) {
                    let ac = SymExpr::BitAnd(Box::new(ea), Box::new(ec));
                    if let Some(pb) = b_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned() {
                        let np = PtrInfo {
                            space: pb.space,
                            buffer: pb.buffer,
                            byte_offset: SymExpr::add(pb.byte_offset, ac),
                            byte_len: pb.byte_len,
                            elem_bytes: pb.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let expr = wrap_pred_sym(&ops[0], SymExpr::add(ac, eb));
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                if lut_opt == Some(0x6A) {
                    let ab = SymExpr::BitAnd(Box::new(ea), Box::new(eb));
                    if let Some(pc) = c_ssa.as_ref().and_then(|s| ptr_env.get(s)).cloned() {
                        let np = PtrInfo {
                            space: pc.space,
                            buffer: pc.buffer,
                            byte_offset: SymExpr::BitXor(Box::new(pc.byte_offset), Box::new(ab)),
                            byte_len: pc.byte_len,
                            elem_bytes: pc.elem_bytes,
                        };
                        ptr_env.insert(dst.clone(), np.clone());
                        bb_insts.push(CfgInst::AssignPtr {
                            dst,
                            ptr: np,
                            uses: collect_uses(&pred_regs),
                        });
                        continue;
                    }
                    let expr = wrap_pred_sym(&ops[0], SymExpr::BitXor(Box::new(ab), Box::new(ec)));
                    sym_preview.insert(dst.clone(), expr.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst,
                        expr,
                        uses: collect_uses(&pred_regs),
                    });
                    continue;
                }
                let lop_sym = match lut_opt {
                    Some(0xF0) => Some(ea),
                    Some(0xCC) => Some(eb),
                    Some(0xAA) => Some(ec),
                    Some(0xC0) => Some(SymExpr::BitAnd(Box::new(ea), Box::new(eb))),
                    Some(0xA0) => Some(SymExpr::BitAnd(Box::new(ea), Box::new(ec))),
                    Some(0x88) => Some(SymExpr::BitAnd(Box::new(eb), Box::new(ec))),
                    Some(0xFC) => Some(SymExpr::add(ea, eb)),
                    Some(0xFA) => Some(SymExpr::add(ea, ec)),
                    Some(0xEE) => Some(SymExpr::add(eb, ec)),
                    Some(0x3C) => Some(SymExpr::BitXor(Box::new(ea), Box::new(eb))),
                    Some(0x5A) => Some(SymExpr::BitXor(Box::new(ea), Box::new(ec))),
                    Some(0x66) => Some(SymExpr::BitXor(Box::new(eb), Box::new(ec))),
                    Some(0x96) => Some(SymExpr::BitXor(
                        Box::new(SymExpr::BitXor(Box::new(ea), Box::new(eb))),
                        Box::new(ec),
                    )),
                    Some(0x78) => Some(SymExpr::BitXor(
                        Box::new(ea),
                        Box::new(SymExpr::BitAnd(Box::new(eb), Box::new(ec))),
                    )),
                    Some(0x6C) => Some(SymExpr::BitXor(
                        Box::new(SymExpr::BitAnd(Box::new(ea), Box::new(ec))),
                        Box::new(eb),
                    )),
                    _ => None,
                };
                let (expr_raw, uses_v) = match lop_sym {
                    Some(se) => (se, collect_uses(&pred_regs)),
                    None => (SymExpr::Var(format!("__lop3_{}", dst)), pred_regs.clone()),
                };
                let expr = wrap_pred_sym(&ops[0], expr_raw);
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: uses_v,
                });
                continue;
            }

            if mnem.starts_with("activemask.") && !ops.is_empty() {
                let dst = get_def(&ops[0]);
                let expr = wrap_pred_sym(&ops[0], SymExpr::Const(-1));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: pred_regs.clone(),
                });
                continue;
            }

            if (mnem.starts_with("bfi.")
                || mnem.starts_with("bfind.")
                || mnem.starts_with("brev.")
                || mnem.starts_with("popc.")
                || mnem.starts_with("shf.")
                || mnem.starts_with("match.any.")
                || mnem.starts_with("vote.sync.ballot.")
                || mnem.starts_with("createpolicy."))
                && !ops.is_empty()
            {
                let dst = get_def(&ops[0]);
                let expr = wrap_pred_sym(&ops[0], SymExpr::Var(format!("__bitop_{}", dst)));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: pred_regs.clone(),
                });
                continue;
            }

            if (mnem.starts_with("vote.sync.any.pred")
                || mnem.starts_with("vote.sync.all.pred")
                || mnem.starts_with("vote.sync.uni.pred"))
                && ops.len() >= 2
            {
                let dst = get_def(&ops[0]);
                let p_raw = ops[1].trim();
                let (neg, pname) = match p_raw.strip_prefix('!') {
                    Some(s) => (true, s),
                    None => (false, p_raw),
                };
                let p_ssa = match sst.use_map.get(pname) {
                    Some(s) => BoolExpr::Var(s.clone()),
                    None => BoolExpr::Lit(true),
                };
                let be = if neg {
                    BoolExpr::Not(Box::new(p_ssa))
                } else {
                    p_ssa
                };
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: wrap_pred_bool(&ops[0], be),
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("isspacep.") && !ops.is_empty() {
                let dst = get_def(&ops[0]);
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: wrap_pred_bool(&ops[0], BoolExpr::Lit(true)),
                    uses: pred_regs.clone(),
                });
                continue;
            }

            if mnem.starts_with("not.b") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let expr = wrap_pred_sym(&ops[0], SymExpr::sub(SymExpr::Const(-1), ea));
                sym_preview.insert(dst.clone(), expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("elect.sync") && !ops.is_empty() {
                let d0 = ops[0].trim();
                for (sub_idx, sub) in d0.split('|').enumerate() {
                    let st = sub.trim();
                    if is_reg_token(st) {
                        let d_ssa = get_def(st);
                        if sub_idx == 1 || st.starts_with("%p") {
                            let elected = BoolExpr::Cmp {
                                op: CmpOp::Eq,
                                lhs: Box::new(SymExpr::Mod(
                                    Box::new(SymExpr::Var("tid".to_string())),
                                    arch.warp_threads.max(1),
                                )),
                                rhs: Box::new(SymExpr::Const(0)),
                            };
                            bb_insts.push(CfgInst::AssignBool {
                                dst: d_ssa,
                                expr: wrap_pred_bool(st, elected),
                                uses: pred_regs.clone(),
                            });
                        } else {
                            bb_insts.push(CfgInst::AssignSym {
                                dst: d_ssa,
                                expr: wrap_pred_sym(st, SymExpr::Const(0)),
                                uses: pred_regs.clone(),
                            });
                        }
                    }
                }
                continue;
            }

            if mnem.starts_with("cvt.") && ops.len() >= 2 {
                let dst = get_def(&ops[0]);
                if (mnem.contains(".s32.f32") || mnem.contains(".u32.f32")) && ops.len() == 2 {
                    let src_ssa = match sst.use_map.get(ops[1].trim()) {
                        Some(s) => s.clone(),
                        None => ops[1].trim().to_string(),
                    };
                    let signed = mnem.contains(".s32.f32");
                    let name = if signed { "__f2i_s32" } else { "__f2i_u32" };
                    let rounding = mnem
                        .split('.')
                        .find(|p| matches!(*p, "rzi" | "rpi" | "rmi" | "rni"))
                        .ok_or_else(|| {
                            format!("Missing float-to-integer rounding mode in {mnem}")
                        })?;
                    let expr = wrap_pred_sym(
                        &ops[0],
                        SymExpr::Var(format!(
                            "{name}_{rounding}_{}:{src_ssa}:{dst}",
                            mnem.contains(".ftz")
                        )),
                    );
                    sym_preview.insert(dst.clone(), expr.clone());
                    let mut u = pred_regs.clone();
                    if !u.contains(&src_ssa) && is_reg_token(ops[1].trim()) {
                        u.push(src_ssa);
                    }
                    bb_insts.push(CfgInst::AssignSym { dst, expr, uses: u });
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
                    let [_, modifiers @ .., dst_ty, src_ty] = m_parts.as_slice() else {
                        return Err(format!("Missing conversion type in {mnem}"));
                    };
                    let (src_ty, dst_ty) = (*src_ty, *dst_ty);
                    let src_is_int = matches!(
                        src_ty,
                        "s8" | "u8" | "s16" | "u16" | "s32" | "u32" | "s64" | "u64"
                    );
                    if src_is_int {
                        if dst_ty != "f32" || !modifiers.iter().all(|flag| *flag == "rn") {
                            bb_insts.push(CfgInst::UnsupportedEffect {
                                reason: format!("Unsupported integer conversion {mnem}"),
                            });
                            bb_insts.push(CfgInst::OpaqueCompute {
                                dst: Some(dst),
                                mnemonic: mnem.to_string(),
                                uses: collect_uses(&[]),
                            });
                            continue;
                        }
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
                            val: ValueExpr::int_to_f32(
                                se_resolved,
                                integer_type(src_ty).ok_or("Missing integer type")?.0,
                                src_ty.starts_with('s'),
                            ),
                            uses: collect_uses(&[]),
                        });
                    } else {
                        let packed = matches!(dst_ty, "bf16x2" | "f16x2") && src_ty == "f32";
                        if packed && ops.len() != 3 {
                            return Err(format!("Expected two floating inputs to {mnem}"));
                        }
                        let cvt_op = if !modifiers.iter().all(|flag| {
                            matches!(
                                *flag,
                                "rn" | "rz" | "rm" | "rp" | "sat" | "ftz" | "satfinite"
                            ) || (*flag == "rpi" && src_ty == "f32" && dst_ty == "f32")
                        }) {
                            bb_insts.push(CfgInst::UnsupportedEffect {
                                reason: format!("Unsupported conversion {mnem}"),
                            });
                            "unknown_conversion"
                        } else if dst_ty.contains("e4m3") {
                            if mnem.contains("satfinite") {
                                "cvt_fp8_e4m3_satfinite"
                            } else {
                                "trunc_fp8_e4m3"
                            }
                        } else if dst_ty.contains("e5m2") {
                            if mnem.contains("satfinite") {
                                "cvt_fp8_e5m2_satfinite"
                            } else {
                                "trunc_fp8_e5m2"
                            }
                        } else if matches!(dst_ty, "bf16" | "bf16x2") && src_ty == "f32" {
                            if mnem.contains("satfinite") {
                                "cvt_bf16_satfinite"
                            } else {
                                "cvt_bf16"
                            }
                        } else if matches!(dst_ty, "f16" | "f16x2") && src_ty == "f32" {
                            if mnem.contains("satfinite") {
                                "cvt_f16_satfinite"
                            } else {
                                "cvt_f16"
                            }
                        } else if dst_ty == "f32" && src_ty == "bf16" {
                            "ext_bf16"
                        } else if dst_ty == "f32" && src_ty == "f16" {
                            "ext_f16"
                        } else if dst_ty == "f32" && src_ty == "f32" && mnem.contains(".rpi") {
                            "ceil"
                        } else {
                            bb_insts.push(CfgInst::UnsupportedEffect {
                                reason: format!("Unsupported conversion {mnem}"),
                            });
                            "unknown_conversion"
                        };
                        let convert = |raw: &str| ValueExpr::Unary {
                            op: float_tag(cvt_op, mnem),
                            arg: Box::new(match sst.use_map.get(raw.trim()) {
                                Some(s) => ValueExpr::Var(s.clone()),
                                None => ValueExpr::F32(raw.trim().to_string()),
                            }),
                        };
                        let val = if packed {
                            ValueExpr::Binary {
                                op: "vec_pack".to_string(),
                                lhs: Box::new(convert(&ops[2])),
                                rhs: Box::new(convert(&ops[1])),
                                commutative: false,
                            }
                        } else {
                            convert(&ops[1])
                        };
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val,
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
                if let Some(mut pi) = ptr_env.get(&src_ssa).cloned() {
                    if mnem == "cvt.u64.u32" && pi.space == "smem" {
                        pi.byte_offset = integer_cvt(mnem, pi.byte_offset);
                    } else if !matches!(
                        mnem,
                        "cvt.s64.s64" | "cvt.u64.s64" | "cvt.s64.u64" | "cvt.u64.u64"
                    ) {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unmodeled pointer conversion {mnem}"),
                        });
                        continue;
                    }
                    ptr_env.insert(dst.clone(), pi.clone());
                    bb_insts.push(CfgInst::AssignPtr {
                        dst,
                        ptr: pi,
                        uses: collect_uses(&[]),
                    });
                    continue;
                }

                let inner = parse_atom_sym(src_raw, &sst.use_map, contract, arch);
                if matches!(mnem, "cvt.s64.s32" | "cvt.u64.u32") {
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
                let out_expr = wrap_pred_sym(&ops[0], integer_cvt(mnem, inner));
                sym_preview.insert(dst.clone(), out_expr.clone());
                bb_insts.push(CfgInst::AssignSym {
                    dst,
                    expr: out_expr,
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
                        let is_fp_cmp = mnem.contains(".f32")
                            || mnem.contains(".f16")
                            || mnem.contains(".bf16")
                            || mnem.contains(".f64");
                        let lhs_raw = ops[1].trim();
                        let rhs_raw = ops[2].trim();
                        let lhs_ssa = match sst.use_map.get(lhs_raw) {
                            Some(s) => s.clone(),
                            None => lhs_raw.to_string(),
                        };
                        let mut bexpr = if is_fp_cmp {
                            let unordered_true =
                                matches!(parts[1], "equ" | "neu" | "ltu" | "leu" | "gtu" | "geu");
                            let lv = match sst.use_map.get(lhs_raw) {
                                Some(s) => ValueExpr::Var(s.clone()),
                                None => ValueExpr::F32(lhs_raw.to_string()),
                            };
                            let rv = match sst.use_map.get(rhs_raw) {
                                Some(s) => ValueExpr::Var(s.clone()),
                                None => ValueExpr::F32(rhs_raw.to_string()),
                            };
                            BoolExpr::FpCmp {
                                op: cmp_op,
                                unordered_true,
                                lhs: Box::new(lv),
                                rhs: Box::new(rv),
                            }
                        } else {
                            let mut lhs_e = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                            let mut rhs_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                            let lhs_is_tid = match &lhs_e {
                                SymExpr::Var(vn) => {
                                    vn == "tid"
                                        || sym_preview.get(vn)
                                            == Some(&SymExpr::Var("tid".to_string()))
                                }
                                _ => false,
                            };
                            if lhs_is_tid {
                                if let SymExpr::Const(cv) = rhs_e {
                                    if (cmp_op == CmpOp::Ge || cmp_op == CmpOp::Gt)
                                        && cv >= arch.warp_group_threads
                                    {
                                        wg_pred_unit.insert(dst.clone(), group1.to_string());
                                    } else if (cmp_op == CmpOp::Lt
                                        || cmp_op == CmpOp::Le
                                        || cmp_op == CmpOp::Eq)
                                        && (cv < arch.warp_group_threads
                                            || (cmp_op == CmpOp::Lt
                                                && cv == arch.warp_group_threads))
                                    {
                                        wg_pred_unit.insert(dst.clone(), group0.to_string());
                                    }
                                }
                            }
                            if mnem.contains(".s32") {
                                lhs_e = SymExpr::sign_ext(lhs_e, 32);
                                rhs_e = SymExpr::sign_ext(rhs_e, 32);
                            } else if mnem.contains(".u32") || mnem.contains(".b32") {
                                lhs_e = SymExpr::zero_ext(lhs_e, 32);
                                rhs_e = SymExpr::zero_ext(rhs_e, 32);
                            }
                            BoolExpr::Cmp {
                                op: cmp_op,
                                lhs: Box::new(lhs_e),
                                rhs: Box::new(rhs_e),
                            }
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
                        if is_fp_cmp {
                            fp_pred_bools.insert(dst.clone(), bexpr.clone());
                            if rhs_raw.eq_ignore_ascii_case("0fff800000") || rhs_raw == "-8388608" {
                                if cmp_op == CmpOp::Eq {
                                    fp_pred_guards
                                        .insert(dst.clone(), format!("eq_neginf:{}", lhs_ssa));
                                } else if cmp_op == CmpOp::Ne {
                                    fp_pred_guards
                                        .insert(dst.clone(), format!("ne_neginf:{}", lhs_ssa));
                                }
                            } else if rhs_raw.eq_ignore_ascii_case("0f00000000")
                                || rhs_raw.eq_ignore_ascii_case("0f80000000")
                                || rhs_raw == "0"
                            {
                                if cmp_op == CmpOp::Eq {
                                    fp_pred_guards
                                        .insert(dst.clone(), format!("eq_zero:{}", lhs_ssa));
                                } else if cmp_op == CmpOp::Ne {
                                    fp_pred_guards
                                        .insert(dst.clone(), format!("ne_zero:{}", lhs_ssa));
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
                            expr: wrap_pred_bool(&ops[0], bexpr),
                            uses: collect_uses(&pred_regs),
                        });
                    }
                }
                continue;
            }

            if mnem.starts_with("fence.proxy.async")
                || mnem.starts_with("tensormap.cp_fenceproxy")
                || mnem.starts_with("fence.proxy.tensormap")
            {
                let fence_chan = if mnem.starts_with("fence.proxy.async") {
                    proxy_fenced = true;
                    "proxy_async"
                } else {
                    tensormap_fenced = true;
                    "proxy_tensormap"
                };
                op_counter += 1;
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::ProxyFence,
                    src_unit: unit_hint.clone(),
                    dst_unit: unit_hint,
                    channel: fence_chan.to_string(),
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

            if mnem.starts_with("barrier.cluster.arrive") {
                op_counter += 1;
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::ClusterArrive,
                    unit: unit_hint,
                    space: "cluster".to_string(),
                    target: "cluster_barrier".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("barrier.cluster.wait") {
                op_counter += 1;
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::ClusterWait,
                    unit: unit_hint,
                    space: "cluster".to_string(),
                    target: "cluster_barrier".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard: inst_guard.clone(),
                    uses: collect_uses(&pred_regs),
                });
                let sync_units = [group0, group1, "TMA_ENGINE", "TCGEN05_ENGINE"];
                for ua in &sync_units {
                    for ub in &sync_units {
                        bb_insts.push(CfgInst::SyncEvent {
                            op_id: op_counter,
                            kind: SyncKind::Barrier,
                            src_unit: (*ua).to_string(),
                            dst_unit: (*ub).to_string(),
                            channel: "cluster_barrier".to_string(),
                            slot_index: None,
                            sem_class: "cluster_barrier".to_string(),
                            flag_id: 0,
                            mode_id: 0,
                            explicit_lag: 0,
                            inst_guard: inst_guard.clone(),
                            uses: collect_uses(&pred_regs),
                        });
                    }
                }
                continue;
            }

            let named_barrier = mnem.starts_with("bar.sync") || mnem.starts_with("barrier.sync");
            if named_barrier || mnem.starts_with("bar.arrive") || mnem.starts_with("barrier.arrive")
            {
                op_counter += 1;
                let resolve = |raw: &String| {
                    raw.trim().parse::<i64>().ok().or_else(|| {
                        sst.use_map
                            .get(raw.trim())
                            .and_then(|r| sym_preview.get(r))?
                            .eval_const_i64()
                    })
                };
                let Some(bar_id) = ops.first().and_then(resolve) else {
                    bb_insts.push(CfgInst::UnsupportedEffect {
                        reason: format!("Unresolved named barrier ID in {mnem}"),
                    });
                    continue;
                };
                let participants = match ops.get(1) {
                    None => 0,
                    Some(raw) => match resolve(raw) {
                        Some(n) if n > 0 => n,
                        _ => -1,
                    },
                };
                if named_barrier {
                    let sync_units = [group0, group1, "TMA_ENGINE"];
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
                                mode_id: participants,
                                explicit_lag: 0,
                                inst_guard: inst_guard.clone(),
                                uses: collect_uses(&pred_regs),
                            });
                        }
                    }
                } else {
                    bb_insts.push(CfgInst::SyncEvent {
                        op_id: op_counter,
                        kind: SyncKind::Signal,
                        src_unit: unit_hint.clone(),
                        dst_unit: group0.to_string(),
                        channel: format!("bar_{}", bar_id),
                        slot_index: None,
                        sem_class: "named_barrier".to_string(),
                        flag_id: bar_id,
                        mode_id: participants,
                        explicit_lag: 0,
                        inst_guard,
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("tcgen05.alloc") {
                op_counter += 1;
                let mode_id = if mnem.contains("cta_group::2") { 2 } else { 1 };
                if let Some(op0) = ops.first() {
                    if let Some(pi) = resolve_mem_operand(
                        op0,
                        &sst.use_map,
                        &ptr_env,
                        &shared_buffers,
                        contract,
                        arch,
                    ) {
                        tmem_smem_slots.insert(pi.buffer);
                    }
                }
                let ncols = ops
                    .get(1)
                    .map(|o| parse_atom_sym(o, &sst.use_map, contract, arch));
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolAlloc,
                    unit: unit_hint,
                    space: "tmem".to_string(),
                    target: "tmem".to_string(),
                    slot_index: None,
                    byte_len: ncols,
                    mode_id,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("tcgen05.relinquish_alloc_permit") {
                op_counter += 1;
                let mode_id = if mnem.contains("cta_group::2") { 2 } else { 1 };
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolRelinquishPermit,
                    unit: unit_hint,
                    space: "tmem".to_string(),
                    target: "tmem".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("tcgen05.dealloc") {
                op_counter += 1;
                let mode_id = if mnem.contains("cta_group::2") { 2 } else { 1 };
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolDealloc,
                    unit: unit_hint,
                    space: "tmem".to_string(),
                    target: "tmem".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("tcgen05.wait::ld") {
                op_counter += 1;
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolWaitRead,
                    unit: unit_hint.clone(),
                    space: "tmem".to_string(),
                    target: "tcgen05_ld".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard: inst_guard.clone(),
                    uses: collect_uses(&pred_regs),
                });
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Barrier,
                    src_unit: "TCGEN05_ENGINE".to_string(),
                    dst_unit: unit_hint,
                    channel: "tmem_wait_ld".to_string(),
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

            if mnem.starts_with("tcgen05.wait::st") || mnem.starts_with("tcgen05.wait") {
                op_counter += 1;
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolWaitWrite,
                    unit: unit_hint.clone(),
                    space: "tmem".to_string(),
                    target: "tcgen05_st".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard: inst_guard.clone(),
                    uses: collect_uses(&pred_regs),
                });
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Barrier,
                    src_unit: "TCGEN05_ENGINE".to_string(),
                    dst_unit: unit_hint,
                    channel: "tmem_wait_st".to_string(),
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

            if mnem.starts_with("tcgen05.ld.") {
                op_counter += 1;
                units_used.insert("TCGEN05_ENGINE".to_string());
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolAsyncRead,
                    unit: unit_hint,
                    space: "tmem".to_string(),
                    target: "tcgen05_ld".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                for d_ssa in sst.def_map.values() {
                    bb_insts.push(CfgInst::OpaqueCompute {
                        dst: Some(d_ssa.clone()),
                        mnemonic: mnem.to_string(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("tcgen05.st.") {
                op_counter += 1;
                units_used.insert("TCGEN05_ENGINE".to_string());
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolAsyncWrite,
                    unit: unit_hint,
                    space: "tmem".to_string(),
                    target: "tcgen05_st".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("tcgen05.cp.") {
                op_counter += 1;
                units_used.insert("TCGEN05_ENGINE".to_string());
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::PoolEngineWrite,
                    unit: "TCGEN05_ENGINE".to_string(),
                    space: "tmem".to_string(),
                    target: "tcgen05_engine".to_string(),
                    slot_index: None,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("mbarrier.init") {
                proxy_fenced = false;
                op_counter += 1;
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let init_cnt = ops
                    .last()
                    .filter(|o| !o.contains('['))
                    .map(|o| parse_atom_sym(o, &sst.use_map, contract, arch));
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::BarrierInit,
                    unit: unit_hint,
                    space: "smem".to_string(),
                    target: chan,
                    slot_index: slot,
                    byte_len: init_cnt,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("mbarrier.inval") {
                op_counter += 1;
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::BarrierInvalidate,
                    unit: unit_hint,
                    space: "smem".to_string(),
                    target: chan,
                    slot_index: slot,
                    byte_len: None,
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                continue;
            }

            if mnem.starts_with("mbarrier.expect_tx") {
                let (chan, slot) = resolve_mbar_channel_and_slot(
                    ops,
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                );
                let tx_bytes = ops
                    .last()
                    .filter(|o| !o.contains('['))
                    .map(|o| parse_atom_sym(o, &sst.use_map, contract, arch));
                op_counter += 1;
                bb_insts.push(CfgInst::LifecycleEvent {
                    op_id: op_counter,
                    kind: LifecycleKind::BarrierExpectTx,
                    unit: unit_hint,
                    space: "smem".to_string(),
                    target: chan.clone(),
                    slot_index: slot.clone(),
                    byte_len: tx_bytes.clone(),
                    mode_id: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
                pending_expect_tx = Some((chan, slot, tx_bytes));
                continue;
            }

            if mnem.starts_with("mbarrier.complete_tx") {
                let (chan, slot) = resolve_mbar_channel_and_slot(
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
                    src_unit: unit_hint.clone(),
                    dst_unit: unit_hint,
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

            if mnem.starts_with("clusterlaunchcontrol.try_cancel") {
                if ops.len() >= 2 && ops[1].contains('[') {
                    let (chan, slot) = resolve_mbar_channel_and_slot(
                        &ops[1..2],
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
                        src_unit: "TMA_ENGINE".to_string(),
                        dst_unit: unit_hint,
                        channel: chan,
                        slot_index: slot,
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

            if mnem.starts_with("clusterlaunchcontrol.query_cancel.is_canceled") && !ops.is_empty()
            {
                let dst = get_def(&ops[0]);
                let be = BoolExpr::Var(format!("__clc_cancel_{}", dst));
                bb_insts.push(CfgInst::AssignBool {
                    dst,
                    expr: wrap_pred_bool(&ops[0], be),
                    uses: pred_regs.clone(),
                });
                continue;
            }

            if mnem.starts_with("clusterlaunchcontrol.query_cancel.get_first_ctaid")
                && !ops.is_empty()
            {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let raw_dsts: Vec<&str> = d0
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| is_reg_token(s))
                    .collect();
                let has_nd = contract.has_nd_grid();
                let x_sym = if has_nd {
                    SymExpr::Var("ctaid_x".to_string())
                } else {
                    SymExpr::Var("block_idx".to_string())
                };
                let y_sym = if has_nd {
                    SymExpr::Var("ctaid_y".to_string())
                } else {
                    SymExpr::Const(0)
                };
                let z_sym = if has_nd {
                    SymExpr::Var("ctaid_z".to_string())
                } else {
                    SymExpr::Const(0)
                };
                if mnem.contains("::y") {
                    for od in raw_dsts {
                        let dst = get_def(od);
                        let e = wrap_pred_sym(od, y_sym.clone());
                        sym_preview.insert(dst.clone(), e.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: e,
                            uses: pred_regs.clone(),
                        });
                    }
                } else if mnem.contains("::z") {
                    for od in raw_dsts {
                        let dst = get_def(od);
                        let e = wrap_pred_sym(od, z_sym.clone());
                        sym_preview.insert(dst.clone(), e.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: e,
                            uses: pred_regs.clone(),
                        });
                    }
                } else {
                    let coords = [x_sym, y_sym, z_sym, SymExpr::Const(0)];
                    for (k, od) in raw_dsts.into_iter().enumerate() {
                        let dst = get_def(od);
                        let c_sym = coords.get(k).cloned().map_or(SymExpr::Const(0), |v| v);
                        let e = wrap_pred_sym(od, c_sym);
                        sym_preview.insert(dst.clone(), e.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: e,
                            uses: pred_regs.clone(),
                        });
                    }
                }
                continue;
            }

            if mnem.starts_with("tensormap.replace.") {
                tensormap_fenced = false;
                continue;
            }

            if mnem.starts_with("griddepcontrol")
                || mnem.starts_with("nanosleep")
                || mnem == "trap"
                || mnem == "brkpt"
                || mnem.starts_with("brx.idx")
                || mnem.starts_with("call")
                || mnem.starts_with("bar.warp.sync")
                || mnem.starts_with("fence.")
                || mnem.starts_with("membar.")
                || mnem.starts_with("prefetch.")
                || mnem.starts_with("cp.async.bulk.prefetch")
                || mnem.starts_with("setmaxnreg.")
                || mnem.starts_with("wgmma.fence")
                || mnem.starts_with("wgmma.commit_group")
                || mnem.starts_with("wgmma.wait_group")
                || mnem.starts_with("tcgen05.fence")
                || mnem.starts_with("st.param.")
                || mnem.starts_with("st.local.")
            {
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

            if mnem.starts_with("cp.async.wait")
                || mnem.starts_with("cp.async.commit")
                || mnem.starts_with("cp.async.bulk.wait")
                || mnem.starts_with("cp.async.bulk.commit")
            {
                let bulk = mnem.starts_with("cp.async.bulk.");
                let (kind, lag) = match mnem {
                    "cp.async.commit_group" | "cp.async.bulk.commit_group" => {
                        (SyncKind::AsyncCommit, 0)
                    }
                    "cp.async.wait_all" => (SyncKind::AsyncWaitAll, 0),
                    "cp.async.wait_group"
                    | "cp.async.bulk.wait_group"
                    | "cp.async.bulk.wait_group.read" => {
                        let n = ops
                            .first()
                            .and_then(|v| v.trim().parse::<u8>().ok())
                            .ok_or_else(|| format!("Invalid pending group count {mnem}"))?;
                        (SyncKind::AsyncWait, i64::from(n))
                    }
                    _ => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unsupported async operation {mnem}"),
                        });
                        continue;
                    }
                };
                op_counter += 1;
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind,
                    src_unit: if bulk {
                        "TMA_ENGINE"
                    } else {
                        "CP_ASYNC_ENGINE"
                    }
                    .into(),
                    dst_unit: unit_hint,
                    channel: if bulk { "bulk_group" } else { "copy_group" }.into(),
                    slot_index: None,
                    sem_class: "async_group".into(),
                    flag_id: 0,
                    mode_id: i64::from(mnem.ends_with(".read")),
                    explicit_lag: lag,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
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
                    dst_unit: group0.to_string(),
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
                if !ops.is_empty() && !ops[0].contains('[') && is_reg_token(&ops[0]) {
                    let state_dst = get_def(&ops[0]);
                    bb_insts.push(CfgInst::AssignSym {
                        dst: state_dst,
                        expr: SymExpr::Const(0),
                        uses: Vec::new(),
                    });
                }
                if mnem.contains("expect_tx") {
                    let tx_bytes = ops
                        .last()
                        .filter(|o| !o.contains('['))
                        .map(|o| parse_atom_sym(o, &sst.use_map, contract, arch));
                    op_counter += 1;
                    bb_insts.push(CfgInst::LifecycleEvent {
                        op_id: op_counter,
                        kind: LifecycleKind::BarrierExpectTx,
                        unit: unit_hint.clone(),
                        space: "smem".into(),
                        target: chan.clone(),
                        slot_index: slot.clone(),
                        byte_len: tx_bytes.clone(),
                        mode_id: 0,
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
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
                    if mnem.starts_with("mbarrier.pending_count") {
                        bb_insts.push(CfgInst::AssignSym {
                            dst: dst_p,
                            expr: SymExpr::Const(0),
                            uses: Vec::new(),
                        });
                    } else {
                        bb_insts.push(CfgInst::AssignBool {
                            dst: dst_p,
                            expr: BoolExpr::Lit(true),
                            uses: Vec::new(),
                        });
                    }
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
                let mut wait_uses = collect_uses(&pred_regs);
                if let Some(ref sl_e) = slot {
                    append_sym_vars_to_uses(sl_e, &mut wait_uses);
                }
                if mnem.contains(".parity") && ops.len() >= 3 && !ops[2].contains('[') {
                    let parity_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                    append_sym_vars_to_uses(&parity_e, &mut wait_uses);
                    sync_parities.insert(op_counter, parity_e);
                }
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
                    uses: wait_uses,
                });
                continue;
            }

            if (mnem.starts_with("cp.async.bulk")
                || mnem.starts_with("cp.reduce.async.bulk")
                || mnem.starts_with("cp.async.cg")
                || mnem.starts_with("cp.async.ca"))
                && ops.len() >= 2
            {
                let dst_hint_space = if mnem.contains(".shared")
                    && !mnem.starts_with("cp.async.bulk.global")
                    && !mnem.starts_with("cp.async.bulk.tensor.1d.global")
                    && !mnem.starts_with("cp.async.bulk.tensor.2d.global")
                    && !mnem.starts_with("cp.async.bulk.tensor.3d.global")
                    && !mnem.starts_with("cp.async.bulk.tensor.4d.global")
                    && !mnem.starts_with("cp.async.bulk.tensor.5d.global")
                    && !mnem.starts_with("cp.reduce.async.bulk.global")
                    && !mnem.starts_with("cp.reduce.async.bulk.tensor")
                {
                    Some("smem")
                } else {
                    None
                };
                let src_hint_space = if dst_hint_space.is_none() && mnem.contains(".shared") {
                    Some("smem")
                } else {
                    None
                };
                let dst_ptr = resolve_mem_operand_in_space(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    dst_hint_space,
                );
                let src_ptr = resolve_mem_operand_in_space(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    src_hint_space,
                );
                let smem_align = arch
                    .sram_alignment("smem")
                    .map_or(arch.dma_min_granularity_bytes, |a| a);
                let is_tensor_bulk = mnem.starts_with("cp.async.bulk.tensor")
                    || mnem.starts_with("cp.reduce.async.bulk.tensor");
                let mut expect_bytes_opt = pending_expect_tx
                    .as_ref()
                    .and_then(|(_, _, b_opt)| b_opt.clone());
                let gm_tensor_spec = src_ptr
                    .as_ref()
                    .filter(|p| p.space == "gm")
                    .or_else(|| dst_ptr.as_ref().filter(|p| p.space == "gm"))
                    .and_then(|p| contract.tensors.get(&p.buffer));
                let box_bytes = match gm_tensor_spec {
                    Some(t) => match &t.tma_descriptor {
                        Some(td) => td.computed_box_bytes().ok().map(SymExpr::Const),
                        None => t
                            .tma_box_bytes_expr
                            .as_deref()
                            .map(kverify_ir::expr::parse_contract_expr)
                            .transpose()?,
                    },
                    None => None,
                };
                let mut shared_mbar_consumers = 1usize;
                let mut matched_later_expect = false;
                if mnem.contains("mbarrier::complete_tx") && ops.len() >= 3 && ops[2].contains('[')
                {
                    let (target_chan, target_slot) = resolve_mbar_channel_and_slot(
                        &ops[2..3],
                        &sst.use_map,
                        &ptr_env,
                        &shared_buffers,
                        contract,
                        arch,
                    );
                    if is_tensor_bulk {
                        op_counter += 1;
                        bb_insts.push(CfgInst::LifecycleEvent {
                            op_id: op_counter,
                            kind: LifecycleKind::BarrierCompleteTx,
                            unit: "TMA_ENGINE".into(),
                            space: "smem".into(),
                            target: target_chan.clone(),
                            slot_index: target_slot.clone(),
                            byte_len: box_bytes.clone(),
                            mode_id: 0,
                            inst_guard: inst_guard.clone(),
                            uses: collect_uses(&pred_regs),
                        });
                    }
                    shared_mbar_consumers = 0;
                    for peer in &ssa_blocks[bb].stmts {
                        let pp = &payloads[peer.payload_id];
                        if pp.mnemonic.contains("mbarrier::complete_tx")
                            && pp.ops.len() >= 3
                            && pp.ops[2].contains('[')
                        {
                            let (pchan, pslot) = resolve_mbar_channel_and_slot(
                                &pp.ops[2..3],
                                &peer.use_map,
                                &ptr_env,
                                &shared_buffers,
                                contract,
                                arch,
                            );
                            if pchan == target_chan && pslot == target_slot {
                                shared_mbar_consumers += 1;
                            }
                        }
                    }
                    if expect_bytes_opt.is_none() {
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
                            } else if nmn.starts_with("mbarrier.arrive")
                                && nmn.contains("expect_tx")
                            {
                                let (nchan, nslot) = resolve_mbar_channel_and_slot(
                                    &np.ops,
                                    &nxt.use_map,
                                    &ptr_env,
                                    &shared_buffers,
                                    contract,
                                    arch,
                                );
                                if nchan == target_chan && nslot == target_slot {
                                    matched_later_expect = true;
                                    if let Some(last_op) =
                                        np.ops.last().filter(|o| !o.contains('['))
                                    {
                                        let raw_tx =
                                            parse_atom_sym(last_op, &nxt.use_map, contract, arch);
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
                }
                let contract_slice_opt = src_ptr
                    .as_ref()
                    .filter(|p| p.space == "gm")
                    .or_else(|| dst_ptr.as_ref().filter(|p| p.space == "gm"))
                    .and_then(|gp| contract.tensors.get(&gp.buffer))
                    .and_then(|tb| tb.logical_slice_bytes_per_block_expr.as_ref())
                    .and_then(|es| kverify_ir::expr::parse_contract_expr(es).ok());
                let nbytes = if is_tensor_bulk {
                    if let Some(cs) = box_bytes.or(contract_slice_opt) {
                        cs
                    } else if shared_mbar_consumers <= 1 {
                        match expect_bytes_opt {
                            Some(eb) => eb,
                            None => SymExpr::Const(smem_align),
                        }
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
                let is_bulk =
                    mnem.starts_with("cp.async.bulk") || mnem.starts_with("cp.reduce.async.bulk");
                let dma_unit = if is_bulk {
                    "TMA_ENGINE"
                } else {
                    "CP_ASYNC_ENGINE"
                };
                units_used.insert(dma_unit.into());
                let cp_align = if is_bulk || mnem.starts_with("cp.async.cg") {
                    smem_align
                } else {
                    match &nbytes {
                        SymExpr::Const(v) if *v == 4 || *v == 8 || *v == smem_align => *v,
                        _ => 4,
                    }
                };
                let fenced_flag = if is_bulk { proxy_fenced } else { true };
                let tmap_fenced_mode = if tensormap_fenced { 1 } else { 0 };
                let is_reduce_bulk = mnem.starts_with("cp.reduce.async.bulk");
                let tma_rank = parse_tma_tensor_rank(mnem);
                let src_smem_meta = src_ptr
                    .as_ref()
                    .filter(|p| p.space == "smem")
                    .map(|p| (p.buffer.clone(), p.byte_offset.clone()));
                let dst_smem_meta = dst_ptr
                    .as_ref()
                    .filter(|p| p.space == "smem")
                    .map(|p| (p.buffer.clone(), p.byte_offset.clone()));
                if let Some(sp) = src_ptr {
                    if is_tensor_bulk && sp.space == "gm" {
                        let coords = parse_tma_coords(&ops[1], &sst.use_map, contract, arch);
                        let mut tma_uses = collect_uses(&pred_regs);
                        for ce in &coords {
                            append_sym_vars_to_uses(ce, &mut tma_uses);
                        }
                        if let Some((_, ref sm_off)) = dst_smem_meta {
                            append_sym_vars_to_uses(sm_off, &mut tma_uses);
                        }
                        append_sym_vars_to_uses(&nbytes, &mut tma_uses);
                        op_counter += 1;
                        tma_transfers.push(TmaTransferRecord {
                            op_id: op_counter,
                            tensor: sp.buffer.clone(),
                            is_write: false,
                            rank: tma_rank,
                            coords,
                            smem_buffer: dst_smem_meta.as_ref().map(|(b, _)| b.clone()),
                            smem_offset: dst_smem_meta.as_ref().map(|(_, o)| o.clone()),
                        });
                        bb_insts.push(CfgInst::LifecycleEvent {
                            op_id: op_counter,
                            kind: LifecycleKind::TmaTensorRead,
                            unit: dma_unit.into(),
                            space: "gm".to_string(),
                            target: sp.buffer,
                            slot_index: None,
                            byte_len: Some(nbytes.clone()),
                            mode_id: tmap_fenced_mode,
                            inst_guard: inst_guard.clone(),
                            uses: tma_uses,
                        });
                    } else {
                        let mut rd_uses = collect_uses(&pred_regs);
                        append_sym_vars_to_uses(&sp.byte_offset, &mut rd_uses);
                        append_sym_vars_to_uses(&nbytes, &mut rd_uses);
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: dma_unit.into(),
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
                            uses: rd_uses,
                            val_uses: Vec::new(),
                        });
                    }
                }
                if let Some(dp) = dst_ptr {
                    if is_tensor_bulk && dp.space == "gm" {
                        let coords = parse_tma_coords(&ops[0], &sst.use_map, contract, arch);
                        let mut tma_uses = collect_uses(&pred_regs);
                        for ce in &coords {
                            append_sym_vars_to_uses(ce, &mut tma_uses);
                        }
                        if let Some((_, ref sm_off)) = src_smem_meta {
                            append_sym_vars_to_uses(sm_off, &mut tma_uses);
                        }
                        append_sym_vars_to_uses(&nbytes, &mut tma_uses);
                        if is_reduce_bulk {
                            op_counter += 1;
                            tma_transfers.push(TmaTransferRecord {
                                op_id: op_counter,
                                tensor: dp.buffer.clone(),
                                is_write: false,
                                rank: tma_rank,
                                coords: coords.clone(),
                                smem_buffer: src_smem_meta.as_ref().map(|(b, _)| b.clone()),
                                smem_offset: src_smem_meta.as_ref().map(|(_, o)| o.clone()),
                            });
                            bb_insts.push(CfgInst::LifecycleEvent {
                                op_id: op_counter,
                                kind: LifecycleKind::TmaTensorRead,
                                unit: dma_unit.into(),
                                space: "gm".to_string(),
                                target: dp.buffer.clone(),
                                slot_index: None,
                                byte_len: Some(nbytes.clone()),
                                mode_id: tmap_fenced_mode,
                                inst_guard: inst_guard.clone(),
                                uses: tma_uses.clone(),
                            });
                        }
                        op_counter += 1;
                        tma_transfers.push(TmaTransferRecord {
                            op_id: op_counter,
                            tensor: dp.buffer.clone(),
                            is_write: true,
                            rank: tma_rank,
                            coords,
                            smem_buffer: src_smem_meta.as_ref().map(|(b, _)| b.clone()),
                            smem_offset: src_smem_meta.as_ref().map(|(_, o)| o.clone()),
                        });
                        bb_insts.push(CfgInst::LifecycleEvent {
                            op_id: op_counter,
                            kind: LifecycleKind::TmaTensorWrite,
                            unit: dma_unit.into(),
                            space: "gm".to_string(),
                            target: dp.buffer,
                            slot_index: None,
                            byte_len: Some(nbytes),
                            mode_id: tmap_fenced_mode,
                            inst_guard: inst_guard.clone(),
                            uses: tma_uses,
                        });
                    } else {
                        let is_smem_dst = dp.space == "smem";
                        let mut wr_uses = collect_uses(&pred_regs);
                        append_sym_vars_to_uses(&dp.byte_offset, &mut wr_uses);
                        append_sym_vars_to_uses(&nbytes, &mut wr_uses);
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: dma_unit.into(),
                            kind: if is_reduce_bulk && dp.space == "gm" {
                                MemKind::AtomicRmw
                            } else {
                                MemKind::Write
                            },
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
                            uses: wr_uses,
                            val_uses: Vec::new(),
                        });
                        if is_smem_dst && is_bulk {
                            proxy_fenced = false;
                        }
                    }
                }
                if mnem.contains("mbarrier::complete_tx")
                    && pending_expect_tx.is_none()
                    && ops.len() >= 3
                    && ops[2].contains('[')
                {
                    if matched_later_expect {
                        saw_inline_mbar_tx = true;
                    } else {
                        let (mbar_chan, mbar_slot) = resolve_mbar_channel_and_slot(
                            &ops[2..3],
                            &sst.use_map,
                            &ptr_env,
                            &shared_buffers,
                            contract,
                            arch,
                        );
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
                            src_unit: dma_unit.into(),
                            dst_unit: consumer_eng,
                            channel: mbar_chan,
                            slot_index: mbar_slot,
                            sem_class: "mbarrier".to_string(),
                            flag_id: 0,
                            mode_id: 0,
                            explicit_lag: 0,
                            inst_guard: inst_guard.clone(),
                            uses: collect_uses(&pred_regs),
                        });
                    }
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
                        src_unit: dma_unit.into(),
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
                if mnem.starts_with("tcgen05.mma") {
                    op_counter += 1;
                    bb_insts.push(CfgInst::LifecycleEvent {
                        op_id: op_counter,
                        kind: LifecycleKind::PoolEngineWrite,
                        unit: eng.clone(),
                        space: "tmem".to_string(),
                        target: "tcgen05_engine".to_string(),
                        slot_index: None,
                        byte_len: None,
                        mode_id: if mnem.contains("cta_group::2") { 2 } else { 1 },
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
                }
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
                let nbytes = if ops.len() >= 3 && !mnem.contains("kind::") {
                    parse_atom_sym(&ops[2], &sst.use_map, contract, arch)
                } else {
                    SymExpr::Const(smem_align)
                };
                if let Some(sp) = smem_ptr {
                    if sp.space == "smem" {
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

            if mnem.starts_with("ldmatrix.") && ops.len() >= 2 {
                units_used.insert(unit_hint.clone());
                let hint_sp = if mnem.contains(".shared") {
                    Some("smem")
                } else {
                    None
                };
                if let Some(pi) = resolve_mem_operand_in_space(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    hint_sp,
                ) {
                    if pi.space != "local" {
                        let smem_align = arch
                            .sram_alignment(&pi.space)
                            .map_or(arch.dma_min_granularity_bytes, |a| a);
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: unit_hint,
                            kind: MemKind::Read,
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
                    }
                }
                for d_ssa in sst.def_map.values() {
                    bb_insts.push(CfgInst::OpaqueCompute {
                        dst: Some(d_ssa.clone()),
                        mnemonic: mnem.to_string(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                continue;
            }

            if mnem.starts_with("stmatrix.") && mnem.contains(".shared") && ops.len() >= 2 {
                units_used.insert(unit_hint.clone());
                match resolve_mem_operand_in_space(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    Some("smem"),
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

            if (mnem.starts_with("atom.") || mnem.starts_with("red.")) && ops.len() >= 2 {
                let addr_idx = if ops[0].contains('[') { 0 } else { 1 };
                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                if !ops[0].contains('[') {
                    for d_ssa in sst.def_map.values() {
                        let unk_tag = format!("ptx:atom_old:{}", d_ssa);
                        bb_insts.push(CfgInst::AssignSym {
                            dst: d_ssa.clone(),
                            expr: SymExpr::UnknownVal(unk_tag),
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
                        if pi.space != "local" {
                            let val_idx = addr_idx + 1;
                            let mut atom_val_uses = Vec::new();
                            let parse_atom_val =
                                |tok_raw: &str, uses_out: &mut Vec<String>| -> Option<ValueExpr> {
                                    let v_tok = tok_raw.trim();
                                    if let Some(sv) = sst.use_map.get(v_tok) {
                                        uses_out.push(sv.clone());
                                        Some(ValueExpr::Var(sv.clone()))
                                    } else if v_tok.parse::<i64>().is_ok()
                                        || v_tok.starts_with("0f")
                                        || v_tok.starts_with("0F")
                                    {
                                        Some(ValueExpr::F32(v_tok.to_string()))
                                    } else {
                                        None
                                    }
                                };
                            let a_ty = if mnem.contains(".f32") {
                                if mnem.contains(".noftz") {
                                    "f32"
                                } else {
                                    "f32_ftz"
                                }
                            } else if mnem.contains(".f16") {
                                "f16"
                            } else if mnem.contains(".bf16") {
                                "bf16"
                            } else if mnem.contains(".f64") {
                                "f64"
                            } else if mnem.contains(".u64")
                                || mnem.contains(".b64")
                                || mnem.contains(".s64")
                            {
                                "u64"
                            } else {
                                "u32"
                            };
                            let known_op = if mnem.contains(".add.") {
                                Some("add")
                            } else if mnem.contains(".min.") {
                                Some("min")
                            } else if mnem.contains(".max.") {
                                Some("max")
                            } else if mnem.contains(".exch.") {
                                Some("exch")
                            } else if mnem.contains(".and.") {
                                Some("and")
                            } else if mnem.contains(".or.") {
                                Some("or")
                            } else if mnem.contains(".xor.") {
                                Some("xor")
                            } else if mnem.contains(".inc.") {
                                Some("inc")
                            } else if mnem.contains(".dec.") {
                                Some("dec")
                            } else if mnem.contains(".cas.") {
                                Some("cas")
                            } else {
                                None
                            };
                            let atom_v_expr = match known_op {
                                Some("cas") if val_idx + 1 < ops.len() => {
                                    let cmp_arg = parse_atom_val(&ops[val_idx], &mut atom_val_uses);
                                    let swp_arg =
                                        parse_atom_val(&ops[val_idx + 1], &mut atom_val_uses);
                                    match (cmp_arg, swp_arg) {
                                        (Some(ce), Some(se)) => Some(ValueExpr::Binary {
                                            op: format!("atomic_cas_{}", a_ty),
                                            lhs: Box::new(ce),
                                            rhs: Box::new(se),
                                            commutative: false,
                                        }),
                                        _ => None,
                                    }
                                }
                                Some(a_op) if a_op != "cas" && val_idx < ops.len() => {
                                    parse_atom_val(&ops[val_idx], &mut atom_val_uses).map(|arg_e| {
                                        ValueExpr::Unary {
                                            op: format!("atomic_{}_{}", a_op, a_ty),
                                            arg: Box::new(arg_e),
                                        }
                                    })
                                }
                                _ => None,
                            };
                            op_counter += 1;
                            bb_insts.push(CfgInst::MemAccess {
                                op_id: op_counter,
                                unit: unit_hint,
                                kind: MemKind::AtomicRmw,
                                space: pi.space,
                                buffer: pi.buffer,
                                logical_lo: pi.byte_offset.clone(),
                                logical_hi: SymExpr::add(
                                    pi.byte_offset.clone(),
                                    SymExpr::Const(width),
                                ),
                                physical_lo: pi.byte_offset.clone(),
                                physical_hi: SymExpr::add(pi.byte_offset, SymExpr::Const(width)),
                                alignment_req: width.min(8),
                                inst_guard,
                                dcci_covered: false,
                                proxy_fenced,
                                value_expr: atom_v_expr,
                                uses: collect_uses(&pred_regs),
                                val_uses: atom_val_uses,
                            });
                        }
                    }
                }
                continue;
            }

            if (mnem.starts_with("ld.local") || mnem.starts_with("ld.const")) && !ops.is_empty() {
                for d_ssa in sst.def_map.values() {
                    let sym_v = SymExpr::Var(format!("__local_{}", d_ssa));
                    sym_preview.insert(d_ssa.clone(), sym_v.clone());
                    bb_insts.push(CfgInst::AssignSym {
                        dst: d_ssa.clone(),
                        expr: sym_v,
                        uses: pred_regs.clone(),
                    });
                }
                continue;
            }

            if mnem.starts_with("ld.") && ops.len() >= 2 {
                let d0 = ops[0].trim_matches(|c| c == '{' || c == '}').trim();
                let raw_dsts: Vec<&str> = d0
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| is_reg_token(s))
                    .collect();
                let dst_list: Vec<String> = raw_dsts.iter().map(|s| get_def(s)).collect();
                let dst = match dst_list.first() {
                    Some(d) => d.clone(),
                    None => get_def(&ops[0]),
                };

                let inner_p = ops[1]
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .trim();
                if !mnem.contains(".global") && !mnem.contains(".shared") {
                    let (b_tok, off_val) = parse_param_base_and_offset(inner_p)?;
                    let b_ssa = match sst.use_map.get(b_tok) {
                        Some(s) => s.clone(),
                        None => b_tok.to_string(),
                    };
                    if let Some((pk, poff)) = param_ptr_env.get(&b_ssa).cloned() {
                        let elem_step =
                            if mnem.contains(".b8") || mnem.contains(".u8") || mnem.contains(".s8")
                            {
                                1i64
                            } else if mnem.contains(".b16")
                                || mnem.contains(".u16")
                                || mnem.contains(".s16")
                            {
                                2i64
                            } else if mnem.contains(".b64")
                                || mnem.contains(".u64")
                                || mnem.contains(".s64")
                                || mnem.contains(".f64")
                            {
                                8i64
                            } else {
                                4i64
                            };
                        let is_fp = mnem.contains(".f16")
                            || mnem.contains(".bf16")
                            || mnem.contains(".f32")
                            || mnem.contains(".f64");
                        let iter_dsts = if raw_dsts.is_empty() {
                            vec![ops[0].as_str()]
                        } else {
                            raw_dsts
                        };
                        for (lane_i, orig_d) in iter_dsts.iter().enumerate() {
                            let d_each = get_def(orig_d);
                            let cur_off = poff
                                .checked_add(off_val)
                                .ok_or("PTX parameter offset overflow")?
                                .checked_add((lane_i as i64) * elem_step)
                                .ok_or("PTX parameter lane offset overflow")?;
                            let (cands, primary, ve) = resolve_param_scalar_sym(
                                Some(pk.as_str()),
                                cur_off,
                                None,
                                inner_p,
                                Some((mnem, &param_extents)),
                                &param_map,
                                contract,
                            );

                            if is_fp {
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: d_each,
                                    val: ValueExpr::F32(format!("fp_param:{}", primary)),
                                    uses: collect_uses(&pred_regs),
                                });
                            } else if let Some(tkey) =
                                cands.iter().find(|k| contract.tensors.contains_key(*k))
                            {
                                let tb = &contract.tensors[tkey];
                                let pinfo = PtrInfo {
                                    space: "gm".to_string(),
                                    buffer: tkey.clone(),
                                    byte_offset: SymExpr::Const(0),
                                    byte_len: None,
                                    elem_bytes: tb.elem_bytes,
                                };
                                ptr_env.insert(d_each.clone(), pinfo.clone());
                                bb_insts.push(CfgInst::AssignPtr {
                                    dst: d_each,
                                    ptr: pinfo,
                                    uses: collect_uses(&pred_regs),
                                });
                            } else {
                                let wrapped = wrap_pred_sym(orig_d, ve);
                                sym_preview.insert(d_each.clone(), wrapped.clone());
                                bb_insts.push(CfgInst::AssignSym {
                                    dst: d_each,
                                    expr: wrapped,
                                    uses: collect_uses(&pred_regs),
                                });
                            }
                        }
                        continue;
                    }
                }

                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                let ld_hint_sp = if mnem.contains(".shared") {
                    Some("smem")
                } else {
                    None
                };
                match resolve_mem_operand_in_space(
                    &ops[1],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    ld_hint_sp,
                ) {
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved pointer in '{}'", p.raw_text),
                        });
                    }
                    Some(pi) => {
                        if pi.space == "local" {
                            let all_dsts = if dst_list.is_empty() {
                                vec![dst]
                            } else {
                                dst_list
                            };
                            for d_each in all_dsts {
                                let sym_v = SymExpr::Var(format!("__local_{}", d_each));
                                sym_preview.insert(d_each.clone(), sym_v.clone());
                                bb_insts.push(CfgInst::AssignSym {
                                    dst: d_each,
                                    expr: sym_v,
                                    uses: pred_regs.clone(),
                                });
                            }
                            continue;
                        }
                        if mnem.contains("shared::cluster") {
                            op_counter += 1;
                            bb_insts.push(CfgInst::LifecycleEvent {
                                op_id: op_counter,
                                kind: LifecycleKind::ClusterSharedAccess,
                                unit: unit_hint.clone(),
                                space: "cluster".to_string(),
                                target: pi.buffer.clone(),
                                slot_index: None,
                                byte_len: None,
                                mode_id: 0,
                                inst_guard: inst_guard.clone(),
                                uses: collect_uses(&pred_regs),
                            });
                        }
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
                            inst_guard: inst_guard.clone(),
                            dcci_covered: false,
                            proxy_fenced,
                            value_expr: None,
                            uses: collect_uses(&pred_regs),
                            val_uses: Vec::new(),
                        });
                        if pi.space == "smem" && tmem_smem_slots.contains(&pi.buffer) {
                            let all_dsts = if dst_list.is_empty() {
                                vec![dst]
                            } else {
                                dst_list
                            };
                            for d_each in all_dsts {
                                sym_preview.insert(d_each.clone(), SymExpr::Const(0));
                                bb_insts.push(CfgInst::AssignSym {
                                    dst: d_each,
                                    expr: SymExpr::Const(0),
                                    uses: pred_regs.clone(),
                                });
                            }
                            continue;
                        }
                        let all_dsts = if dst_list.is_empty() {
                            vec![dst]
                        } else {
                            dst_list
                        };
                        let n_lanes = (all_dsts.len() as i64).max(1);
                        let lane_step = (width / n_lanes).max(1);
                        let has_idx_dom = contract
                            .tensors
                            .get(&pi.buffer)
                            .and_then(|t| t.index_domain.as_ref())
                            .is_some();
                        for (lane_k, d_each) in all_dsts.iter().enumerate() {
                            if has_idx_dom || !d_each.starts_with("%f") {
                                let lane_off = SymExpr::add(
                                    pi.byte_offset.clone(),
                                    SymExpr::Const((lane_k as i64) * lane_step),
                                );
                                bb_insts.push(CfgInst::AssignSym {
                                    dst: d_each.clone(),
                                    expr: SymExpr::UninterpretedLoad {
                                        tensor: pi.buffer.clone(),
                                        bits: u8::try_from(lane_step * 8)
                                            .map_err(|_| format!("Invalid width for {mnem}"))?,
                                        signed: mnem
                                            .split('.')
                                            .any(|t| matches!(t, "s8" | "s16" | "s32" | "s64")),
                                        index: Box::new(lane_off),
                                    },
                                    uses: collect_uses(&pred_regs),
                                });
                            }
                        }
                        if !has_idx_dom {
                            for (d_idx, d_each) in all_dsts.into_iter().enumerate() {
                                let lane_off = SymExpr::add(
                                    pi.byte_offset.clone(),
                                    SymExpr::Const((d_idx as i64) * lane_step),
                                );
                                let base_in = ValueExpr::Input {
                                    tensor: pi.buffer.clone(),
                                    byte_offset: lane_off,
                                };
                                let val = if sst.pred_reg.is_some() {
                                    let prev_opt = raw_dsts
                                        .get(d_idx)
                                        .and_then(|od| sst.use_map.get(*od))
                                        .cloned();
                                    match prev_opt {
                                        Some(prev_ssa) => ValueExpr::Select {
                                            cond: format!("{:?}", inst_guard),
                                            cond_bool: Some(Box::new(inst_guard.clone())),
                                            then_val: Box::new(base_in),
                                            else_val: Box::new(ValueExpr::Var(prev_ssa)),
                                        },
                                        None => base_in,
                                    }
                                } else {
                                    base_in
                                };
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: d_each,
                                    val,
                                    uses: collect_uses(&pred_regs),
                                });
                            }
                        }
                    }
                }
                continue;
            }

            if mnem.starts_with("st.") && ops.len() >= 2 {
                let width = type_bytes(mnem);
                units_used.insert(unit_hint.clone());
                if mnem.starts_with("st.async.") && ops.len() >= 3 && ops[2].contains('[') {
                    let (chan, slot) = resolve_mbar_channel_and_slot(
                        &ops[2..3],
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
                        src_unit: unit_hint.clone(),
                        dst_unit: unit_hint.clone(),
                        channel: chan,
                        slot_index: slot,
                        sem_class: "mbarrier".to_string(),
                        flag_id: 0,
                        mode_id: 0,
                        explicit_lag: 0,
                        inst_guard: inst_guard.clone(),
                        uses: collect_uses(&pred_regs),
                    });
                }
                let st_hint_sp = if mnem.contains(".shared") {
                    Some("smem")
                } else {
                    None
                };
                match resolve_mem_operand_in_space(
                    &ops[0],
                    &sst.use_map,
                    &ptr_env,
                    &shared_buffers,
                    contract,
                    arch,
                    st_hint_sp,
                ) {
                    None => {
                        bb_insts.push(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved pointer in '{}'", p.raw_text),
                        });
                    }
                    Some(pi) => {
                        if pi.space == "local" {
                            continue;
                        }
                        if mnem.contains("shared::cluster") {
                            op_counter += 1;
                            bb_insts.push(CfgInst::LifecycleEvent {
                                op_id: op_counter,
                                kind: LifecycleKind::ClusterSharedAccess,
                                unit: unit_hint.clone(),
                                space: "cluster".to_string(),
                                target: pi.buffer.clone(),
                                slot_index: None,
                                byte_len: None,
                                mode_id: 0,
                                inst_guard: inst_guard.clone(),
                                uses: collect_uses(&pred_regs),
                            });
                        }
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
                            } else if tk.parse::<i64>().is_ok()
                                || tk.starts_with("0f")
                                || tk.starts_with("0F")
                            {
                                let lane_bits = u32::try_from(width * 8 / st_toks.len() as i64)
                                    .map_err(|_| "Invalid store width")?;
                                lane_exprs.push(
                                    if mnem.contains(".f32")
                                        || tk.starts_with("0f")
                                        || tk.starts_with("0F")
                                    {
                                        ValueExpr::F32((*tk).to_string())
                                    } else {
                                        ValueExpr::integer_literal(tk, lane_bits)?
                                    },
                                );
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
                            space: pi.space.clone(),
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
                        if pi.space == "smem" {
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

        if let Some(ref prev_site) = active_site {
            loc_table.register_insts(&bb_insts[stamped_inst_len..], prev_site);
        }

        while scanned_inst_len < bb_insts.len() {
            match &bb_insts[scanned_inst_len] {
                CfgInst::AssignVal { dst, .. } => {
                    val_tainted_regs.insert(dst.clone());
                }
                CfgInst::OpaqueCompute { dst: Some(dst), .. } => {
                    val_tainted_regs.insert(dst.clone());
                }
                CfgInst::AssignSym { dst, uses, .. } => {
                    if uses.iter().any(|u| val_tainted_regs.contains(u)) {
                        val_tainted_regs.insert(dst.clone());
                    }
                }
                _ => {}
            }
            scanned_inst_len += 1;
        }
        proxy_fence_out[bb] = proxy_fenced;
        tensormap_fence_out[bb] = tensormap_fenced;
        cfg_blocks[bb].insts = bb_insts;
    }

    let mut prog = CfgProgram {
        name: kernel_name,
        frontend: "ptx".to_string(),
        core_role: CoreRole::Single,
        entry: 0,
        blocks: cfg_blocks,
        units_used,
        structured_loops: Vec::new(),
        abi_bindings,
        launch_reqs,
        locations: loc_table,
        sync_parities,
        tma_transfers,
    };
    prog.recompute_cfg_edges();
    let witness = if strict_abi_errors.is_empty() {
        division::zero_input_division_witness(
            &flat,
            &payloads,
            shared_buffers,
            &prog,
            &param_extents,
            contract,
            arch,
        )
    } else {
        None
    };
    Ok((prog, witness))
}
