use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, LifecycleKind, MemKind, PtrInfo, SyncKind, Terminator,
};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};

use crate::ssa_builder::{build_cytron_ssa, RawBlock, RawStmt, RawTerm};

fn strip_ptx_comments_and_flatten(text: &str) -> Vec<String> {
    let mut raw_lines = crate::ptx_lexer::lex_and_group_ptx_statements(text);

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

fn isolate_target_entry(lines: Vec<String>, target_kernel: &str) -> Result<Vec<String>, String> {
    let mut func_defs: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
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
                                body_lines.push(bl.clone());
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

    let mut raw_entry = Vec::new();
    for ln in lines.iter().take(chosen_idx) {
        if ln.contains(".shared ") || ln.contains(".const ") {
            raw_entry.push(ln.clone());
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
        raw_entry.push(ln.clone());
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
    for ln in raw_entry {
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
                for fl in fbody {
                    let ft = fl.trim();
                    if ft.ends_with(':') && !ft.contains(' ') {
                        flabels.insert(ft[..ft.len() - 1].to_string());
                    }
                }
                for fl in fbody {
                    if let Some(ren) = alpha_rename_func_line(
                        fl,
                        inl_counter,
                        &formal_to_actual,
                        &flabels,
                        &shared_syms,
                        &ret_lbl,
                    ) {
                        out.push(ren);
                    }
                }
                out.push(format!("{}:", ret_lbl));
                call_param_vals.clear();
                continue;
            }
        }
        out.push(ln);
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
                    let mut mods = toks[..toks.len() - 1].join(" ");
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
            t_i += 1;
        } else if !is_fp && d_i < rem_dims.len() {
            param_map.insert(raw_p.clone(), rem_dims[d_i].clone());
            d_i += 1;
        }
    }

    (param_map, fp_declared_params)
}

#[derive(Debug, Clone)]
struct SharedArena {
    arena_name: Option<String>,
    symbols: BTreeMap<String, (String, i64)>,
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

fn align_up_i64(val: i64, align: i64) -> i64 {
    if align <= 1 {
        return val;
    }
    let rem = val.rem_euclid(align);
    if rem == 0 {
        val
    } else {
        val + (align - rem)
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
        ".b8" | ".u8" | ".s8" => Some(1),
        ".b16" | ".u16" | ".s16" | ".f16" | ".bf16" => Some(2),
        ".b32" | ".u32" | ".s32" | ".f32" => Some(4),
        ".b64" | ".u64" | ".s64" | ".f64" => Some(8),
        ".b128" => Some(16),
        _ => None,
    }
}

fn discover_shared_buffers(lines: &[String]) -> SharedArena {
    let mut static_decls: Vec<(String, i64, i64)> = Vec::new();
    let mut extern_decls: Vec<(String, i64)> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    for ln in lines {
        let trimmed = ln.trim();
        let Some(pos) = trimmed.find(".shared ") else {
            continue;
        };
        if !is_shared_decl_prefix(&trimmed[..pos]) {
            continue;
        }
        let after = trimmed[pos + 8..].trim_end_matches(';').trim();
        let toks: Vec<&str> = after.split_whitespace().collect();
        let mut align_opt: Option<i64> = None;
        let mut elem_b: i64 = 4;
        let mut decl_start_idx = 0usize;
        let mut idx = 0usize;
        while idx < toks.len() {
            let tk = toks[idx];
            if tk == ".align" && idx + 1 < toks.len() {
                if let Ok(av) = toks[idx + 1].parse::<i64>() {
                    align_opt = Some(av.max(1));
                }
                idx += 2;
                decl_start_idx = idx;
                continue;
            }
            if let Some(eb) = shared_decl_elem_bytes(tk) {
                elem_b = eb;
                idx += 1;
                decl_start_idx = idx;
                continue;
            }
            if tk.starts_with('.') {
                idx += 1;
                decl_start_idx = idx;
                continue;
            }
            break;
        }
        if decl_start_idx >= toks.len() {
            continue;
        }
        let align = match align_opt {
            Some(a) => a,
            None => elem_b.max(1),
        };
        let tail = toks[decl_start_idx..].join(" ");
        for item in tail.split(',') {
            let clean_item = item.split('=').next().map_or("", |s| s.trim());
            if clean_item.is_empty() {
                continue;
            }
            if let Some(br) = clean_item.find('[') {
                let name = clean_item[..br].trim();
                if name.is_empty()
                    || name.starts_with('.')
                    || name.starts_with('%')
                    || name.contains('(')
                    || !seen_names.insert(name.to_string())
                {
                    continue;
                }
                let count_s = clean_item[br + 1..]
                    .split(']')
                    .next()
                    .map_or("", |s| s.trim());
                if count_s.is_empty() {
                    extern_decls.push((name.to_string(), align));
                } else if let Ok(cnt) = count_s.parse::<i64>() {
                    static_decls.push((name.to_string(), align, cnt.max(0).saturating_mul(elem_b)));
                } else {
                    extern_decls.push((name.to_string(), align));
                }
            } else {
                let name = clean_item.trim();
                if name.is_empty()
                    || name.starts_with('.')
                    || name.starts_with('%')
                    || name.contains('(')
                    || !seen_names.insert(name.to_string())
                {
                    continue;
                }
                static_decls.push((name.to_string(), align, elem_b));
            }
        }
    }

    let total_count = static_decls.len() + extern_decls.len();
    if total_count == 0 {
        return SharedArena {
            arena_name: None,
            symbols: BTreeMap::new(),
        };
    }
    if total_count == 1 {
        let single_name = if let Some((n, _, _)) = static_decls.first() {
            n.clone()
        } else {
            extern_decls[0].0.clone()
        };
        let mut symbols = BTreeMap::new();
        symbols.insert(single_name.clone(), (single_name.clone(), 0));
        return SharedArena {
            arena_name: Some(single_name),
            symbols,
        };
    }

    let canonical = "__smem_arena".to_string();
    let mut symbols = BTreeMap::new();
    let mut cursor = 0i64;
    for (name, align, byte_sz) in static_decls {
        cursor = align_up_i64(cursor, align);
        symbols.insert(name, (canonical.clone(), cursor));
        cursor = cursor.saturating_add(byte_sz.max(1));
    }
    for (name, align) in extern_decls {
        let dyn_off = align_up_i64(cursor, align);
        symbols.insert(name, (canonical.clone(), dyn_off));
    }
    SharedArena {
        arena_name: Some(canonical),
        symbols,
    }
}

#[derive(Debug, Clone)]
struct PtxParsedInst {
    mnemonic: String,
    ops: Vec<String>,
    raw_text: String,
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
    if t == "%cluster_ctaid.x" {
        let cctas = contract.cluster_ctas();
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
        return SymExpr::Const(0);
    }
    if t == "%cluster_nctaid.x" {
        return SymExpr::Const(contract.cluster_ctas().max(1));
    }
    if t == "%cluster_nctaid.y" || t == "%cluster_nctaid.z" {
        return SymExpr::Const(1);
    }
    if t == "%clusterid.x" {
        let cctas = contract.cluster_ctas().max(1);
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
        return SymExpr::Const(0);
    }
    if t == "%nclusterid.x" {
        let cctas = contract.cluster_ctas().max(1);
        let gx = kverify_ir::expr::parse_contract_expr(contract.grid_x_expr())
            .map_or(SymExpr::Const(1), |e| e);
        if cctas == 1 {
            return gx;
        }
        return SymExpr::FloorDiv(Box::new(gx), cctas);
    }
    if t == "%nclusterid.y" || t == "%nclusterid.z" {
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
    param_map: &BTreeMap<String, String>,
    contract: &KernelContract,
) -> (Vec<String>, String, SymExpr) {
    let mut cands: Vec<String> = Vec::new();
    if let Some(pk) = canon_pk {
        cands.push(format!("{}+{}", pk, cur_off));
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
            format!("{}+{}", rsym, cur_off)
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
        SymExpr::UnknownVal(format!("Unbound PTX scalar parameter '{}'", primary))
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
        if ceil_m == m_u || floor_p1 == m_u {
            return Some(d_cand as i64);
        }
    }
    None
}

fn parse_param_base_and_offset(inner_p: &str) -> (&str, i64) {
    if let Some(idx) = inner_p.find('+') {
        let b = inner_p[..idx].trim();
        let o = inner_p[idx + 1..].trim().parse::<i64>().map_or(0, |v| v);
        return (b, o);
    }
    if let Some(idx) = inner_p.rfind('-') {
        if idx > 0 {
            if let Ok(neg_o) = inner_p[idx..].trim().parse::<i64>() {
                return (inner_p[..idx].trim(), neg_o);
            }
        }
    }
    (inner_p, 0i64)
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
    let mut reg_param_origin: BTreeMap<String, (String, i64)> = BTreeMap::new();
    let mut param_offset_sym: BTreeMap<(String, i64), (SymExpr, Vec<String>)> = BTreeMap::new();
    let mut mulhi_env: BTreeMap<String, (SymExpr, String, i64, Vec<String>)> = BTreeMap::new();
    let mut mulhi_const_env: BTreeMap<String, (SymExpr, i64, Vec<String>)> = BTreeMap::new();
    let mut fastdiv_shr_env: BTreeMap<String, (SymExpr, Vec<String>)> = BTreeMap::new();
    let mut eq_one_pred: BTreeMap<String, (SymExpr, bool, Vec<String>)> = BTreeMap::new();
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
                    let (b_tok, off_val) = parse_param_base_and_offset(inner_p);
                    let b_ssa = match sst.use_map.get(b_tok) {
                        Some(s) => s.clone(),
                        None => b_tok.to_string(),
                    };
                    let (canon_pk, total_off, raw_sym_opt) =
                        if let Some((pk, poff)) = param_ptr_env.get(&b_ssa) {
                            (Some(pk.clone()), poff + off_val, None)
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
            let mut common_orig: Option<(String, i64)> = None;
            let mut all_same = !phi.incoming.is_empty();
            for (_, inc_r) in &phi.incoming {
                match reg_param_origin.get(inc_r) {
                    Some(orig) => match &common_orig {
                        None => common_orig = Some(orig.clone()),
                        Some(prev) if prev == orig => {}
                        _ => {
                            all_same = false;
                            break;
                        }
                    },
                    None => {
                        all_same = false;
                        break;
                    }
                }
            }
            if all_same {
                if let Some(orig) = common_orig {
                    reg_param_origin.insert(phi.dst.clone(), orig);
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
        let mut scanned_inst_len = 0usize;

        for (stmt_idx, sst) in ssa_blocks[bb].stmts.iter().enumerate() {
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
                let (b_tok, off_val) = parse_param_base_and_offset(inner_p);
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
                    let cur_off = total_base_off + (lane_i as i64) * elem_step;
                    let (cands, primary, ve) = resolve_param_scalar_sym(
                        canon_pk.as_deref(),
                        cur_off,
                        raw_sym_opt.as_deref(),
                        inner_p,
                        &param_map,
                        contract,
                    );
                    if let Some(ref pk) = canon_pk {
                        reg_param_origin.insert(dst.clone(), (pk.clone(), cur_off));
                        let mut p_uses = collect_uses(&pred_regs);
                        if !p_uses.contains(&dst) {
                            p_uses.push(dst.clone());
                        }
                        param_offset_sym.insert((pk.clone(), cur_off), (ve.clone(), p_uses));
                    }
                    if is_fp_param {
                        bb_insts.push(CfgInst::AssignVal {
                            dst,
                            val: ValueExpr::Const(format!("fp_param:{}", primary)),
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
                    if let Some(eq_info) = eq_one_pred.get(&s_ssa).cloned() {
                        eq_one_pred.insert(dst.clone(), eq_info);
                    }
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
                if sst.pred_reg.is_none() {
                    if let Some(orig) = reg_param_origin.get(&src_ssa).cloned() {
                        reg_param_origin.insert(dst.clone(), orig);
                    }
                    if let Some(fd) = fastdiv_shr_env.get(&src_ssa).cloned() {
                        fastdiv_shr_env.insert(dst.clone(), fd);
                    }
                }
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
                        if let Some(orig) = reg_param_origin.get(&src_ssa).cloned() {
                            reg_param_origin.insert(dst.clone(), orig);
                        }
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
                if let Some((_div_e, is_eq_one, _div_u)) = eq_one_pred.get(&p_ssa) {
                    let cond_means_eq1 = if neg { !*is_eq_one } else { *is_eq_one };
                    let shr_side = if cond_means_eq1 {
                        f_ssa.as_ref().and_then(|s| fastdiv_shr_env.get(s))
                    } else {
                        t_ssa.as_ref().and_then(|s| fastdiv_shr_env.get(s))
                    };
                    if let Some((q_expr, q_uses)) = shr_side {
                        let wrapped = wrap_pred_sym(&ops[0], q_expr.clone());
                        let mut u = q_uses.clone();
                        for pr in &pred_regs {
                            if !u.contains(pr) {
                                u.push(pr.clone());
                            }
                        }
                        sym_preview.insert(dst.clone(), wrapped.clone());
                        bb_insts.push(CfgInst::AssignSym {
                            dst,
                            expr: wrapped,
                            uses: u,
                        });
                        continue;
                    }
                }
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
                        let comm = op_tag == "add"
                            || op_tag == "mul"
                            || op_tag == "max"
                            || op_tag == "min";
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
                        if let SymExpr::Const(delta) =
                            parse_atom_sym(&ops[2], &sst.use_map, contract, arch)
                        {
                            param_ptr_env.insert(dst.clone(), (pk, base_off + delta));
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
                        if mnem.contains(".s32") {
                            let site = format!("ptx:{}:{}", mnem, dst);
                            if sst.pred_reg.is_none() {
                                narrow_env
                                    .insert(dst.clone(), (sum_raw.clone(), 32, true, site.clone()));
                            }
                            SymExpr::NarrowCast {
                                expr: Box::new(sum_raw),
                                bits: 32,
                                signed: true,
                                site,
                            }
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
                let expr = wrap_pred_sym(&ops[0], SymExpr::sub(ea, eb));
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
                let a_ssa = sst.use_map.get(ops[1].trim()).cloned();
                let b_ssa = sst.use_map.get(ops[2].trim()).cloned();
                let (mut expr, mut inst_uses) = if mnem.contains(".u16") {
                    (
                        SymExpr::FloorDiv(Box::new(SymExpr::mul(ea, eb)), 65536),
                        collect_uses(&pred_regs),
                    )
                } else {
                    if let Some(ref b_s) = b_ssa {
                        if let Some((pk, m_off)) = reg_param_origin.get(b_s) {
                            if *m_off >= 4 {
                                let mut xu = pred_regs.clone();
                                if let Some(ref a_s) = a_ssa {
                                    if !xu.contains(a_s) {
                                        xu.push(a_s.clone());
                                    }
                                }
                                mulhi_env.insert(dst.clone(), (ea.clone(), pk.clone(), *m_off, xu));
                            }
                        }
                    }
                    if !mulhi_env.contains_key(&dst) {
                        if let Some(ref a_s) = a_ssa {
                            if let Some((pk, m_off)) = reg_param_origin.get(a_s) {
                                if *m_off >= 4 {
                                    let mut xu = pred_regs.clone();
                                    if let Some(ref b_s) = b_ssa {
                                        if !xu.contains(b_s) {
                                            xu.push(b_s.clone());
                                        }
                                    }
                                    mulhi_env
                                        .insert(dst.clone(), (eb.clone(), pk.clone(), *m_off, xu));
                                }
                            }
                        }
                    }
                    let c_pair = match (&ea, &eb) {
                        (_, SymExpr::Const(mc)) => Some((ea.clone(), *mc, a_ssa.clone())),
                        (SymExpr::Const(mc), _) => Some((eb.clone(), *mc, b_ssa.clone())),
                        _ => None,
                    };
                    if let Some((x_e, mc, x_s)) = c_pair {
                        let mut xu = pred_regs.clone();
                        if let Some(xs) = x_s {
                            if !xu.contains(&xs) {
                                xu.push(xs);
                            }
                        }
                        mulhi_const_env.insert(dst.clone(), (x_e.clone(), mc, xu.clone()));
                        if mnem.contains(".u32") {
                            if let Some(d0) = invert_u32_magic_divisor(mc, 0) {
                                (SymExpr::FloorDiv(Box::new(x_e), d0), xu)
                            } else {
                                (
                                    SymExpr::Var(format!("__f2i_mulhi_{}", dst)),
                                    pred_regs.clone(),
                                )
                            }
                        } else {
                            (
                                SymExpr::Var(format!("__f2i_mulhi_{}", dst)),
                                pred_regs.clone(),
                            )
                        }
                    } else {
                        (
                            SymExpr::Var(format!("__f2i_mulhi_{}", dst)),
                            pred_regs.clone(),
                        )
                    }
                };
                expr = wrap_pred_sym(&ops[0], expr);
                for pr in &pred_regs {
                    if !inst_uses.contains(pr) {
                        inst_uses.push(pr.clone());
                    }
                }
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
                let sh_raw = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let sh_e = match &sh_raw {
                    SymExpr::Var(vn) => match sym_preview.get(vn) {
                        Some(prev) => prev.clone(),
                        None => sh_raw.clone(),
                    },
                    _ => sh_raw.clone(),
                };
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                if let SymExpr::Const(sh) = sh_e.strip_narrow() {
                    let sh = *sh;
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
                let sh_ssa_opt = sst.use_map.get(ops[2].trim()).cloned();
                if let (Some(ref hi_s), Some(ref sh_s)) = (&hi_ssa_opt, &sh_ssa_opt) {
                    if let (Some((x_expr, pk, mul_off, x_uses)), Some((pk2, sh_off))) =
                        (mulhi_env.get(hi_s), reg_param_origin.get(sh_s))
                    {
                        if pk == pk2 && *sh_off == *mul_off + 4 {
                            let div_off = *mul_off - 4;
                            let (div_sym, mut q_uses) =
                                match param_offset_sym.get(&(pk.clone(), div_off)) {
                                    Some((ds, du)) => (ds.clone(), du.clone()),
                                    None => {
                                        let (_, _, ve) = resolve_param_scalar_sym(
                                            Some(pk.as_str()),
                                            div_off,
                                            None,
                                            pk,
                                            &param_map,
                                            contract,
                                        );
                                        (ve, Vec::new())
                                    }
                                };
                            for xu in x_uses {
                                if !q_uses.contains(xu) {
                                    q_uses.push(xu.clone());
                                }
                            }
                            for pr in &pred_regs {
                                if !q_uses.contains(pr) {
                                    q_uses.push(pr.clone());
                                }
                            }
                            if div_sym.first_unknown().is_none()
                                && !matches!(div_sym, SymExpr::Const(d) if d > 0)
                            {
                                bb_insts.push(CfgInst::CastCheck {
                                    site: format!("ptx:fastdivmod:{}", dst),
                                    expr: div_sym.clone(),
                                    bits: 0,
                                    signed: true,
                                    inst_guard: inst_guard.clone(),
                                    uses: q_uses.clone(),
                                });
                            }
                            let q_raw = match div_sym {
                                SymExpr::Const(d) if d > 0 => {
                                    SymExpr::FloorDiv(Box::new(x_expr.clone()), d)
                                }
                                SymExpr::Const(0) => SymExpr::Const(0),
                                other => SymExpr::SymDiv(Box::new(x_expr.clone()), Box::new(other)),
                            };
                            if sst.pred_reg.is_none() {
                                fastdiv_shr_env
                                    .insert(dst.clone(), (q_raw.clone(), q_uses.clone()));
                            }
                            let expr = wrap_pred_sym(&ops[0], q_raw);
                            sym_preview.insert(dst.clone(), expr.clone());
                            bb_insts.push(CfgInst::AssignSym {
                                dst,
                                expr,
                                uses: q_uses,
                            });
                            continue;
                        }
                    }
                }
                let sh_e = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                if let SymExpr::Const(sh) = sh_e {
                    if let Some(ref hi_s) = hi_ssa_opt {
                        if mnem.contains(".u32") {
                            if let Some((x_e, mc, x_u)) = mulhi_const_env.get(hi_s) {
                                if let Some(dc) = invert_u32_magic_divisor(*mc, sh) {
                                    let q_raw = SymExpr::FloorDiv(Box::new(x_e.clone()), dc);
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
                        let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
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
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let sh_raw = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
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
                let den_tainted = sst
                    .use_map
                    .get(ops[2].trim())
                    .map_or(false, |ds| val_tainted_regs.contains(ds));
                if !den_tainted && !matches!(den_e, SymExpr::Const(d) if d > 0) {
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
                        signed: true,
                        inst_guard: inst_guard.clone(),
                        uses: den_u,
                    });
                }
                let expr = wrap_pred_sym(
                    &ops[0],
                    match den_e {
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
                let den_tainted = sst
                    .use_map
                    .get(ops[2].trim())
                    .map_or(false, |ds| val_tainted_regs.contains(ds));
                if !den_tainted && !matches!(den_e, SymExpr::Const(d) if d > 0) {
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
                        signed: true,
                        inst_guard: inst_guard.clone(),
                        uses: den_u,
                    });
                }
                let expr = wrap_pred_sym(
                    &ops[0],
                    match den_e {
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
                let b_ssa = match sst.use_map.get(ops[2].trim()) {
                    Some(s) => s.clone(),
                    None => ops[2].trim().to_string(),
                };
                let ea = parse_atom_sym(&ops[1], &sst.use_map, contract, arch);
                let eb = parse_atom_sym(&ops[2], &sst.use_map, contract, arch);
                let eb_prev = match &eb {
                    SymExpr::Var(vn) => sym_preview.get(vn).cloned().or_else(|| Some(eb.clone())),
                    _ => Some(eb.clone()),
                };
                let is_high_align_mask = match eb_prev.as_ref().map(|e| e.strip_narrow()) {
                    Some(SymExpr::Const(m)) => {
                        *m < 0 || (*m >= 0x8000_0000 && (*m & 0xFFFF_0000) != 0)
                    }
                    _ => false,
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
                let _ = b_ssa;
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
                        if mnem.contains(".f32") || mnem.contains(".f16") || mnem.contains(".bf16")
                        {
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
                        if (cmp_op == CmpOp::Eq || cmp_op == CmpOp::Ne) && ops.len() < 4 {
                            let eq_flag = cmp_op == CmpOp::Eq;
                            if rhs_raw == "1" {
                                eq_one_pred.insert(
                                    dst.clone(),
                                    (
                                        parse_atom_sym(lhs_raw, &sst.use_map, contract, arch),
                                        eq_flag,
                                        collect_uses(&pred_regs),
                                    ),
                                );
                            } else if lhs_raw == "1" {
                                eq_one_pred.insert(
                                    dst.clone(),
                                    (
                                        parse_atom_sym(rhs_raw, &sst.use_map, contract, arch),
                                        eq_flag,
                                        collect_uses(&pred_regs),
                                    ),
                                );
                            }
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
                let sync_units = [
                    "WARP_GROUP_0",
                    "WARP_GROUP_1",
                    "TMA_ENGINE",
                    "TCGEN05_ENGINE",
                ];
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
                            inst_guard: BoolExpr::Lit(true),
                            uses: Vec::new(),
                        });
                    }
                }
                continue;
            }

            if mnem.starts_with("bar.sync") || mnem.starts_with("barrier.sync") {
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

            if mnem.starts_with("bar.arrive") || mnem.starts_with("barrier.arrive") {
                op_counter += 1;
                let bar_id = ops
                    .first()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .map_or(0, |v| v);
                bb_insts.push(CfgInst::SyncEvent {
                    op_id: op_counter,
                    kind: SyncKind::Signal,
                    src_unit: unit_hint.clone(),
                    dst_unit: "WARP_GROUP_0".to_string(),
                    channel: format!("bar_{}", bar_id),
                    slot_index: None,
                    sem_class: "named_barrier".to_string(),
                    flag_id: bar_id,
                    mode_id: 0,
                    explicit_lag: 0,
                    inst_guard,
                    uses: collect_uses(&pred_regs),
                });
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
                    kind: LifecycleKind::PoolAsyncWrite,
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
                    kind: LifecycleKind::BarrierInit,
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
                proxy_fenced = false;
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
                || mnem.starts_with("cp.async.commit_group")
                || mnem.starts_with("cp.async.bulk.commit_group")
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

            if mnem.starts_with("cp.async.wait_group")
                || mnem.starts_with("cp.async.wait_all")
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
                if !ops.is_empty() && !ops[0].contains('[') && is_reg_token(&ops[0]) {
                    let state_dst = get_def(&ops[0]);
                    bb_insts.push(CfgInst::AssignSym {
                        dst: state_dst,
                        expr: SymExpr::Const(0),
                        uses: Vec::new(),
                    });
                }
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
                    if let Some(cs) = contract_slice_opt {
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
                let cp_align = if is_bulk || mnem.starts_with("cp.async.cg") {
                    smem_align
                } else {
                    match &nbytes {
                        SymExpr::Const(v) if *v == 4 || *v == 8 || *v == smem_align => *v,
                        _ => 4,
                    }
                };
                let fenced_flag = if is_bulk { proxy_fenced } else { true };
                let is_reduce_bulk = mnem.starts_with("cp.reduce.async.bulk");
                if let Some(sp) = src_ptr {
                    if is_tensor_bulk && sp.space == "gm" {
                        op_counter += 1;
                        bb_insts.push(CfgInst::LifecycleEvent {
                            op_id: op_counter,
                            kind: LifecycleKind::TmaTensorRead,
                            unit: "TMA_ENGINE".to_string(),
                            space: "gm".to_string(),
                            target: sp.buffer,
                            slot_index: None,
                            byte_len: Some(nbytes.clone()),
                            mode_id: 0,
                            inst_guard: inst_guard.clone(),
                            uses: collect_uses(&pred_regs),
                        });
                    } else {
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
                    if is_tensor_bulk && dp.space == "gm" {
                        if is_reduce_bulk {
                            op_counter += 1;
                            bb_insts.push(CfgInst::LifecycleEvent {
                                op_id: op_counter,
                                kind: LifecycleKind::TmaTensorRead,
                                unit: "TMA_ENGINE".to_string(),
                                space: "gm".to_string(),
                                target: dp.buffer.clone(),
                                slot_index: None,
                                byte_len: Some(nbytes.clone()),
                                mode_id: 0,
                                inst_guard: inst_guard.clone(),
                                uses: collect_uses(&pred_regs),
                            });
                        }
                        op_counter += 1;
                        bb_insts.push(CfgInst::LifecycleEvent {
                            op_id: op_counter,
                            kind: LifecycleKind::TmaTensorWrite,
                            unit: "TMA_ENGINE".to_string(),
                            space: "gm".to_string(),
                            target: dp.buffer,
                            slot_index: None,
                            byte_len: Some(nbytes),
                            mode_id: 0,
                            inst_guard: inst_guard.clone(),
                            uses: collect_uses(&pred_regs),
                        });
                    } else {
                        op_counter += 1;
                        bb_insts.push(CfgInst::MemAccess {
                            op_id: op_counter,
                            unit: "TMA_ENGINE".to_string(),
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
                            src_unit: "TMA_ENGINE".to_string(),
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
                if mnem.starts_with("tcgen05.mma") {
                    op_counter += 1;
                    bb_insts.push(CfgInst::LifecycleEvent {
                        op_id: op_counter,
                        kind: LifecycleKind::PoolAsyncWrite,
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
                        if pi.space != "local" {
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
                                value_expr: None,
                                uses: collect_uses(&pred_regs),
                                val_uses: Vec::new(),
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
                let (b_tok, off_val) = parse_param_base_and_offset(inner_p);
                let b_ssa = match sst.use_map.get(b_tok) {
                    Some(s) => s.clone(),
                    None => b_tok.to_string(),
                };
                if !mnem.contains(".global") && !mnem.contains(".shared") {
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
                            let cur_off = poff + off_val + (lane_i as i64) * elem_step;
                            let (cands, primary, ve) = resolve_param_scalar_sym(
                                Some(pk.as_str()),
                                cur_off,
                                None,
                                inner_p,
                                &param_map,
                                contract,
                            );
                            reg_param_origin.insert(d_each.clone(), (pk.clone(), cur_off));
                            let mut p_uses = collect_uses(&pred_regs);
                            if !p_uses.contains(&d_each) {
                                p_uses.push(d_each.clone());
                            }
                            param_offset_sym.insert((pk.clone(), cur_off), (ve.clone(), p_uses));
                            if is_fp {
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: d_each,
                                    val: ValueExpr::Const(format!("fp_param:{}", primary)),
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
                            inst_guard,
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
