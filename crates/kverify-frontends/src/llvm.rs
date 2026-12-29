use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, MemKind, PhiNode, PtrInfo, SyncKind, Terminator,
};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};

fn addrspace_name(id: i64) -> &'static str {
    match id {
        0 => "stack",
        1 => "gm",
        2 => "ub",
        3 => "l1",
        4 => "l0a",
        5 => "l0b",
        6 => "l0c",
        _ => "gm",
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

fn extract_addrspace(ty_str: &str, default_id: i64) -> i64 {
    if let Some(pos) = ty_str.find("addrspace(") {
        let rest = &ty_str[pos + 10..];
        if let Some(end) = rest.find(')') {
            if let Ok(v) = rest[..end].trim().parse::<i64>() {
                return v;
            }
        }
    }
    default_id
}

fn llvm_elem_bytes(ty_tok: &str) -> i64 {
    let mut t = ty_tok.trim().trim_end_matches('*').trim().to_string();
    while let Some(pos) = t.find("addrspace(") {
        if let Some(end) = t[pos..].find(')') {
            t = format!("{}{}", &t[..pos], &t[pos + end + 1..]);
        } else {
            break;
        }
    }
    let clean = t.trim();
    if clean == "i8" {
        1
    } else if clean == "half" || clean == "bfloat" || clean == "i16" {
        2
    } else if clean == "float" || clean == "i32" {
        4
    } else if clean == "double" || clean == "i64" {
        8
    } else {
        2
    }
}

fn strip_llvm_lines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let trimmed = raw.trim();
        if let Some(after_lbl) = trimmed.strip_prefix("; <label>:") {
            if let Some(colon) = after_lbl.find(':') {
                let lbl = after_lbl[..colon].trim();
                if !lbl.is_empty() {
                    out.push(format!("{}:", lbl));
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
            out.push(line);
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
) -> Option<PtrInfo> {
    let v = val_s.trim();
    if let Some(existing) = ptr_env.get(v) {
        if v.starts_with('%') && !uses.contains(&v.to_string()) {
            uses.push(v.to_string());
        }
        return Some(existing.clone());
    }
    if v == "null" || v == "zeroinitializer" {
        let as_id = extract_addrspace(ty_s, 1);
        let space = addrspace_name(as_id).to_string();
        return Some(PtrInfo {
            space: space.clone(),
            buffer: format!("{}_raw", space),
            byte_offset: SymExpr::Const(0),
            byte_len: None,
            elem_bytes: llvm_elem_bytes(ty_s),
        });
    }
    if v.starts_with("inttoptr") {
        let open_p = v.find('(')?;
        let close_p = v.rfind(')')?;
        if close_p > open_p {
            let inner = v[open_p + 1..close_p].trim();
            let to_pos = inner.find(" to ")?;
            let left_part = inner[..to_pos].trim();
            let dst_ty = inner[to_pos + 4..].trim();
            let src_tok = left_part.split_whitespace().last()?;
            let off_e = parse_llvm_sym_tok(src_tok, contract, uses);
            let as_id = extract_addrspace(dst_ty, extract_addrspace(ty_s, 2));
            let space = addrspace_name(as_id).to_string();
            return Some(PtrInfo {
                space: space.clone(),
                buffer: format!("{}_raw", space),
                byte_offset: off_e,
                byte_len: None,
                elem_bytes: llvm_elem_bytes(dst_ty),
            });
        }
    }
    None
}

pub fn parse_llvm_to_cfg(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    let lines = strip_llvm_lines(text);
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
                            .any(|(ty_s, _)| extract_addrspace(ty_s, -1) == 1);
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
                            .filter(|t| !used_tensors.contains(*t))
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

                        for (ty_s, val_s) in &sig_args {
                            let clean = val_s.trim_start_matches('%');
                            let is_ptr = ty_s.contains("ptr") || ty_s.contains('*');
                            let explicit_as = extract_addrspace(ty_s, -1);
                            let is_unqualified_extra_ptr = is_ptr
                                && explicit_as == -1
                                && !contract.tensors.contains_key(clean)
                                && (has_explicit_gm_as || t_idx >= rem_tensors.len());
                            let is_struct_ptr = is_ptr
                                && (ty_s.contains("%struct.")
                                    || (clean.contains("tiling")
                                        && !contract.tensors.contains_key(clean))
                                    || is_unqualified_extra_ptr);
                            if is_struct_ptr {
                                struct_ptr_bases.insert(val_s.clone(), clean.to_string());
                                continue;
                            }
                            if is_ptr {
                                let as_id = extract_addrspace(ty_s, 1);
                                let space = addrspace_name(as_id).to_string();
                                if space == "gm" {
                                    let t_name = if contract.tensors.contains_key(clean) {
                                        clean.to_string()
                                    } else if t_idx < rem_tensors.len() {
                                        let chosen = rem_tensors[t_idx].clone();
                                        t_idx += 1;
                                        chosen
                                    } else {
                                        clean.to_string()
                                    };
                                    let eb = match contract.tensors.get(&t_name) {
                                        Some(tb) => tb.elem_bytes,
                                        None => llvm_elem_bytes(ty_s),
                                    };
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
                                    let eb = llvm_elem_bytes(ty_s);
                                    let pi = PtrInfo {
                                        space: space.clone(),
                                        buffer: format!("{}_arg_{}", space, clean),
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
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: SymExpr::Var(d_name),
                                    uses: Vec::new(),
                                });
                            } else if let Some(sb) = contract.scalar_bindings.get(clean) {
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
                                entry_inits.push(CfgInst::AssignSym {
                                    dst: val_s.clone(),
                                    expr: SymExpr::Var(chosen),
                                    uses: Vec::new(),
                                });
                            } else if s_idx < rem_scalars.len() {
                                let sc = rem_scalars[s_idx].clone();
                                s_idx += 1;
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

    let mut raw_blocks: Vec<(String, Vec<String>)> = Vec::new();
    let mut cur_lbl = "entry".to_string();
    let mut cur_stmts: Vec<String> = Vec::new();
    let mut in_body = false;

    for ln in &lines {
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
            cur_stmts.push(ln.clone());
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
        if let Some(last) = stmts.last() {
            if last.starts_with("br label ") {
                let tgt_str = last["br label ".len()..].trim().trim_start_matches('%');
                if let Some(&tid) = label_to_id.get(tgt_str) {
                    blocks[idx].term = Terminator::Jump(tid);
                }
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
                    let tid = match label_to_id.get(t_str) {
                        Some(&id) => id,
                        None => idx,
                    };
                    let fid = match label_to_id.get(f_str) {
                        Some(&id) => id,
                        None => idx,
                    };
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
        for ln in stmts {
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
                            let pred_id = match label_to_id.get(lbl_tok) {
                                Some(&pid) => pid,
                                None => 0,
                            };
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

        for ln in &raw_blocks[bb].1 {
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
                {
                    let mut uses = Vec::new();
                    for tk in rhs.split(|c: char| c.is_ascii_whitespace() || c == ',') {
                        if tk.starts_with('%') {
                            uses.push(tk.to_string());
                        }
                    }
                    let mnem_l = rhs.split_whitespace().next().map_or("fp", |v| v);
                    if matches!(mnem_l, "fadd" | "fsub" | "fmul" | "fdiv") {
                        let c_parts = split_top_commas(rhs);
                        if c_parts.len() >= 2 {
                            let a_tok = c_parts[0].split_whitespace().last().map_or("0.0", |v| v);
                            let b_tok = c_parts[1].trim();
                            let av = if a_tok.starts_with('%') {
                                ValueExpr::Var(a_tok.to_string())
                            } else {
                                ValueExpr::Const(a_tok.to_string())
                            };
                            let bv = if b_tok.starts_with('%') {
                                ValueExpr::Var(b_tok.to_string())
                            } else {
                                ValueExpr::Const(b_tok.to_string())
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
                        }
                    } else if mnem_l == "fneg" {
                        let a_tok = rhs.split_whitespace().last().map_or("0.0", |v| v);
                        let av = if a_tok.starts_with('%') {
                            ValueExpr::Var(a_tok.to_string())
                        } else {
                            ValueExpr::Const(a_tok.to_string())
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
                            let src_tok =
                                rhs[..to_pos].split_whitespace().last().map_or("0", |v| v);
                            let se = if let Ok(iv) = src_tok.parse::<i64>() {
                                SymExpr::Const(iv)
                            } else {
                                SymExpr::Var(src_tok.to_string())
                            };
                            bb_insts.push(CfgInst::AssignVal {
                                dst: lhs,
                                val: ValueExpr::FromInt(se),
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
                            let as_id = extract_addrspace(dst_ty, 2);
                            let space = addrspace_name(as_id).to_string();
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
                                    elem_bytes: llvm_elem_bytes(dst_ty),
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
                            let last_idx_tok = g_parts[g_parts.len() - 1]
                                .split_whitespace()
                                .last()
                                .map_or("0", |v| v);
                            let raw_idx = last_idx_tok.parse::<usize>().map_or(0, |v| v);
                            let (field_idx, byte_off) = if first_seg == "i8" {
                                (raw_idx / 8, Some(raw_idx))
                            } else {
                                (raw_idx, None)
                            };
                            struct_field_geps.insert(lhs, (base_name, field_idx, byte_off));
                            continue;
                        }
                        let eb = llvm_elem_bytes(first_seg);
                        let idx_tok = g_parts[2].split_whitespace().last().map_or("0", |v| v);
                        let mut uses = Vec::new();
                        if base_tok.starts_with('%') {
                            uses.push(base_tok.to_string());
                        }
                        let idx_e = parse_llvm_sym_tok(idx_tok, contract, &mut uses);
                        let base_p = match ptr_env.get(base_tok) {
                            Some(bp) => bp.clone(),
                            None => PtrInfo {
                                space: "gm".to_string(),
                                buffer: base_tok.trim_start_matches('%').to_string(),
                                byte_offset: SymExpr::Const(0),
                                byte_len: None,
                                elem_bytes: eb,
                            },
                        };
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
                            bb_insts.push(CfgInst::AssignSym {
                                dst: lhs,
                                expr: se,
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
                            let expr = match op_k {
                                "add" | "or" => SymExpr::add(ea, eb),
                                "sub" => SymExpr::sub(ea, eb),
                                "mul" => SymExpr::mul(ea, eb),
                                "and" => SymExpr::BitAnd(Box::new(ea), Box::new(eb)),
                                "xor" => SymExpr::BitXor(Box::new(ea), Box::new(eb)),
                                "shl" => match eb {
                                    SymExpr::Const(sh) if sh >= 0 && sh < 63 => {
                                        SymExpr::mul(ea, SymExpr::Const(1i64 << sh))
                                    }
                                    _ => SymExpr::UnknownVal(ln.clone()),
                                },
                                "lshr" | "ashr" => match eb {
                                    SymExpr::Const(sh) if sh >= 0 && sh < 63 => {
                                        SymExpr::FloorDiv(Box::new(ea), 1i64 << sh)
                                    }
                                    _ => SymExpr::UnknownVal(ln.clone()),
                                },
                                "sdiv" | "udiv" => match eb {
                                    SymExpr::Const(d) if d > 0 => {
                                        SymExpr::FloorDiv(Box::new(ea), d)
                                    }
                                    _ => SymExpr::UnknownVal(ln.clone()),
                                },
                                "srem" | "urem" => match eb {
                                    SymExpr::Const(d) if d > 0 => SymExpr::Mod(Box::new(ea), d),
                                    _ => SymExpr::UnknownVal(ln.clone()),
                                },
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
                            let bexpr = match CmpOp::from_token(pred_k) {
                                Ok(op) => BoolExpr::Cmp {
                                    op,
                                    lhs: Box::new(ea),
                                    rhs: Box::new(eb),
                                },
                                Err(_) => BoolExpr::UnknownPred(ln.clone()),
                            };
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
                                cands.push(format!("{}+{}", base_name, boff));
                                let generic_off = format!("tiling+{}", boff);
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
                                format!("{}+0", base_name),
                                "tiling+0".to_string(),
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
                                let eb = llvm_elem_bytes(el_ty);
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
                                let has_idx_dom = contract
                                    .tensors
                                    .get(&pi.buffer)
                                    .and_then(|t| t.index_domain.as_ref())
                                    .is_some();
                                if has_idx_dom {
                                    bb_insts.push(CfgInst::AssignSym {
                                        dst: lhs,
                                        expr: SymExpr::UninterpretedLoad {
                                            tensor: pi.buffer,
                                            index: Box::new(pi.byte_offset),
                                        },
                                        uses: vec![p_reg.to_string()],
                                    });
                                } else {
                                    bb_insts.push(CfgInst::AssignVal {
                                        dst: lhs,
                                        val: ValueExpr::Input {
                                            tensor: pi.buffer,
                                            byte_offset: pi.byte_offset,
                                        },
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
                            || fn_name.starts_with("llvm.exp2.")
                            || fn_name.starts_with("llvm.exp.")
                            || fn_name.starts_with("llvm.log.")
                            || fn_name.starts_with("llvm.log2.")
                            || fn_name.starts_with("llvm.sqrt.")
                            || fn_name.starts_with("llvm.maxnum.")
                            || fn_name.starts_with("llvm.minnum.")
                        {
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
                                    ValueExpr::Const(s.to_string())
                                }
                            };
                            if (fn_name.starts_with("llvm.fmuladd.")
                                || fn_name.starts_with("llvm.fma."))
                                && vals.len() >= 3
                            {
                                bb_insts.push(CfgInst::AssignVal {
                                    dst: lhs,
                                    val: ValueExpr::Binary {
                                        op: "add".to_string(),
                                        lhs: Box::new(ValueExpr::Binary {
                                            op: "mul".to_string(),
                                            lhs: Box::new(mk_v(&vals[0])),
                                            rhs: Box::new(mk_v(&vals[1])),
                                            commutative: true,
                                        }),
                                        rhs: Box::new(mk_v(&vals[2])),
                                        commutative: true,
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
                                } else if fn_name.starts_with("llvm.exp") {
                                    "exp"
                                } else if fn_name.starts_with("llvm.log") {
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
                                let eb = llvm_elem_bytes(el_ty);
                                op_counter += 1;
                                units_used.insert("PIPE_S".to_string());
                                let mut uses = vec![p_reg.to_string()];
                                let v_e = if v_reg.starts_with('%') {
                                    uses.push(v_reg.to_string());
                                    Some(ValueExpr::Var(v_reg.to_string()))
                                } else {
                                    Some(ValueExpr::Const(v_reg.to_string()))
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
                    let dst_opt =
                        resolve_llvm_ptr_arg(&args[0].0, &args[0].1, &ptr_env, contract, &mut uses);
                    let src_opt =
                        resolve_llvm_ptr_arg(&args[1].0, &args[1].1, &ptr_env, contract, &mut uses);
                    let (dst_p, src_p) = match (dst_opt, src_opt) {
                        (Some(d), Some(s)) => (d, s),
                        _ => {
                            bb_insts.push(CfgInst::UnsupportedEffect {
                                reason: format!("Unresolved DMA pointer in {}", ln),
                            });
                            continue;
                        }
                    };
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
                    let dst_p = match resolve_llvm_ptr_arg(
                        &args[0].0, &args[0].1, &ptr_env, contract, &mut uses,
                    ) {
                        Some(p) => p,
                        None => continue,
                    };
                    let src0_p = match resolve_llvm_ptr_arg(
                        &args[1].0, &args[1].1, &ptr_env, contract, &mut uses,
                    ) {
                        Some(p) => p,
                        None => continue,
                    };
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
                        if let Some(src1_p) = resolve_llvm_ptr_arg(
                            &args[2].0, &args[2].1, &ptr_env, contract, &mut uses,
                        ) {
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
                                logical_hi: SymExpr::add(
                                    src1_p.byte_offset.clone(),
                                    byte_len.clone(),
                                ),
                                physical_lo: src1_p.byte_offset.clone(),
                                physical_hi: SymExpr::add(
                                    src1_p.byte_offset.clone(),
                                    byte_len.clone(),
                                ),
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
                    let dst_p = match resolve_llvm_ptr_arg(
                        &args[0].0, &args[0].1, &ptr_env, contract, &mut uses,
                    ) {
                        Some(p) => p,
                        None => continue,
                    };
                    let src_p = match resolve_llvm_ptr_arg(
                        &args[1].0, &args[1].1, &ptr_env, contract, &mut uses,
                    ) {
                        Some(p) => p,
                        None => continue,
                    };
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

        dcci_out[bb] = dcci_active;
        blocks[bb].insts = bb_insts;
    }

    let mut prog = CfgProgram {
        name: kernel_name,
        frontend: "ascend_llvm".to_string(),
        entry: 0,
        blocks,
        units_used,
        structured_loops: Vec::new(),
    };
    prog.recompute_cfg_edges();
    Ok(prog)
}
