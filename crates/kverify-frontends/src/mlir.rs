use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{AbiBindingMode, AbiIntType, KernelContract};
use kverify_core::report::{AbiParamBinding, IrSiteRecord, SourceLocation};
use kverify_ir::cfg::{
    BasicBlock, BlockId, CfgInst, CfgProgram, CoreRole, IrLocationTable, LaunchRequirements,
    MemKind, PhiNode, PtrInfo, StructuredLoopHint, SyncKind, Terminator,
};
use kverify_ir::expr::{parse_contract_expr, BoolExpr, CmpOp, ReduceTopology, SymExpr, ValueExpr};

#[derive(Debug, Clone)]
struct MemRefDesc {
    space: String,
    buffer: String,
    base_byte_offset: SymExpr,
    byte_offset: SymExpr,
    byte_len: SymExpr,
    elem_bytes: i64,
    elem_dtype: String,
    row_count: Option<SymExpr>,
    row_stride_elems: Option<SymExpr>,
}

fn normalize_hivm_space(raw: &str) -> String {
    match raw.trim() {
        "cbuf" => "l1".to_string(),
        "cc" => "l0c".to_string(),
        "ca" => "l0a".to_string(),
        "cb" => "l0b".to_string(),
        other => other.to_string(),
    }
}

fn elem_bytes_of_dtype(dt: &str) -> Result<i64, String> {
    match dt {
        "i1" | "i8" | "ui8" | "si8" | "f8E4M3FN" | "f8E5M2" | "f8E4M3FNUZ" | "f8E5M2FNUZ" => Ok(1),
        "f16" | "bf16" | "i16" | "ui16" | "si16" => Ok(2),
        "f32" | "i32" | "ui32" | "si32" => Ok(4),
        "f64" | "i64" | "ui64" | "si64" | "index" => Ok(8),
        other => Err(format!("Unsupported MLIR element dtype '{}'", other)),
    }
}

fn is_mlir_int_dtype(dt: &str) -> bool {
    matches!(
        dt,
        "i1" | "i8"
            | "ui8"
            | "si8"
            | "i16"
            | "ui16"
            | "si16"
            | "i32"
            | "ui32"
            | "si32"
            | "i64"
            | "ui64"
            | "si64"
            | "index"
    )
}

fn parse_memref_type_info(ty_str: &str) -> Option<(Option<i64>, i64, String, String)> {
    let pos = ty_str.find("memref<")?;
    let after = &ty_str[pos + 7..];
    let mut depth = 1i32;
    let mut end_idx = after.len();
    for (i, ch) in after.char_indices() {
        if ch == '<' {
            depth += 1;
        } else if ch == '>' {
            depth -= 1;
            if depth == 0 {
                end_idx = i;
                break;
            }
        }
    }
    let body = &after[..end_idx];
    let shape_dtype = match body.find(',') {
        Some(c) => body[..c].trim(),
        None => body.trim(),
    };
    let (dim_tokens, dtype): (Vec<&str>, &str) =
        if let Some(prefix) = shape_dtype.strip_suffix("index") {
            let trimmed = prefix.strip_suffix('x').map_or(prefix, |p| p);
            let dims: Vec<&str> = if trimmed.is_empty() {
                Vec::new()
            } else {
                trimmed.split('x').filter(|s| !s.is_empty()).collect()
            };
            (dims, "index")
        } else {
            let parts: Vec<&str> = shape_dtype.split('x').filter(|s| !s.is_empty()).collect();
            if parts.is_empty() {
                return None;
            }
            (parts[..parts.len() - 1].to_vec(), parts[parts.len() - 1])
        };
    let eb = match elem_bytes_of_dtype(dtype) {
        Ok(v) => v,
        Err(_) => return None,
    };
    let mut static_prod: Option<i64> = Some(1);
    for &dim_s in &dim_tokens {
        if dim_s == "?" {
            static_prod = None;
            break;
        }
        match dim_s.parse::<i64>() {
            Ok(v) if v >= 0 => {
                if let Some(p) = static_prod {
                    let prod = p.checked_mul(v)?;
                    let _ = prod.checked_mul(eb)?;
                    static_prod = Some(prod);
                }
            }
            _ => {
                return None;
            }
        }
    }
    let space = if let Some(as_pos) = body.find("#hivm.address_space<") {
        let rest = &body[as_pos + 20..];
        match rest.find('>') {
            Some(ge) => normalize_hivm_space(&rest[..ge]),
            None => "gm".to_string(),
        }
    } else {
        "gm".to_string()
    };
    Some((static_prod, eb, space, dtype.to_string()))
}

fn find_last_memref_type_info(s: &str) -> Option<(Option<i64>, i64, String, String)> {
    let mut last = None;
    let mut search = s;
    while let Some(pos) = search.find("memref<") {
        if let Some(info) = parse_memref_type_info(&search[pos..]) {
            last = Some(info);
        }
        search = &search[pos + 7..];
    }
    last
}

fn extract_atomic_op_tag(s: &str) -> Option<String> {
    let pos = s.find("atomic")?;
    let after = &s[pos + 6..];
    if let (Some(lt), Some(gt)) = (after.find('<'), after.find('>')) {
        if lt < gt {
            let tag = after[lt + 1..gt].trim().to_ascii_lowercase();
            if !tag.is_empty() && tag != "none" {
                return Some(tag);
            }
        }
    }
    Some("unsupported".into())
}

fn strip_mlir_comments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut in_line_comment = false;

    while i < bytes.len() {
        if in_line_comment {
            if bytes[i] == b'\n' {
                in_line_comment = false;
                out.push('\n');
            }
            i += 1;
        } else if in_str {
            if bytes[i] == b'\\' && i + 1 < self_safe_next(i, bytes.len()) {
                out.push(bytes[i] as char);
                out.push(bytes[i + 1] as char);
                i += 2;
            } else {
                if bytes[i] == b'"' {
                    in_str = false;
                }
                out.push(bytes[i] as char);
                i += 1;
            }
        } else if bytes[i] == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            in_line_comment = true;
            i += 2;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn self_safe_next(_i: usize, len: usize) -> usize {
    len
}

fn split_top_level_commas(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in text.chars() {
        if ch == '<' || ch == '{' || ch == '(' || ch == '[' {
            depth += 1;
            cur.push(ch);
        } else if ch == '>' || ch == '}' || ch == ')' || ch == ']' {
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

fn parse_narrow_mlir_int_bits(ty: &str) -> Option<u32> {
    let base = ty.split('{').next().map_or("", |v| v.trim());
    match base {
        "i8" => Some(8),
        "i16" => Some(16),
        "i32" => Some(32),
        _ => None,
    }
}

fn clean_mlir_ty_token(s: &str) -> &str {
    s.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(|c: char| c.is_ascii_whitespace() || c == '{')
        .next()
        .map_or("", |v| v)
}

fn parse_mlir_f2i_tag(mnem: &str, sig: &str) -> Option<&'static str> {
    let (raw_from, raw_to) = sig.split_once(" to ").or_else(|| sig.split_once("->"))?;
    let from_ty = clean_mlir_ty_token(raw_from);
    let to_ty = clean_mlir_ty_token(raw_to);
    if !matches!(from_ty, "f32" | "f16" | "bf16") {
        return None;
    }
    match (mnem, to_ty) {
        ("arith.fptosi", "i32") => Some("__f2i_s32_rzi_false"),
        ("arith.fptoui", "i32") => Some("__f2i_u32_rzi_false"),
        ("arith.fptosi", "i64" | "index") => Some("__f2i_s64_rzi_false"),
        ("arith.fptoui", "i64" | "index") => Some("__f2i_u64_rzi_false"),
        _ => None,
    }
}

fn sram_opaque_int_tag(elem_bytes: i64, dtype: &str) -> &'static str {
    if dtype == "i1" {
        return "u1";
    }
    let unsigned = dtype.starts_with('u');
    match (elem_bytes, unsigned) {
        (1, true) => "u8",
        (1, false) => "s8",
        (2, true) => "u16",
        (2, false) => "s16",
        (4, true) => "u32",
        (4, false) => "s32",
        (_, true) => "u64",
        (_, false) => "s64",
    }
}

struct MlirCfgBuilder<'a> {
    contract: &'a KernelContract,
    arch: &'a HardwareSpec,
    kernel_name: String,
    blocks: Vec<BasicBlock>,
    cur_bb: BlockId,
    units_used: BTreeSet<String>,
    structured_loops: Vec<StructuredLoopHint>,
    active_loop_stack: Vec<(BlockId, String)>,
    const_env: BTreeMap<String, i64>,
    fp_const_env: BTreeMap<String, String>,
    fp_pred_guards: BTreeMap<String, String>,
    bool_ssa_set: BTreeSet<String>,
    exp_shift23_set: BTreeSet<String>,
    narrow_int_env: BTreeMap<String, (SymExpr, u32, String)>,
    ub_origin: BTreeMap<(String, SymExpr), (String, SymExpr)>,
    sram_scalar_env:
        BTreeMap<(BlockId, String, i64, i64), (SymExpr, Option<BoolExpr>, Vec<String>)>,
    mem_env: BTreeMap<String, MemRefDesc>,
    abi_bindings: Vec<AbiParamBinding>,
    dcci_active: bool,
    is_part_of_mix: bool,
    core_role: CoreRole,
    op_counter: usize,
    loc_table: IrLocationTable,
    stamped_counts: Vec<usize>,
    active_site: Option<IrSiteRecord>,
}

fn detect_mlir_core_role(attr_text: &str, kernel_name: &str, is_part_of_mix: bool) -> CoreRole {
    if !is_part_of_mix {
        return CoreRole::Single;
    }
    if attr_text.contains("func_core_type<AIC>")
        || attr_text.contains("\"AIC\"")
        || kernel_name.ends_with("_mix_aic")
    {
        CoreRole::MixAic
    } else if attr_text.contains("func_core_type<AIV>")
        || attr_text.contains("\"AIV\"")
        || kernel_name.ends_with("_mix_aiv")
    {
        CoreRole::MixAiv
    } else {
        CoreRole::Single
    }
}

impl<'a> MlirCfgBuilder<'a> {
    fn new(contract: &'a KernelContract, arch: &'a HardwareSpec) -> Self {
        let entry_bb = BasicBlock {
            id: 0,
            label: "entry".to_string(),
            phis: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return,
            preds: Vec::new(),
            succs: Vec::new(),
        };
        Self {
            contract,
            arch,
            kernel_name: contract.kernel_name.clone(),
            blocks: vec![entry_bb],
            cur_bb: 0,
            units_used: BTreeSet::new(),
            structured_loops: Vec::new(),
            active_loop_stack: Vec::new(),
            const_env: BTreeMap::new(),
            fp_const_env: BTreeMap::new(),
            fp_pred_guards: BTreeMap::new(),
            bool_ssa_set: BTreeSet::new(),
            exp_shift23_set: BTreeSet::new(),
            narrow_int_env: BTreeMap::new(),
            ub_origin: BTreeMap::new(),
            sram_scalar_env: BTreeMap::new(),
            mem_env: BTreeMap::new(),
            abi_bindings: Vec::new(),
            dcci_active: false,
            is_part_of_mix: false,
            core_role: CoreRole::Single,
            op_counter: 0,
            loc_table: IrLocationTable::empty(),
            stamped_counts: vec![0],
            active_site: None,
        }
    }

    fn invalidate_sram_write(
        &mut self,
        space: &str,
        buffer: &str,
        byte_offset: &SymExpr,
        byte_len: &SymExpr,
    ) {
        if space == "gm" {
            return;
        }
        let cur_bb = self.cur_bb;
        if let (Some(w_lo), Some(w_len)) = (byte_offset.eval_const_i64(), byte_len.eval_const_i64())
        {
            let w_hi = w_lo.saturating_add(w_len.max(0));
            self.sram_scalar_env.retain(|(bb, buf, s_lo, s_len), _| {
                if *bb != cur_bb || buf != buffer {
                    return true;
                }
                let s_hi = s_lo.saturating_add(*s_len);
                w_hi <= *s_lo || s_hi <= w_lo
            });
        } else {
            self.sram_scalar_env
                .retain(|(bb, buf, _, _), _| *bb != cur_bb || buf != buffer);
        }
    }

    fn resolve_sram_or_scalar_int(
        &self,
        tok: &str,
        expected_elem_bytes: Option<i64>,
    ) -> Option<(SymExpr, Option<BoolExpr>, Vec<String>)> {
        let clean = tok.trim();
        if let Some(imv) = self.mem_env.get(clean) {
            if imv.space == "gm" {
                return None;
            }
            if let Some(exp_eb) = expected_elem_bytes {
                if imv.elem_bytes != exp_eb {
                    return None;
                }
            }
            let c_off = imv.byte_offset.eval_const_i64()?;
            return self
                .sram_scalar_env
                .get(&(self.cur_bb, imv.buffer.clone(), c_off, imv.elem_bytes))
                .cloned();
        }
        if let Some(&cv) = self.const_env.get(clean) {
            return Some((SymExpr::Const(cv), Some(BoolExpr::Lit(cv != 0)), Vec::new()));
        }
        if clean == "true" {
            return Some((SymExpr::Const(1), Some(BoolExpr::Lit(true)), Vec::new()));
        }
        if clean == "false" {
            return Some((SymExpr::Const(0), Some(BoolExpr::Lit(false)), Vec::new()));
        }
        if clean.starts_with('%') && !self.fp_const_env.contains_key(clean) {
            if self.bool_ssa_set.contains(clean) {
                let bv = BoolExpr::Var(clean.to_string());
                return Some((
                    SymExpr::Ite {
                        cond: Box::new(bv.clone()),
                        then_val: Box::new(SymExpr::Const(1)),
                        else_val: Box::new(SymExpr::Const(0)),
                    },
                    Some(bv),
                    vec![clean.to_string()],
                ));
            }
            let mut u = Vec::new();
            let se = self.sym_tok(clean, &mut u);
            return Some((se, None, u));
        }
        None
    }

    fn flush_active_site(&mut self) {
        while self.stamped_counts.len() < self.blocks.len() {
            self.stamped_counts.push(0);
        }
        if let Some(ref site) = self.active_site {
            for (bb_idx, blk) in self.blocks.iter().enumerate() {
                let start = self.stamped_counts[bb_idx];
                if start < blk.insts.len() {
                    self.loc_table.register_insts(&blk.insts[start..], site);
                }
                self.stamped_counts[bb_idx] = blk.insts.len();
            }
        } else {
            for (bb_idx, blk) in self.blocks.iter().enumerate() {
                self.stamped_counts[bb_idx] = blk.insts.len();
            }
        }
    }

    fn set_active_site(&mut self, site: Option<IrSiteRecord>) {
        self.flush_active_site();
        self.active_site = site;
    }

    fn new_block(&mut self, label_prefix: &str) -> BlockId {
        let id = self.blocks.len();
        self.blocks.push(BasicBlock {
            id,
            label: format!("{}_{}", label_prefix, id),
            phis: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return,
            preds: Vec::new(),
            succs: Vec::new(),
        });
        self.stamped_counts.push(0);
        id
    }

    fn emit(&mut self, inst: CfgInst) {
        self.blocks[self.cur_bb].insts.push(inst);
    }

    fn sym_tok(&self, tok: &str, uses: &mut Vec<String>) -> SymExpr {
        let t = tok.trim();
        if let Ok(v) = t.parse::<i64>() {
            return SymExpr::Const(v);
        }
        if let Some(&cv) = self.const_env.get(t) {
            return SymExpr::Const(cv);
        }
        if t == "%step" {
            let iv = match self.active_loop_stack.last() {
                Some((_, name)) => name.clone(),
                None => "step".to_string(),
            };
            return SymExpr::Var(iv);
        }
        if t.starts_with('%') {
            if !uses.contains(&t.to_string()) {
                uses.push(t.to_string());
            }
            return SymExpr::Var(t.to_string());
        }
        let clean = t.trim_start_matches('%');
        if self.contract.dims.contains_key(clean) {
            return SymExpr::Var(clean.to_string());
        }
        SymExpr::Var(t.to_string())
    }

    fn integer_binary(
        &mut self,
        op: &str,
        ty: &str,
        dst: &str,
        ea: SymExpr,
        eb: SymExpr,
        uses: &[String],
    ) -> Result<SymExpr, String> {
        let bits = || -> Result<u32, String> {
            match ty {
                "index" => Ok(64),
                _ => Ok(AbiIntType::parse(ty, op)?.bits),
            }
        };
        Ok(match op {
            "arith.addi" => SymExpr::add(ea, eb),
            "arith.subi" => SymExpr::sub(ea, eb),
            "arith.muli" => SymExpr::mul(ea, eb),
            "arith.andi" => SymExpr::BitAnd(Box::new(ea), Box::new(eb)),
            "arith.ori" => SymExpr::sign_ext(SymExpr::BitOr(Box::new(ea), Box::new(eb)), bits()?),
            "arith.xori" => SymExpr::BitXor(Box::new(ea), Box::new(eb)),
            "arith.maxsi" | "arith.maxui" | "arith.minsi" | "arith.minui" => {
                let interpret = if op.ends_with("ui") {
                    SymExpr::zero_ext
                } else {
                    SymExpr::sign_ext
                };
                let (ea, eb) = (interpret(ea, bits()?), interpret(eb, bits()?));
                SymExpr::Ite {
                    cond: Box::new(BoolExpr::cmp(
                        if op.starts_with("arith.max") {
                            CmpOp::Ge
                        } else {
                            CmpOp::Le
                        },
                        ea.clone(),
                        eb.clone(),
                    )),
                    then_val: Box::new(ea),
                    else_val: Box::new(eb),
                }
            }
            "arith.shli" => match eb {
                SymExpr::Const(sh) if (0..i64::from(bits()?)).contains(&sh) => {
                    SymExpr::mul(ea, SymExpr::Const(1i64 << sh))
                }
                _ => SymExpr::UnknownVal(format!("Invalid shift at {dst}")),
            },
            "arith.shrsi" | "arith.shrui" => {
                SymExpr::shift_right(ea, eb, bits()?, op == "arith.shrsi")
            }
            "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui" => {
                crate::llvm::lower_divmod(
                    &mut self.blocks[self.cur_bb].insts,
                    format!("mlir:{op}:{dst}"),
                    uses,
                    AbiIntType {
                        bits: bits()?,
                        signed: op.ends_with("si"),
                    },
                    ea,
                    eb,
                    op.starts_with("arith.rem"),
                )
            }
            "arith.ceildivsi" => {
                let bits = bits()?;
                let ea = SymExpr::sign_ext(ea, bits);
                let eb = SymExpr::sign_ext(eb, bits);
                match eb {
                    SymExpr::Const(1) => ea,
                    SymExpr::Const(d) if d > 0 => SymExpr::CeilDiv(Box::new(ea), d),
                    _ => {
                        let quotient = crate::llvm::lower_divmod(
                            &mut self.blocks[self.cur_bb].insts,
                            format!("mlir:{op}:{dst}"),
                            uses,
                            AbiIntType { bits, signed: true },
                            ea.clone(),
                            eb.clone(),
                            false,
                        );
                        let positive = BoolExpr::not(BoolExpr::Xor(
                            Box::new(BoolExpr::cmp(CmpOp::Lt, ea.clone(), SymExpr::Const(0))),
                            Box::new(BoolExpr::cmp(CmpOp::Lt, eb.clone(), SymExpr::Const(0))),
                        ));
                        let nonzero = BoolExpr::cmp(
                            CmpOp::Ne,
                            SymExpr::trunc_divmod(ea, eb, true),
                            SymExpr::Const(0),
                        );
                        SymExpr::add(
                            quotient,
                            SymExpr::Ite {
                                cond: Box::new(BoolExpr::and(positive, nonzero)),
                                then_val: Box::new(SymExpr::Const(1)),
                                else_val: Box::new(SymExpr::Const(0)),
                            },
                        )
                    }
                }
            }
            _ => return Err(format!("Unsupported integer operation {op}")),
        })
    }

    fn bind_func_arguments(&mut self, raw_args: &[(String, String)]) -> Result<(), String> {
        let mut non_abi_scalars = 0usize;
        for (_, ty) in raw_args {
            if !ty.contains("#hacc.arg_type<") && !ty.contains("memref<") && !ty.contains("!tt.ptr")
            {
                non_abi_scalars += 1;
            }
        }
        let declared_scalars = self.contract.dim_order.len() + self.contract.scalar_order.len();
        let has_implicit_grid3 = non_abi_scalars == declared_scalars + 3;

        let remaining = self
            .contract
            .tensor_order
            .iter()
            .filter(|t| {
                self.contract.tensors[*t].param_index.is_none()
                    && !raw_args.iter().any(|(ssa, ty)| {
                        (ty.contains("memref<") || ty.contains("!tt.ptr"))
                            && ssa.trim_start_matches('%') == t.as_str()
                    })
            })
            .cloned()
            .collect::<Vec<_>>();
        let mut positional = remaining.into_iter();
        let mut s_idx = 0usize;
        for (arg_idx, (ssa, ty)) in raw_args.iter().enumerate() {
            let arg_clean = ssa.trim_start_matches('%');
            if let Some(abi_pos) = ty.find("#hacc.arg_type<") {
                let rest = &ty[abi_pos + 15..];
                let abi_kind = match rest.find('>') {
                    Some(ge) => rest[..ge].trim(),
                    None => "abi",
                };
                self.abi_bindings.push(AbiParamBinding {
                    param_index: arg_idx,
                    param_symbol: ssa.clone(),
                    byte_offset: 0,
                    byte_width: 8,
                    ir_type: ty.clone(),
                    binding_kind: format!("hacc_{}", abi_kind),
                    contract_target: format!("__hacc_{}", abi_kind),
                    access: None,
                    binding_source: "hacc_attr".to_string(),
                });
                if ty.contains("memref<") {
                    let hacc_len = if abi_kind == "workspace" {
                        match self.contract.workspace_bytes_per_block_expr.as_deref() {
                            Some(ws_e) => parse_contract_expr(ws_e)?,
                            None => SymExpr::Const(64),
                        }
                    } else {
                        SymExpr::Const(64)
                    };
                    self.mem_env.insert(
                        ssa.clone(),
                        MemRefDesc {
                            space: "gm".to_string(),
                            buffer: format!("__hacc_{}", abi_kind),
                            base_byte_offset: SymExpr::Const(0),
                            byte_offset: SymExpr::Const(0),
                            byte_len: hacc_len,
                            elem_bytes: 1,
                            elem_dtype: "i8".to_string(),
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                } else {
                    self.const_env.insert(ssa.clone(), 0);
                    self.emit(CfgInst::AssignSym {
                        dst: ssa.clone(),
                        expr: SymExpr::Const(0),
                        uses: Vec::new(),
                    });
                }
                continue;
            }

            if ty.contains("memref<") || ty.contains("!tt.ptr") {
                let explicit_t = self
                    .contract
                    .tensor_order
                    .iter()
                    .find(|tn| {
                        self.contract
                            .tensors
                            .get(*tn)
                            .is_some_and(|tb| tb.param_index == Some(arg_idx))
                    })
                    .cloned();
                let (matched_t, b_src) = if let Some(exp_tn) = explicit_t {
                    (exp_tn, "explicit_index")
                } else if self
                    .contract
                    .tensors
                    .get(arg_clean)
                    .is_some_and(|tb| tb.param_index.is_none())
                {
                    (arg_clean.to_string(), "name_match")
                } else if let Some(t) = positional.next() {
                    (t, "positional_order")
                } else {
                    (arg_clean.to_string(), "unbound")
                };
                if self.contract.abi_mode == Some(AbiBindingMode::StrictExplicit)
                    && b_src == "positional_order"
                {
                    self.emit(CfgInst::UnsupportedEffect {
                        reason: format!(
                            "Strict explicit ABI mode rejects positional tensor binding for '{}'",
                            ssa
                        ),
                    });
                }
                let (st_elems, eb, space, dt) = match parse_memref_type_info(ty) {
                    Some((se, e, sp, d)) => (se, e, sp, d),
                    None => {
                        let dtype = ty
                            .split_once("!tt.ptr<")
                            .and_then(|(_, rest)| rest.split([',', '>']).next())
                            .ok_or_else(|| format!("Unsupported MLIR memory argument type '{ty}'"))?
                            .trim();
                        (
                            None,
                            elem_bytes_of_dtype(dtype)?,
                            "gm".to_string(),
                            dtype.to_string(),
                        )
                    }
                };
                let acc_opt = self
                    .contract
                    .tensors
                    .get(&matched_t)
                    .map(|tb| tb.access.clone());
                self.abi_bindings.push(AbiParamBinding {
                    param_index: arg_idx,
                    param_symbol: ssa.clone(),
                    byte_offset: 0,
                    byte_width: 8,
                    ir_type: format!("memref<{}>", dt),
                    binding_kind: "tensor_memref".to_string(),
                    contract_target: matched_t.clone(),
                    access: acc_opt,
                    binding_source: b_src.to_string(),
                });
                let init_bytes = match st_elems {
                    Some(cnt) => SymExpr::Const(cnt * eb),
                    None => SymExpr::Const(eb),
                };
                self.mem_env.insert(
                    ssa.clone(),
                    MemRefDesc {
                        space: space.clone(),
                        buffer: matched_t.clone(),
                        base_byte_offset: SymExpr::Const(0),
                        byte_offset: SymExpr::Const(0),
                        byte_len: init_bytes.clone(),
                        elem_bytes: eb,
                        elem_dtype: dt,
                        row_count: None,
                        row_stride_elems: None,
                    },
                );
                self.emit(CfgInst::AssignPtr {
                    dst: ssa.clone(),
                    ptr: PtrInfo {
                        space,
                        buffer: matched_t,
                        byte_offset: SymExpr::Const(0),
                        byte_len: Some(init_bytes),
                        elem_bytes: eb,
                    },
                    uses: Vec::new(),
                });
            } else {
                let mut is_contract_bound = true;
                let mut b_src = "positional_order";
                let mut target_lbl = String::new();
                let bound_expr = if self.contract.dims.contains_key(arg_clean) {
                    b_src = "name_match";
                    target_lbl = arg_clean.to_string();
                    SymExpr::Var(arg_clean.to_string())
                } else if let Some(sb) = self.contract.scalar_bindings.get(arg_clean) {
                    b_src = "name_match";
                    target_lbl = arg_clean.to_string();
                    match parse_contract_expr(&sb.expr) {
                        Ok(SymExpr::Const(cv)) => {
                            self.const_env.insert(ssa.clone(), cv);
                            SymExpr::Const(cv)
                        }
                        _ => SymExpr::Var(arg_clean.to_string()),
                    }
                } else if s_idx < self.contract.dim_order.len() {
                    let d = self.contract.dim_order[s_idx].clone();
                    s_idx += 1;
                    target_lbl = d.clone();
                    SymExpr::Var(d)
                } else if s_idx - self.contract.dim_order.len() < self.contract.scalar_order.len() {
                    let sc =
                        self.contract.scalar_order[s_idx - self.contract.dim_order.len()].clone();
                    s_idx += 1;
                    target_lbl = sc.clone();
                    match self
                        .contract
                        .scalar_bindings
                        .get(&sc)
                        .and_then(|sb| parse_contract_expr(&sb.expr).ok())
                    {
                        Some(SymExpr::Const(cv)) => {
                            self.const_env.insert(ssa.clone(), cv);
                            SymExpr::Const(cv)
                        }
                        _ => SymExpr::Var(sc),
                    }
                } else if has_implicit_grid3 {
                    let grid_pos = s_idx - declared_scalars;
                    s_idx += 1;
                    b_src = "implicit_grid3";
                    target_lbl = format!("grid_{}", grid_pos);
                    if grid_pos == 0 {
                        parse_contract_expr(&self.contract.block_dim_expr)?
                    } else {
                        self.const_env.insert(ssa.clone(), 1);
                        SymExpr::Const(1)
                    }
                } else {
                    is_contract_bound = false;
                    b_src = "unbound";
                    s_idx += 1;
                    SymExpr::UnknownVal(format!("Unbound MLIR scalar parameter '{}'", ssa))
                };
                if self.contract.abi_mode == Some(AbiBindingMode::StrictExplicit)
                    && b_src == "positional_order"
                {
                    self.emit(CfgInst::UnsupportedEffect {
                        reason: format!(
                            "Strict explicit ABI mode rejects positional scalar binding for '{}'",
                            ssa
                        ),
                    });
                }
                if is_contract_bound {
                    if let Some(bits) = parse_narrow_mlir_int_bits(ty) {
                        self.narrow_int_env.insert(
                            ssa.clone(),
                            (bound_expr.clone(), bits, format!("mlir:abi_arg:{}", ssa)),
                        );
                    }
                }
                let ty_base = ty
                    .split(|c: char| c.is_ascii_whitespace() || c == '{')
                    .next()
                    .map_or("", |v| v);
                let bw = elem_bytes_of_dtype(ty_base)?;
                self.abi_bindings.push(AbiParamBinding {
                    param_index: arg_idx,
                    param_symbol: ssa.clone(),
                    byte_offset: 0,
                    byte_width: bw,
                    ir_type: ty_base.to_string(),
                    binding_kind: "scalar".to_string(),
                    contract_target: target_lbl,
                    access: None,
                    binding_source: b_src.to_string(),
                });
                if matches!(ty_base, "f16" | "bf16" | "f32" | "f64") {
                    let p_key = match &bound_expr {
                        SymExpr::Var(vn) => vn.clone(),
                        _ => arg_clean.to_string(),
                    };
                    self.emit(CfgInst::AssignVal {
                        dst: ssa.clone(),
                        val: ValueExpr::F32(format!("fp_param:{}", p_key)),
                        uses: Vec::new(),
                    });
                } else {
                    self.emit(CfgInst::AssignSym {
                        dst: ssa.clone(),
                        expr: bound_expr,
                        uses: Vec::new(),
                    });
                }
            }
        }
        Ok(())
    }

    fn effective_mem_footprint(&self, mv: &MemRefDesc) -> (SymExpr, SymExpr, BoolExpr) {
        if mv.space == "gm" {
            if let (Some(rc), Some(rst)) = (&mv.row_count, &mv.row_stride_elems) {
                let rvar = SymExpr::Var("__dma_row".to_string());
                let row_byte_off = SymExpr::mul(
                    SymExpr::mul(rvar.clone(), rst.clone()),
                    SymExpr::Const(mv.elem_bytes),
                );
                let eff_lo = SymExpr::add(mv.byte_offset.clone(), row_byte_off);
                let eff_len = mv.byte_len.clone();
                let g_rc_pos = BoolExpr::Cmp {
                    op: CmpOp::Gt,
                    lhs: Box::new(rc.clone()),
                    rhs: Box::new(SymExpr::Const(0)),
                };
                let g_len_pos = BoolExpr::Cmp {
                    op: CmpOp::Gt,
                    lhs: Box::new(eff_len.clone()),
                    rhs: Box::new(SymExpr::Const(0)),
                };
                let g_r_lo = BoolExpr::Cmp {
                    op: CmpOp::Ge,
                    lhs: Box::new(rvar.clone()),
                    rhs: Box::new(SymExpr::Const(0)),
                };
                let g_r_hi = BoolExpr::Cmp {
                    op: CmpOp::Lt,
                    lhs: Box::new(rvar),
                    rhs: Box::new(rc.clone()),
                };
                let g = BoolExpr::and(
                    BoolExpr::and(g_rc_pos, g_len_pos),
                    BoolExpr::and(g_r_lo, g_r_hi),
                );
                return (eff_lo, eff_len, g);
            }
        }
        let g = if mv.space == "gm" {
            BoolExpr::Cmp {
                op: CmpOp::Gt,
                lhs: Box::new(mv.byte_len.clone()),
                rhs: Box::new(SymExpr::Const(0)),
            }
        } else {
            BoolExpr::Lit(true)
        };
        (mv.byte_offset.clone(), mv.byte_len.clone(), g)
    }

    fn emit_dma_pair(
        &mut self,
        sv: &MemRefDesc,
        dv: &MemRefDesc,
        pipe: &str,
        padded: bool,
        atomic_tag: Option<&str>,
    ) {
        if let Some(tag) = atomic_tag {
            if !matches!(
                tag,
                "add" | "min" | "max" | "and" | "or" | "xor" | "exchange"
            ) {
                self.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Unsupported atomic operation {tag}"),
                });
                return;
            }
        }
        let is_atomic = atomic_tag.is_some();
        self.units_used.insert(pipe.to_string());
        let gran = self.arch.dma_min_granularity_bytes;
        let (s_lo, s_len, s_guard) = self.effective_mem_footprint(sv);
        let (d_lo, d_len, d_guard) = self.effective_mem_footprint(dv);
        self.invalidate_sram_write(&dv.space, &dv.buffer, &d_lo, &d_len);
        if sv.space == "gm" && dv.space != "gm" {
            self.ub_origin.insert(
                (dv.buffer.clone(), dv.byte_offset.clone()),
                (sv.buffer.clone(), sv.byte_offset.clone()),
            );
        } else if sv.space != "gm" && dv.space != "gm" {
            if let (Some(s_off), Some(d_off)) = (
                sv.byte_offset.eval_const_i64(),
                dv.byte_offset.eval_const_i64(),
            ) {
                if sv.byte_len == SymExpr::Const(sv.elem_bytes) && sv.elem_bytes == dv.elem_bytes {
                    if let Some(entry) = self
                        .sram_scalar_env
                        .get(&(self.cur_bb, sv.buffer.clone(), s_off, sv.elem_bytes))
                        .cloned()
                    {
                        self.sram_scalar_env.insert(
                            (self.cur_bb, dv.buffer.clone(), d_off, dv.elem_bytes),
                            entry,
                        );
                    }
                }
            }
        }
        let is_subgran_static_load = matches!(s_len, SymExpr::Const(b) if b > 0 && b < gran);
        let is_subgran_static_store = matches!(d_len, SymExpr::Const(b) if b > 0 && b < gran);
        let s_phys = if padded || sv.space != "gm" || is_subgran_static_load {
            s_len.clone()
        } else {
            SymExpr::align_up(s_len.clone(), gran)
        };
        let d_phys = if padded || is_atomic || dv.space != "gm" || is_subgran_static_store {
            d_len.clone()
        } else {
            SymExpr::align_up(d_len.clone(), gran)
        };
        let mut r_uses = Vec::new();
        let mut tmp_set = BTreeSet::new();
        kverify_ir::expr::collect_sym_vars(&s_lo, &mut tmp_set);
        kverify_ir::expr::collect_sym_vars(&s_len, &mut tmp_set);
        kverify_ir::expr::collect_sym_vars(&d_lo, &mut tmp_set);
        kverify_ir::expr::collect_sym_vars(&d_len, &mut tmp_set);
        kverify_ir::expr::collect_bool_vars(&s_guard, &mut tmp_set);
        kverify_ir::expr::collect_bool_vars(&d_guard, &mut tmp_set);
        for v in tmp_set {
            if v.starts_with('%') {
                r_uses.push(v);
            }
        }

        self.op_counter += 1;
        let op1 = self.op_counter;
        let dcci = self.dcci_active;
        self.emit(CfgInst::MemAccess {
            op_id: op1,
            unit: pipe.to_string(),
            kind: MemKind::Read,
            space: sv.space.clone(),
            buffer: sv.buffer.clone(),
            logical_lo: s_lo.clone(),
            logical_hi: SymExpr::add(s_lo.clone(), s_len),
            physical_lo: s_lo.clone(),
            physical_hi: SymExpr::add(s_lo.clone(), s_phys),
            alignment_req: if sv.space != "gm" {
                match self.arch.sram_pools.get(&sv.space) {
                    Some(pool) => pool.alignment_bytes,
                    None => gran,
                }
            } else {
                sv.elem_bytes
            },
            inst_guard: s_guard,
            dcci_covered: dcci,
            proxy_fenced: false,
            value_expr: None,
            uses: r_uses.clone(),
            val_uses: Vec::new(),
        });

        self.op_counter += 1;
        let op2 = self.op_counter;
        let write_kind = if is_atomic && dv.space == "gm" {
            MemKind::AtomicRmw
        } else {
            MemKind::Write
        };
        self.emit(CfgInst::MemAccess {
            op_id: op2,
            unit: pipe.to_string(),
            kind: write_kind,
            space: dv.space.clone(),
            buffer: dv.buffer.clone(),
            logical_lo: d_lo.clone(),
            logical_hi: SymExpr::add(d_lo.clone(), d_len),
            physical_lo: d_lo.clone(),
            physical_hi: SymExpr::add(d_lo, d_phys),
            alignment_req: if dv.space != "gm" {
                match self.arch.sram_pools.get(&dv.space) {
                    Some(pool) => pool.alignment_bytes,
                    None => gran,
                }
            } else {
                dv.elem_bytes
            },
            inst_guard: d_guard,
            dcci_covered: dcci,
            proxy_fenced: false,
            value_expr: if is_mlir_int_dtype(&sv.elem_dtype)
                && is_mlir_int_dtype(&dv.elem_dtype)
                && !is_atomic
            {
                None
            } else {
                let base_v = ValueExpr::Input {
                    tensor: sv.buffer.clone(),
                    byte_offset: s_lo,
                }
                .extend_input(&sv.elem_dtype);
                match atomic_tag {
                    Some(atag) if dv.space == "gm" => Some(ValueExpr::Unary {
                        op: format!("atomic_{}_{}", atag, dv.elem_dtype),
                        arg: Box::new(base_v),
                    }),
                    _ => Some(base_v),
                }
            },
            uses: r_uses,
            val_uses: Vec::new(),
        });
    }

    fn emit_hard_sync_event(
        &mut self,
        kind: SyncKind,
        src_p: &str,
        dst_p: &str,
        ev_id: i64,
        lag: i64,
    ) {
        self.op_counter += 1;
        let op_id = self.op_counter;
        self.emit(CfgInst::SyncEvent {
            op_id,
            kind,
            src_unit: src_p.to_string(),
            dst_unit: dst_p.to_string(),
            channel: format!("{}_{}_ev{}", src_p, dst_p, ev_id),
            slot_index: None,
            sem_class: "hard_event".to_string(),
            flag_id: ev_id,
            mode_id: 0,
            explicit_lag: lag,
            inst_guard: BoolExpr::Lit(true),
            uses: Vec::new(),
        });
    }

    fn emit_mmad_l1(
        &mut self,
        in_regs: &[String],
        out_reg: &str,
        sync_ev_args: Option<(i64, i64, i64, i64)>,
    ) {
        self.units_used.insert("PIPE_MTE1".to_string());
        self.units_used.insert("PIPE_M".to_string());
        let dcci = self.dcci_active;

        if let Some((w0, w1, _, _)) = sync_ev_args {
            if w0 >= 0 {
                self.emit_hard_sync_event(SyncKind::Wait, "PIPE_MTE2", "PIPE_MTE1", w0, 0);
            }
            if w1 >= 0 {
                self.emit_hard_sync_event(SyncKind::Wait, "PIPE_MTE2", "PIPE_MTE1", w1, 0);
            }
        }

        for ir in in_regs.iter().take(2) {
            if let Some(mv) = self.mem_env.get(ir).cloned() {
                let mut uses = Vec::new();
                let mut tset = BTreeSet::new();
                kverify_ir::expr::collect_sym_vars(&mv.byte_offset, &mut tset);
                kverify_ir::expr::collect_sym_vars(&mv.byte_len, &mut tset);
                for v in tset {
                    if v.starts_with('%') {
                        uses.push(v);
                    }
                }
                let align_r = match self.arch.sram_pools.get(&mv.space) {
                    Some(pool) => pool.alignment_bytes,
                    None => 32,
                };
                self.op_counter += 1;
                let op_id = self.op_counter;
                self.emit(CfgInst::MemAccess {
                    op_id,
                    unit: "PIPE_MTE1".to_string(),
                    kind: MemKind::Read,
                    space: mv.space,
                    buffer: mv.buffer,
                    logical_lo: mv.byte_offset.clone(),
                    logical_hi: SymExpr::add(mv.byte_offset.clone(), mv.byte_len.clone()),
                    physical_lo: mv.byte_offset.clone(),
                    physical_hi: SymExpr::add(mv.byte_offset, mv.byte_len),
                    alignment_req: align_r,
                    inst_guard: BoolExpr::Lit(true),
                    dcci_covered: dcci,
                    proxy_fenced: false,
                    value_expr: None,
                    uses,
                    val_uses: Vec::new(),
                });
            }
        }

        if let Some((_, _, s0, s1)) = sync_ev_args {
            if s0 >= 0 {
                self.emit_hard_sync_event(SyncKind::Signal, "PIPE_MTE1", "PIPE_MTE2", s0, -1);
            }
            if s1 >= 0 {
                self.emit_hard_sync_event(SyncKind::Signal, "PIPE_MTE1", "PIPE_MTE2", s1, -1);
            }
        }

        if let Some(ov) = self.mem_env.get(out_reg).cloned() {
            let mut uses = Vec::new();
            let mut tset = BTreeSet::new();
            kverify_ir::expr::collect_sym_vars(&ov.byte_offset, &mut tset);
            kverify_ir::expr::collect_sym_vars(&ov.byte_len, &mut tset);
            for v in tset {
                if v.starts_with('%') {
                    uses.push(v);
                }
            }
            let align_w = match self.arch.sram_pools.get(&ov.space) {
                Some(pool) => pool.alignment_bytes,
                None => 512,
            };
            self.op_counter += 1;
            let op_id = self.op_counter;
            self.emit(CfgInst::MemAccess {
                op_id,
                unit: "PIPE_M".to_string(),
                kind: MemKind::Write,
                space: ov.space,
                buffer: ov.buffer,
                logical_lo: ov.byte_offset.clone(),
                logical_hi: SymExpr::add(ov.byte_offset.clone(), ov.byte_len.clone()),
                physical_lo: ov.byte_offset.clone(),
                physical_hi: SymExpr::add(ov.byte_offset, ov.byte_len),
                alignment_req: align_w,
                inst_guard: BoolExpr::Lit(true),
                dcci_covered: dcci,
                proxy_fenced: false,
                value_expr: None,
                uses,
                val_uses: Vec::new(),
            });
        }
    }

    fn emit_hivm_compute(
        &mut self,
        op_name: &str,
        in_regs: &[String],
        out_reg: &str,
        signature: &str,
    ) {
        let out_space = match self.mem_env.get(out_reg) {
            Some(m) => m.space.clone(),
            None => {
                self.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Unresolved output memref '{}' in '{}'", out_reg, op_name),
                });
                return;
            }
        };
        let unit = if op_name.contains("mmad") || op_name.contains("matmul") {
            "PIPE_M"
        } else if op_name.contains("fixpipe") {
            "PIPE_FIX"
        } else if op_name.contains("vbrc") && out_space == "l1" {
            "PIPE_MTE2"
        } else {
            "PIPE_V"
        };
        self.units_used.insert(unit.to_string());
        let dcci = self.dcci_active;
        let mut in_vals: Vec<ValueExpr> = Vec::new();

        for ir in in_regs {
            if let Some(mv) = self.mem_env.get(ir).cloned() {
                let mut uses = Vec::new();
                let mut tset = BTreeSet::new();
                kverify_ir::expr::collect_sym_vars(&mv.byte_offset, &mut tset);
                kverify_ir::expr::collect_sym_vars(&mv.byte_len, &mut tset);
                for v in tset {
                    if v.starts_with('%') {
                        uses.push(v);
                    }
                }
                let align_r = match self.arch.sram_pools.get(&mv.space) {
                    Some(pool) => pool.alignment_bytes,
                    None => 1,
                };
                self.op_counter += 1;
                let op_id = self.op_counter;
                self.emit(CfgInst::MemAccess {
                    op_id,
                    unit: unit.to_string(),
                    kind: MemKind::Read,
                    space: mv.space,
                    buffer: mv.buffer.clone(),
                    logical_lo: mv.byte_offset.clone(),
                    logical_hi: SymExpr::add(mv.byte_offset.clone(), mv.byte_len.clone()),
                    physical_lo: mv.byte_offset.clone(),
                    physical_hi: SymExpr::add(mv.byte_offset.clone(), mv.byte_len),
                    alignment_req: align_r,
                    inst_guard: BoolExpr::Lit(true),
                    dcci_covered: dcci,
                    proxy_fenced: false,
                    value_expr: None,
                    uses,
                    val_uses: Vec::new(),
                });
                in_vals.push(ValueExpr::Input {
                    tensor: mv.buffer,
                    byte_offset: mv.byte_offset,
                });
            } else if let Some(&cv) = self.const_env.get(ir) {
                in_vals.push(ValueExpr::int_to_f32(SymExpr::Const(cv), 64, true));
            } else if ir.starts_with('%') {
                in_vals.push(ValueExpr::Var(ir.clone()));
            }
        }

        if let Some(ov) = self.mem_env.get(out_reg).cloned() {
            let mut uses = Vec::new();
            let mut tset = BTreeSet::new();
            kverify_ir::expr::collect_sym_vars(&ov.byte_offset, &mut tset);
            kverify_ir::expr::collect_sym_vars(&ov.byte_len, &mut tset);
            for v in tset {
                if v.starts_with('%') {
                    uses.push(v);
                }
            }
            let align_w = match self.arch.sram_pools.get(&ov.space) {
                Some(pool) => pool.alignment_bytes,
                None => 1,
            };
            let short_tag = op_name.split('.').last().map_or("vop", |v| v).to_string();
            let out_is_int = is_mlir_int_dtype(&ov.elem_dtype);
            let mut next_sram_scalar: Option<(i64, (SymExpr, Option<BoolExpr>, Vec<String>))> =
                None;
            if ov.space != "gm" && out_is_int && ov.byte_len == SymExpr::Const(ov.elem_bytes) {
                if let Some(out_off) = ov.byte_offset.eval_const_i64() {
                    if short_tag == "vsel" && in_regs.len() >= 3 {
                        if let (
                            Some((c_sym, c_bopt, c_u)),
                            Some((t_sym, t_bopt, t_u)),
                            Some((e_sym, e_bopt, e_u)),
                        ) = (
                            self.resolve_sram_or_scalar_int(&in_regs[0], None),
                            self.resolve_sram_or_scalar_int(&in_regs[1], Some(ov.elem_bytes)),
                            self.resolve_sram_or_scalar_int(&in_regs[2], Some(ov.elem_bytes)),
                        ) {
                            let cond_b = match c_bopt {
                                Some(b) => b,
                                None => BoolExpr::Cmp {
                                    op: CmpOp::Ne,
                                    lhs: Box::new(c_sym),
                                    rhs: Box::new(SymExpr::Const(0)),
                                },
                            };
                            let mut merged_u = c_u;
                            for u in t_u.into_iter().chain(e_u) {
                                if !merged_u.contains(&u) {
                                    merged_u.push(u);
                                }
                            }
                            let out_sym = SymExpr::Ite {
                                cond: Box::new(cond_b.clone()),
                                then_val: Box::new(t_sym.clone()),
                                else_val: Box::new(e_sym.clone()),
                            };
                            let out_b = if ov.elem_dtype == "i1" {
                                let tb = match t_bopt {
                                    Some(b) => b,
                                    None => BoolExpr::Cmp {
                                        op: CmpOp::Ne,
                                        lhs: Box::new(t_sym),
                                        rhs: Box::new(SymExpr::Const(0)),
                                    },
                                };
                                let eb = match e_bopt {
                                    Some(b) => b,
                                    None => BoolExpr::Cmp {
                                        op: CmpOp::Ne,
                                        lhs: Box::new(e_sym),
                                        rhs: Box::new(SymExpr::Const(0)),
                                    },
                                };
                                Some(BoolExpr::or(
                                    BoolExpr::and(cond_b.clone(), tb),
                                    BoolExpr::and(BoolExpr::not(cond_b), eb),
                                ))
                            } else {
                                None
                            };
                            next_sram_scalar = Some((out_off, (out_sym, out_b, merged_u)));
                        }
                    } else if short_tag == "vbrc"
                        && in_regs.len() == 1
                        && !self.mem_env.contains_key(&in_regs[0])
                    {
                        if let Some(entry) =
                            self.resolve_sram_or_scalar_int(&in_regs[0], Some(ov.elem_bytes))
                        {
                            next_sram_scalar = Some((out_off, entry));
                        }
                    } else if short_tag == "vnot" && in_regs.len() == 1 && ov.elem_dtype == "i1" {
                        if let Some((in_s, in_bopt, in_u)) =
                            self.resolve_sram_or_scalar_int(&in_regs[0], Some(ov.elem_bytes))
                        {
                            let ib = match in_bopt {
                                Some(b) => b,
                                None => BoolExpr::Cmp {
                                    op: CmpOp::Ne,
                                    lhs: Box::new(in_s),
                                    rhs: Box::new(SymExpr::Const(0)),
                                },
                            };
                            let nb = BoolExpr::not(ib);
                            let ns = SymExpr::Ite {
                                cond: Box::new(nb.clone()),
                                then_val: Box::new(SymExpr::Const(1)),
                                else_val: Box::new(SymExpr::Const(0)),
                            };
                            next_sram_scalar = Some((out_off, (ns, Some(nb), in_u)));
                        }
                    } else if short_tag == "vcast" && in_regs.len() == 1 {
                        if let Some(imv) = self.mem_env.get(&in_regs[0]) {
                            if is_mlir_int_dtype(&imv.elem_dtype) {
                                if let Some((in_sym, _, in_u)) =
                                    self.resolve_sram_or_scalar_int(&in_regs[0], None)
                                {
                                    let in_bits = if imv.elem_dtype == "i1" {
                                        1u32
                                    } else {
                                        (imv.elem_bytes * 8) as u32
                                    };
                                    let out_bits = if ov.elem_dtype == "i1" {
                                        1u32
                                    } else {
                                        (ov.elem_bytes * 8) as u32
                                    };
                                    let casted = if out_bits < in_bits {
                                        SymExpr::TruncBits {
                                            expr: Box::new(in_sym),
                                            bits: out_bits,
                                        }
                                    } else if imv.elem_dtype == "i1"
                                        || imv.elem_dtype.starts_with('u')
                                    {
                                        SymExpr::ZeroExt {
                                            expr: Box::new(in_sym),
                                            bits: in_bits,
                                        }
                                    } else {
                                        SymExpr::SignExt {
                                            expr: Box::new(in_sym),
                                            bits: in_bits,
                                        }
                                    };
                                    let cb = if ov.elem_dtype == "i1" {
                                        Some(BoolExpr::Cmp {
                                            op: CmpOp::Ne,
                                            lhs: Box::new(casted.clone()),
                                            rhs: Box::new(SymExpr::Const(0)),
                                        })
                                    } else {
                                        None
                                    };
                                    next_sram_scalar = Some((out_off, (casted, cb, in_u)));
                                }
                            }
                        }
                    }
                }
            }
            self.invalidate_sram_write(&ov.space, &ov.buffer, &ov.byte_offset, &ov.byte_len);
            if let Some((out_off, entry)) = next_sram_scalar {
                self.sram_scalar_env.insert(
                    (self.cur_bb, ov.buffer.clone(), out_off, ov.elem_bytes),
                    entry,
                );
            }
            let any_in_is_int = in_regs
                .iter()
                .filter_map(|ir| self.mem_env.get(ir))
                .any(|mv| is_mlir_int_dtype(&mv.elem_dtype));
            let v_out = if short_tag == "varange" {
                Some(ValueExpr::Unary {
                    op: "varange".to_string(),
                    arg: Box::new(ValueExpr::F32("0".to_string())),
                })
            } else if (out_is_int && short_tag != "vcmp" && short_tag != "vnot")
                || (short_tag.starts_with("vreduce") && any_in_is_int)
            {
                None
            } else if short_tag.starts_with("vreduce") && !in_vals.is_empty() {
                let Some(first_in_elem_cnt) = reduction_length(signature) else {
                    self.emit(CfgInst::UnsupportedEffect {
                        reason: "Unresolved floating reduction length".into(),
                    });
                    return;
                };
                let red_op = if short_tag.contains("max") {
                    "max"
                } else if short_tag.contains("min") {
                    "min"
                } else {
                    "sum"
                };
                Some(ValueExpr::Reduce {
                    op: red_op.to_string(),
                    elem_count: first_in_elem_cnt,
                    topology: ReduceTopology::FixedUnknownImplTree,
                    arg: Box::new(in_vals[0].clone()),
                })
            } else if short_tag == "vsel" && in_vals.len() >= 3 {
                let cond_key = match &in_vals[0] {
                    ValueExpr::Input {
                        tensor,
                        byte_offset,
                    } => {
                        format!("sram_bool:{}@{:?}", tensor, byte_offset)
                    }
                    ValueExpr::Var(vn) => vn.clone(),
                    other => format!("{:?}", other),
                };
                Some(ValueExpr::Select {
                    cond: cond_key,
                    cond_bool: None,
                    then_val: Box::new(in_vals[1].clone()),
                    else_val: Box::new(in_vals[2].clone()),
                })
            } else if in_vals.len() >= 2 {
                let comm = short_tag == "vadd"
                    || short_tag == "vmul"
                    || short_tag == "vmax"
                    || short_tag == "vmin";
                Some(ValueExpr::Binary {
                    op: short_tag,
                    lhs: Box::new(in_vals[0].clone()),
                    rhs: Box::new(in_vals[1].clone()),
                    commutative: comm,
                })
            } else if in_vals.len() == 1 {
                Some(ValueExpr::Unary {
                    op: short_tag,
                    arg: Box::new(in_vals[0].clone()),
                })
            } else {
                None
            };
            self.op_counter += 1;
            let op_id = self.op_counter;
            self.emit(CfgInst::MemAccess {
                op_id,
                unit: unit.to_string(),
                kind: MemKind::Write,
                space: ov.space,
                buffer: ov.buffer,
                logical_lo: ov.byte_offset.clone(),
                logical_hi: SymExpr::add(ov.byte_offset.clone(), ov.byte_len.clone()),
                physical_lo: ov.byte_offset.clone(),
                physical_hi: SymExpr::add(ov.byte_offset, ov.byte_len),
                alignment_req: align_w,
                inst_guard: BoolExpr::Lit(true),
                dcci_covered: dcci,
                proxy_fenced: false,
                value_expr: v_out,
                uses,
                val_uses: Vec::new(),
            });
        }
    }

    fn finish(mut self) -> CfgProgram {
        self.flush_active_site();
        let mut prog = CfgProgram {
            name: self.kernel_name,
            frontend: "hivm_mlir".to_string(),
            core_role: self.core_role,
            entry: 0,
            blocks: {
                let last_id = self.cur_bb;
                self.blocks[last_id].term = Terminator::Return;
                self.blocks
            },
            units_used: self.units_used,
            structured_loops: self.structured_loops,
            abi_bindings: self.abi_bindings,
            launch_reqs: LaunchRequirements::empty(),
            locations: self.loc_table,
            sync_parities: BTreeMap::new(),
            tma_transfers: Vec::new(),
        };
        prog.recompute_cfg_edges();
        prog
    }
}

#[derive(Debug, Clone)]
struct GenericOp {
    start_byte: usize,
    results: Vec<String>,
    name: String,
    operands: Vec<String>,
    props_raw: String,
    regions: Vec<GenericBlock>,
    attrs_raw: String,
    sig_raw: String,
}

#[derive(Debug, Clone)]
struct GenericBlock {
    args: Vec<(String, String)>,
    ops: Vec<GenericOp>,
}

struct GenericParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    base_offset: usize,
}

impl<'a> GenericParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        if self.pos < self.bytes.len() {
            Some(self.bytes[self.pos])
        } else {
            None
        }
    }

    fn read_balanced_with_offset(
        &mut self,
        open: u8,
        close: u8,
    ) -> Result<(usize, String), String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != open {
            return Err(format!("Expected '{}' at {}", open as char, self.pos));
        }
        self.pos += 1;
        let start = self.pos;
        let abs_start = self.base_offset + start;
        let mut depth = 1i32;
        let mut in_str = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if in_str {
                if b == b'\\' && self.pos + 1 < self.bytes.len() {
                    self.pos += 2;
                    continue;
                }
                if b == b'"' {
                    in_str = false;
                }
                self.pos += 1;
            } else {
                if b == b'"' {
                    in_str = true;
                } else if b == open {
                    depth += 1;
                } else if b == close {
                    depth -= 1;
                    if depth == 0 {
                        let out = std::str::from_utf8(&self.bytes[start..self.pos])
                            .map_err(|_| "Bad UTF-8".to_string())?
                            .to_string();
                        self.pos += 1;
                        return Ok((abs_start, out));
                    }
                }
                self.pos += 1;
            }
        }
        Err("Unbalanced delimiter in generic MLIR".to_string())
    }

    fn read_balanced(&mut self, open: u8, close: u8) -> Result<String, String> {
        self.read_balanced_with_offset(open, close).map(|(_, s)| s)
    }

    fn read_quoted(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
            return Err(format!("Expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            if self.bytes[self.pos] == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "Bad UTF-8".to_string())?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            }
            self.pos += 1;
        }
        Err("Unterminated string in generic MLIR".to_string())
    }

    fn read_type_signature(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
            return Ok(String::new());
        }
        self.pos += 1;
        self.skip_ws();
        let in_tys = self.read_balanced(b'(', b')')?;
        self.skip_ws();
        if self.pos + 1 < self.bytes.len()
            && self.bytes[self.pos] == b'-'
            && self.bytes[self.pos + 1] == b'>'
        {
            self.pos += 2;
        }
        self.skip_ws();
        let out_tys = if self.peek() == Some(b'(') {
            self.read_balanced(b'(', b')')?
        } else {
            let start = self.pos;
            let mut angle = 0i32;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'<' {
                    angle += 1;
                } else if b == b'>' {
                    angle -= 1;
                } else if angle == 0 && (b == b'\n' || b == b'}' || b == b')') {
                    break;
                }
                self.pos += 1;
            }
            std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "Bad UTF-8".to_string())?
                .trim()
                .to_string()
        };
        Ok(format!("({}) -> ({})", in_tys, out_tys))
    }

    fn parse_region_block(&mut self) -> Result<GenericBlock, String> {
        self.skip_ws();
        let mut args = Vec::new();
        if self.peek() == Some(b'^') {
            while self.pos < self.bytes.len()
                && self.bytes[self.pos] != b'('
                && self.bytes[self.pos] != b':'
            {
                self.pos += 1;
            }
            if self.peek() == Some(b'(') {
                let raw_arg_str = self.read_balanced(b'(', b')')?;
                for piece in split_top_level_commas(&raw_arg_str) {
                    if let Some(colon) = piece.find(':') {
                        args.push((
                            piece[..colon].trim().to_string(),
                            piece[colon + 1..].trim().to_string(),
                        ));
                    }
                }
            }
            self.skip_ws();
            if self.peek() == Some(b':') {
                self.pos += 1;
            }
        }
        let mut ops = Vec::new();
        while let Some(ch) = self.peek() {
            if ch == b'}' {
                break;
            }
            ops.push(self.parse_op()?);
        }
        Ok(GenericBlock { args, ops })
    }

    fn parse_op(&mut self) -> Result<GenericOp, String> {
        self.skip_ws();
        let op_start_byte = self.base_offset + self.pos;
        let mut results = Vec::new();
        if self.peek() == Some(b'%') {
            let start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos] != b'=' {
                self.pos += 1;
            }
            let lhs_str = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "Bad UTF-8".to_string())?
                .trim();
            for r in lhs_str.split(',') {
                let rt = r.trim();
                let base_r = match rt.find(':') {
                    Some(c) => rt[..c].trim(),
                    None => rt,
                };
                if !base_r.is_empty() {
                    results.push(base_r.to_string());
                }
            }
            if self.pos < self.bytes.len() && self.bytes[self.pos] == b'=' {
                self.pos += 1;
            }
        }
        let name = self.read_quoted()?;
        let operands_str = self.read_balanced(b'(', b')')?;
        let operands: Vec<String> = split_top_level_commas(&operands_str);

        let mut props_raw = String::new();
        if self.peek() == Some(b'<') {
            self.pos += 1;
            if self.peek() == Some(b'{') {
                props_raw = self.read_balanced(b'{', b'}')?;
            }
            if self.peek() == Some(b'>') {
                self.pos += 1;
            }
        }

        let mut regions = Vec::new();
        if self.peek() == Some(b'(') {
            let (reg_off, reg_blob) = self.read_balanced_with_offset(b'(', b')')?;
            let mut sub = GenericParser {
                bytes: reg_blob.as_bytes(),
                pos: 0,
                base_offset: reg_off,
            };
            while sub.peek() == Some(b'{') {
                let (blk_off, blk_blob) = sub.read_balanced_with_offset(b'{', b'}')?;
                let mut b_sub = GenericParser {
                    bytes: blk_blob.as_bytes(),
                    pos: 0,
                    base_offset: blk_off,
                };
                regions.push(b_sub.parse_region_block()?);
                if sub.peek() == Some(b',') {
                    sub.pos += 1;
                }
            }
        }

        let mut attrs_raw = String::new();
        if self.peek() == Some(b'{') {
            attrs_raw = self.read_balanced(b'{', b'}')?;
        }
        let sig_raw = self.read_type_signature()?;

        Ok(GenericOp {
            start_byte: op_start_byte,
            results,
            name,
            operands,
            props_raw,
            regions,
            attrs_raw,
            sig_raw,
        })
    }
}

#[derive(logos::Logos, Debug, PartialEq, Eq)]
#[logos(skip r"[ \t\r\n]+")]
enum AttributeToken {
    #[regex(r"[A-Za-z_][A-Za-z_0-9]*")]
    Name,
    #[regex(r"-?[0-9]+")]
    Integer,
    #[regex(r#""([^"\\]|\\.)*""#)]
    Quoted,
    #[token("=")]
    Equal,
    #[token("<")]
    Open,
    #[token(">")]
    Close,
    #[token(":")]
    Colon,
    #[token(",")]
    Comma,
    #[token("}")]
    End,
    #[regex(r"[^ \t\r\n]", priority = 0)]
    Other,
}

fn attributes(blob: &str) -> Result<Vec<(AttributeToken, &str)>, String> {
    use logos::Logos;
    AttributeToken::lexer(blob)
        .spanned()
        .map(|(t, r)| {
            Ok((
                t.map_err(|_| format!("Invalid MLIR attribute in {blob}"))?,
                &blob[r],
            ))
        })
        .collect()
}

fn extract_attr_int(blob: &str, key: &str) -> Result<Option<i64>, String> {
    use AttributeToken::*;
    let tokens = attributes(blob)?;
    let mut result = None;
    for (i, (kind, name)) in tokens.iter().enumerate() {
        if *kind != Name || *name != key {
            continue;
        }
        let [(Equal, _), (Integer, value), tail @ ..] = &tokens[i + 1..] else {
            return Err(format!("Invalid {key} attribute in {blob}"));
        };
        if result.is_some()
            || !matches!(tail.first(), None | Some((Comma | Colon | Close | End, _)))
        {
            return Err(format!("Ambiguous {key} attribute in {blob}"));
        }
        result = Some(
            value
                .parse()
                .map_err(|_| format!("Invalid {key} integer {value}"))?,
        );
    }
    Ok(result)
}

fn extract_attr_str(blob: &str, key: &str) -> Option<String> {
    let pos = blob.find(key)?;
    let after = &blob[pos + key.len()..];
    let q1 = after.find('"')?;
    let rest = &after[q1 + 1..];
    let q2 = rest.find('"')?;
    Some(rest[..q2].to_string())
}

fn extract_pipe_tokens(blob: &str) -> Result<Vec<String>, String> {
    Ok(attributes(blob)?
        .into_iter()
        .filter(|(k, s)| *k == AttributeToken::Name && s.starts_with("PIPE_"))
        .map(|(_, s)| s.to_owned())
        .collect())
}

fn extract_event_id(blob: &str) -> Result<i64, String> {
    use AttributeToken::*;
    let tokens = attributes(blob)?;
    let ids = tokens
        .windows(3)
        .filter_map(|w| match w {
            [(Open, _), (Name, s), (Close, _)] => s.strip_prefix("EVENT_ID"),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [s] = ids.as_slice() else {
        return Err(format!("Expected one MLIR EVENT_ID in {blob}"));
    };
    s.parse().map_err(|_| format!("Invalid MLIR EVENT_ID{s}"))
}

fn byte_offset_to_line_col(line_starts: &[usize], offset: usize) -> (usize, usize) {
    let idx = line_starts
        .partition_point(|&s| s <= offset)
        .saturating_sub(1);
    let start = line_starts[idx];
    (idx + 1, offset.saturating_sub(start) + 1)
}

fn lower_generic_op(
    op: &GenericOp,
    line_starts: &[usize],
    b: &mut MlirCfgBuilder<'_>,
) -> Result<(), String> {
    let (ir_line, ir_col) = byte_offset_to_line_col(line_starts, op.start_byte);
    let saved_site = b.active_site.clone();
    b.set_active_site(Some(IrSiteRecord {
        ir_line,
        ir_col: Some(ir_col),
        opcode: op.name.clone(),
        source: None,
        inlined_at: Vec::new(),
    }));
    let res = lower_generic_op_inner(op, line_starts, b);
    b.set_active_site(saved_site);
    res
}

fn lower_generic_op_inner(
    op: &GenericOp,
    line_starts: &[usize],
    b: &mut MlirCfgBuilder<'_>,
) -> Result<(), String> {
    let meta = format!("{} {} {}", op.props_raw, op.attrs_raw, op.sig_raw);
    match op.name.as_str() {
        "builtin.module" => {
            for reg in &op.regions {
                for child in &reg.ops {
                    lower_generic_op(child, line_starts, b)?;
                }
            }
        }
        "func.func" => {
            if let Some(sn) = extract_attr_str(&meta, "sym_name") {
                b.kernel_name = sn;
            }
            b.is_part_of_mix = meta.contains("part_of_mix");
            b.core_role = detect_mlir_core_role(&meta, &b.kernel_name, b.is_part_of_mix);
            if let Some(reg) = op.regions.first() {
                b.bind_func_arguments(&reg.args)?;
                for child in &reg.ops {
                    lower_generic_op(child, line_starts, b)?;
                }
            }
        }
        "func.return"
        | "scf.yield"
        | "annotation.mark"
        | "hivm.hir.debug"
        | "hivm.hir.set_ctrl"
        | "hivm.hir.set_mask_norm"
        | "hivm.hir.set_ffts_base_addr"
        | "hivm.hir.sync_block_lock"
        | "hivm.hir.sync_block_unlock"
        | "hivm.hir.create_sync_block_lock" => {}
        "arith.constant" => {
            if let Some(dst) = op.results.first() {
                let val = extract_attr_int(&meta, "value")?.ok_or("Missing value attribute")?;
                b.const_env.insert(dst.clone(), val);
                b.emit(CfgInst::AssignSym {
                    dst: dst.clone(),
                    expr: SymExpr::Const(val),
                    uses: Vec::new(),
                });
            }
        }
        "hivm.hir.get_block_idx" | "tt.get_program_id" => {
            if let Some(dst) = op.results.first() {
                b.emit(CfgInst::AssignSym {
                    dst: dst.clone(),
                    expr: SymExpr::Var("block_idx".to_string()),
                    uses: Vec::new(),
                });
            }
        }
        "hivm.hir.get_sub_block_idx" => {
            if let Some(dst) = op.results.first() {
                b.emit(CfgInst::AssignSym {
                    dst: dst.clone(),
                    expr: SymExpr::Var("sub_block_idx".to_string()),
                    uses: Vec::new(),
                });
            }
        }
        "arith.addi" | "arith.subi" | "arith.muli" | "arith.divsi" | "arith.divui"
        | "arith.ceildivsi" | "arith.remsi" | "arith.remui" | "arith.andi" | "arith.ori"
        | "arith.shli" | "arith.shrsi" | "arith.shrui" | "arith.xori" | "arith.maxsi"
        | "arith.maxui" | "arith.minsi" | "arith.minui" => {
            if let (Some(dst), true) = (op.results.first(), op.operands.len() >= 2) {
                let ty = op
                    .sig_raw
                    .trim_start_matches('(')
                    .split_once(',')
                    .ok_or_else(|| format!("Malformed {} type signature", op.name))?
                    .0
                    .trim();
                let is_bool_i1 =
                    (op.name == "arith.andi" || op.name == "arith.ori" || op.name == "arith.xori")
                        && ty == "i1";
                if is_bool_i1 {
                    let a_tok = op.operands[0].trim();
                    let b_tok = op.operands[1].trim();
                    let mut uses = Vec::new();
                    if a_tok.starts_with('%') {
                        uses.push(a_tok.to_string());
                    }
                    if b_tok.starts_with('%') && !uses.contains(&b_tok.to_string()) {
                        uses.push(b_tok.to_string());
                    }
                    let ba = BoolExpr::Var(a_tok.to_string());
                    let bb = BoolExpr::Var(b_tok.to_string());
                    let bexpr = match op.name.as_str() {
                        "arith.andi" => BoolExpr::And(Box::new(ba), Box::new(bb)),
                        "arith.ori" => BoolExpr::Or(Box::new(ba), Box::new(bb)),
                        _ => BoolExpr::Xor(Box::new(ba), Box::new(bb)),
                    };
                    b.emit(CfgInst::AssignBool {
                        dst: dst.clone(),
                        expr: bexpr,
                        uses,
                    });
                } else {
                    let mut uses = Vec::new();
                    let ea = b.sym_tok(&op.operands[0], &mut uses);
                    let eb = b.sym_tok(&op.operands[1], &mut uses);
                    let expr = b.integer_binary(&op.name, ty, dst, ea, eb, &uses)?;
                    b.emit(CfgInst::AssignSym {
                        dst: dst.clone(),
                        expr,
                        uses,
                    });
                }
            }
        }
        "arith.cmpi" => {
            if let (Some(dst), true) = (op.results.first(), op.operands.len() == 2) {
                let mut uses = Vec::new();
                let ea = b.sym_tok(&op.operands[0], &mut uses);
                let eb = b.sym_tok(&op.operands[1], &mut uses);
                let pred_id = op
                    .props_raw
                    .split(',')
                    .chain(op.attrs_raw.split(','))
                    .filter_map(|part| part.split_once('='))
                    .find(|(key, _)| key.trim() == "predicate")
                    .and_then(|(_, value)| value.split(':').next()?.trim().parse::<u8>().ok())
                    .ok_or_else(|| format!("Invalid or missing arith.cmpi predicate in {meta}"))?;
                let cop = match pred_id {
                    0 => CmpOp::Eq,
                    1 => CmpOp::Ne,
                    2 | 6 => CmpOp::Lt,
                    3 | 7 => CmpOp::Le,
                    4 | 8 => CmpOp::Gt,
                    5 | 9 => CmpOp::Ge,
                    _ => return Err(format!("Unsupported arith.cmpi predicate {pred_id}")),
                };
                b.bool_ssa_set.insert(dst.clone());
                b.emit(CfgInst::AssignBool {
                    dst: dst.clone(),
                    expr: BoolExpr::Cmp {
                        op: cop,
                        lhs: Box::new(ea),
                        rhs: Box::new(eb),
                    },
                    uses,
                });
            } else {
                return Err(format!("Malformed arith.cmpi in {meta}"));
            }
        }
        "arith.cmpf" => {
            if let Some(dst) = op.results.first() {
                let uses: Vec<String> = op
                    .operands
                    .iter()
                    .filter(|s| s.starts_with('%'))
                    .cloned()
                    .collect();
                let pred_opt = op
                    .props_raw
                    .split(',')
                    .chain(op.attrs_raw.split(','))
                    .filter_map(|part| part.split_once('='))
                    .find(|(key, _)| key.trim() == "predicate")
                    .and_then(|(_, value)| value.split(':').next()?.trim().parse::<u8>().ok())
                    .and_then(|id| match id {
                        0 => Some("false"),
                        1 => Some("oeq"),
                        2 => Some("ogt"),
                        3 => Some("oge"),
                        4 => Some("olt"),
                        5 => Some("ole"),
                        6 => Some("one"),
                        7 => Some("ord"),
                        8 => Some("ueq"),
                        9 => Some("ugt"),
                        10 => Some("uge"),
                        11 => Some("ult"),
                        12 => Some("ule"),
                        13 => Some("une"),
                        14 => Some("uno"),
                        15 => Some("true"),
                        _ => None,
                    });
                let sym_name = match (pred_opt, op.operands.len()) {
                    (Some(pname), 2) => format!(
                        "__f2i_cmpf_{pname}:{}:{}:{dst}",
                        op.operands[0], op.operands[1]
                    ),
                    (None, 3) => format!(
                        "__f2i_cmpf_{}:{}:{}:{dst}",
                        op.operands[0].trim(),
                        op.operands[1].trim(),
                        op.operands[2].trim()
                    ),
                    _ => format!("__f2i_cmpf_{}", dst.trim_start_matches('%')),
                };
                b.bool_ssa_set.insert(dst.clone());
                let fp_sym = SymExpr::Var(sym_name);
                b.emit(CfgInst::AssignBool {
                    dst: dst.clone(),
                    expr: BoolExpr::Cmp {
                        op: CmpOp::Ne,
                        lhs: Box::new(fp_sym),
                        rhs: Box::new(SymExpr::Const(0)),
                    },
                    uses,
                });
            }
        }
        "arith.index_cast" | "arith.index_castui" => {
            if let (Some(dst), Some(src)) = (op.results.first(), op.operands.first()) {
                let mut uses = Vec::new();
                let src_t = src.trim();
                let is_i1 = op.sig_raw.contains("(i1)") || b.bool_ssa_set.contains(src_t);
                let se = if is_i1 {
                    if let Some(&cv) = b.const_env.get(src_t) {
                        SymExpr::Const(if cv != 0 { 1 } else { 0 })
                    } else {
                        if src_t.starts_with('%') {
                            uses.push(src_t.to_string());
                        }
                        let one_v = if op.name == "arith.index_cast" { -1 } else { 1 };
                        SymExpr::Ite {
                            cond: Box::new(BoolExpr::Var(src_t.to_string())),
                            then_val: Box::new(SymExpr::Const(one_v)),
                            else_val: Box::new(SymExpr::Const(0)),
                        }
                    }
                } else {
                    b.sym_tok(src_t, &mut uses)
                };
                if let SymExpr::Const(cv) = se {
                    b.const_env.insert(dst.clone(), cv);
                }
                b.emit(CfgInst::AssignSym {
                    dst: dst.clone(),
                    expr: se,
                    uses,
                });
            }
        }
        "arith.bitcast" => {
            if let (Some(dst), Some(src)) = (op.results.first(), op.operands.first()) {
                let mut uses = Vec::new();
                let src_t = src.trim();
                if src_t.starts_with('%') {
                    uses.push(src_t.to_string());
                }
                let out_fp_ty = if op.sig_raw.ends_with("(f16)") {
                    Some(("F16", 16))
                } else if op.sig_raw.ends_with("(bf16)") {
                    Some(("BF16", 16))
                } else if op.sig_raw.ends_with("(f32)") {
                    Some(("F32", 32))
                } else if op.sig_raw.ends_with("(f64)") {
                    Some(("F64", 64))
                } else {
                    None
                };
                if let Some((fp_ty, width)) = out_fp_ty {
                    let val = if let Some(&cv) = b.const_env.get(src_t) {
                        let ValueExpr::Bits { value, .. } =
                            ValueExpr::integer_literal(&cv.to_string(), width)?
                        else {
                            unreachable!()
                        };
                        if width == 32 {
                            ValueExpr::F32(format!("0x{value:08x}"))
                        } else {
                            ValueExpr::Bits {
                                ty: fp_ty.to_string(),
                                width,
                                value,
                            }
                        }
                    } else {
                        ValueExpr::Var(format!("unresolved_bitcast_{src_t}"))
                    };
                    b.emit(CfgInst::AssignVal {
                        dst: dst.clone(),
                        val,
                        uses,
                    });
                } else {
                    b.emit(CfgInst::AssignSym {
                        dst: dst.clone(),
                        expr: SymExpr::Var(format!(
                            "__bitcast_int_{}",
                            dst.trim_start_matches('%')
                        )),
                        uses,
                    });
                }
            } else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing operand or result in '{}'", op.name),
                });
            }
        }
        "arith.fptosi" | "arith.fptoui" => {
            let uses: Vec<String> = op
                .operands
                .iter()
                .filter(|s| s.starts_with('%'))
                .cloned()
                .collect();
            if let (Some(dst), Some(src), Some(prefix)) = (
                op.results.first(),
                op.operands.first(),
                parse_mlir_f2i_tag(&op.name, &op.sig_raw),
            ) {
                b.emit(CfgInst::AssignSym {
                    dst: dst.clone(),
                    expr: SymExpr::Var(format!("{prefix}:{}:{dst}", src.trim())),
                    uses,
                });
            } else {
                b.emit(CfgInst::OpaqueCompute {
                    dst: op.results.first().cloned(),
                    mnemonic: op.name.clone(),
                    uses,
                });
            }
        }
        "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" | "arith.sitofp"
        | "arith.uitofp" | "arith.extf" | "arith.truncf" | "math.exp" | "math.exp2" => {
            let uses: Vec<String> = op
                .operands
                .iter()
                .filter(|s| s.starts_with('%'))
                .cloned()
                .collect();
            b.emit(CfgInst::OpaqueCompute {
                dst: op.results.first().cloned(),
                mnemonic: op.name.clone(),
                uses,
            });
        }
        "memref.alloc" => {
            if let Some(dst) = op.results.first() {
                let (st_elems, eb, space, dt) = match find_last_memref_type_info(&op.sig_raw) {
                    Some(info) => info,
                    None => {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!("Untyped memref.alloc '{}'", op.sig_raw),
                        });
                        return Ok(());
                    }
                };
                let mut uses = Vec::new();
                let byte_len_e = match st_elems {
                    Some(cnt) => SymExpr::Const(cnt * eb),
                    None => {
                        if let Some(dyn_dim) = op.operands.first() {
                            SymExpr::mul(b.sym_tok(dyn_dim, &mut uses), SymExpr::Const(eb))
                        } else {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!("Unbounded dynamic memref.alloc '{}'", op.sig_raw),
                            });
                            return Ok(());
                        }
                    }
                };
                let off_e = if st_elems.is_some() && !op.operands.is_empty() {
                    b.sym_tok(&op.operands[0], &mut uses)
                } else if let Some(off_c) = extract_attr_int(&meta, "offset")? {
                    SymExpr::Const(off_c)
                } else {
                    SymExpr::Const(0)
                };
                b.mem_env.insert(
                    dst.clone(),
                    MemRefDesc {
                        space: space.clone(),
                        buffer: dst.trim_start_matches('%').to_string(),
                        base_byte_offset: off_e.clone(),
                        byte_offset: off_e,
                        byte_len: byte_len_e,
                        elem_bytes: eb,
                        elem_dtype: dt,
                        row_count: None,
                        row_stride_elems: None,
                    },
                );
            }
        }
        "memref.extract_strided_metadata" => {
            if let (Some(res0), Some(src)) = (op.results.first(), op.operands.first()) {
                if let Some(sv) = b.mem_env.get(src.trim()).cloned() {
                    b.mem_env.insert(
                        res0.clone(),
                        MemRefDesc {
                            space: sv.space,
                            buffer: sv.buffer,
                            base_byte_offset: sv.base_byte_offset.clone(),
                            byte_offset: sv.base_byte_offset.clone(),
                            byte_len: sv.byte_len,
                            elem_bytes: sv.elem_bytes,
                            elem_dtype: sv.elem_dtype,
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                    if let Some(res1) = op.results.get(1) {
                        let rel = SymExpr::sub(sv.byte_offset, sv.base_byte_offset);
                        let elem_off = if sv.elem_bytes > 1 {
                            SymExpr::FloorDiv(Box::new(rel), sv.elem_bytes)
                        } else {
                            rel
                        };
                        b.emit(CfgInst::AssignSym {
                            dst: res1.clone(),
                            expr: elem_off,
                            uses: Vec::new(),
                        });
                    }
                    for r_extra in op.results.iter().skip(2) {
                        b.emit(CfgInst::AssignSym {
                            dst: r_extra.clone(),
                            expr: SymExpr::Const(1),
                            uses: Vec::new(),
                        });
                    }
                }
            }
        }
        "hivm.hir.bitcast" => {
            if let (Some(dst), Some(src)) = (op.results.first(), op.operands.first()) {
                if let Some(mut mv) = b.mem_env.get(src.trim()).cloned() {
                    if let Some((st_elems, eb, _, dt)) = find_last_memref_type_info(&op.sig_raw) {
                        mv.elem_bytes = eb;
                        mv.elem_dtype = dt;
                        if let Some(cnt) = st_elems {
                            mv.byte_len = SymExpr::Const(cnt * eb);
                        }
                    }
                    b.mem_env.insert(dst.clone(), mv);
                }
            }
        }
        "memref_ext.alloc_workspace" | "memref.view" => {
            let Some((dst, src)) = op.results.first().zip(op.operands.first()) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing operand or result in '{}'", op.name),
                });
                return Ok(());
            };
            let Some(base_v) = b.mem_env.get(src.trim()).cloned() else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Unresolved source memref '{}' in '{}'", src, op.name),
                });
                return Ok(());
            };
            let mut uses = Vec::new();
            let off_b = if op.operands.len() >= 2 {
                b.sym_tok(&op.operands[1], &mut uses)
            } else {
                SymExpr::Const(0)
            };
            let (st_elems, eb, _, dt) = match find_last_memref_type_info(&op.sig_raw) {
                Some(info) => info,
                None => (
                    None,
                    base_v.elem_bytes,
                    base_v.space.clone(),
                    base_v.elem_dtype.clone(),
                ),
            };
            let boff = SymExpr::add(base_v.byte_offset, off_b);
            let blen = match st_elems {
                Some(cnt) => match cnt.checked_mul(eb) {
                    Some(total_b) => SymExpr::Const(total_b),
                    None => {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!("Overflowing byte extent in '{}'", op.name),
                        });
                        return Ok(());
                    }
                },
                None => base_v.byte_len,
            };
            b.mem_env.insert(
                dst.clone(),
                MemRefDesc {
                    space: base_v.space,
                    buffer: base_v.buffer,
                    base_byte_offset: boff.clone(),
                    byte_offset: boff,
                    byte_len: blen,
                    elem_bytes: eb,
                    elem_dtype: dt,
                    row_count: None,
                    row_stride_elems: None,
                },
            );
        }
        "memref.subview" | "memref.reinterpret_cast" => {
            if let (Some(dst), Some(src)) = (op.results.first(), op.operands.first()) {
                let base_v = match b.mem_env.get(src).cloned() {
                    Some(m) => m,
                    None => {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!("Unresolved source memref '{}' in '{}'", src, op.name),
                        });
                        return Ok(());
                    }
                };
                let mut uses = Vec::new();
                let elem_off = if op.operands.len() >= 2 {
                    b.sym_tok(&op.operands[1], &mut uses)
                } else {
                    SymExpr::Const(0)
                };
                let (st_elems, eb, _, dt) = match find_last_memref_type_info(&op.sig_raw) {
                    Some(info) => info,
                    None => (
                        None,
                        base_v.elem_bytes,
                        base_v.space.clone(),
                        base_v.elem_dtype.clone(),
                    ),
                };
                let byte_len_e = if op.operands.len() >= 3 {
                    SymExpr::mul(b.sym_tok(&op.operands[2], &mut uses), SymExpr::Const(eb))
                } else if let Some(cnt) = st_elems {
                    SymExpr::Const(cnt * eb)
                } else {
                    base_v.byte_len.clone()
                };
                b.mem_env.insert(
                    dst.clone(),
                    MemRefDesc {
                        space: base_v.space,
                        buffer: base_v.buffer,
                        base_byte_offset: base_v.base_byte_offset,
                        byte_offset: SymExpr::add(
                            base_v.byte_offset,
                            SymExpr::mul(elem_off, SymExpr::Const(eb)),
                        ),
                        byte_len: byte_len_e,
                        elem_bytes: eb,
                        elem_dtype: dt,
                        row_count: None,
                        row_stride_elems: None,
                    },
                );
            }
        }
        "hivm.hir.copy" => {
            if op.operands.len() < 2 {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operands in '{}'", op.name),
                });
                return Ok(());
            }
            let (Some(sv), Some(dv)) = (
                b.mem_env.get(&op.operands[0]).cloned(),
                b.mem_env.get(&op.operands[1]).cloned(),
            ) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in '{}'",
                        op.operands[0], op.operands[1], op.name
                    ),
                });
                return Ok(());
            };
            if sv.space == "gm" || dv.space == "gm" {
                let pipe = if sv.space == "gm" {
                    "PIPE_MTE2"
                } else {
                    "PIPE_MTE3"
                };
                let atag = extract_atomic_op_tag(&meta);
                b.emit_dma_pair(&sv, &dv, pipe, meta.contains("pad_mode"), atag.as_deref());
            } else {
                b.emit_hivm_compute(
                    "hivm.hir.copy",
                    &[op.operands[0].clone()],
                    &op.operands[1],
                    &meta,
                );
            }
        }
        "hivm.hir.load" | "hivm.hir.store" => {
            if op.operands.len() < 2 {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operands in '{}'", op.name),
                });
                return Ok(());
            }
            let is_load = op.name == "hivm.hir.load";
            let padded = meta.contains("pad_mode");
            let atag = extract_atomic_op_tag(&meta);
            let (Some(sv), Some(dv)) = (
                b.mem_env.get(&op.operands[0]).cloned(),
                b.mem_env.get(&op.operands[1]).cloned(),
            ) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in '{}'",
                        op.operands[0], op.operands[1], op.name
                    ),
                });
                return Ok(());
            };
            let pipe = if is_load { "PIPE_MTE2" } else { "PIPE_MTE3" };
            b.emit_dma_pair(&sv, &dv, pipe, padded, atag.as_deref());
        }
        "hivm.hir.set_flag" | "hivm.hir.wait_flag" => {
            let pipes = extract_pipe_tokens(&meta)?;
            if pipes.len() != 2 {
                return Err("Expected two synchronization pipes".into());
            }
            {
                let src_p = pipes[0].clone();
                let dst_p = pipes[1].clone();
                let ev_id = extract_event_id(&meta)?;
                let lag = if meta.contains("lag_stage") { -1 } else { 0 };
                let kind = if op.name == "hivm.hir.set_flag" {
                    SyncKind::Signal
                } else {
                    SyncKind::Wait
                };
                b.op_counter += 1;
                let op_id = b.op_counter;
                b.emit(CfgInst::SyncEvent {
                    op_id,
                    kind,
                    src_unit: src_p.clone(),
                    dst_unit: dst_p.clone(),
                    channel: format!("{}_{}_ev{}", src_p, dst_p, ev_id),
                    slot_index: None,
                    sem_class: "hard_event".to_string(),
                    flag_id: ev_id,
                    mode_id: 0,
                    explicit_lag: lag,
                    inst_guard: BoolExpr::Lit(true),
                    uses: Vec::new(),
                });
            }
        }
        "hivm.hir.sync_block_set" | "hivm.hir.sync_block_wait" => {
            let pipes = extract_pipe_tokens(&meta)?;
            let pipe_v = match pipes.first() {
                Some(p) => p.clone(),
                None => return Err("Missing cross-core execution unit".into()),
            };
            let dst_pipe_v = match pipes.get(1) {
                Some(p) => p.clone(),
                None => pipe_v.clone(),
            };
            let mode_v = match extract_attr_int(&meta, "mode")? {
                Some(v) => v,
                None => {
                    if meta.contains("CUBE") {
                        0
                    } else if meta.contains("VECTOR") {
                        1
                    } else {
                        return Err("Missing cross-core mode".into());
                    }
                }
            };
            let flag_v = extract_attr_int(&meta, "flag")?.ok_or("Missing flag attribute")?;
            let legal_mix_flag = flag_v >= 0
                && flag_v <= b.arch.max_crosscore_flag_id
                && !b.arch.reserved_crosscore_flags.contains(&flag_v);
            let is_sig = op.name == "hivm.hir.sync_block_set";
            if b.is_part_of_mix && b.core_role == CoreRole::Single {
                b.core_role = if mode_v == 0 {
                    CoreRole::MixAic
                } else {
                    CoreRole::MixAiv
                };
            }
            let ev_kind = if b.is_part_of_mix && legal_mix_flag {
                if is_sig {
                    SyncKind::UnresolvedPeerSignal
                } else {
                    SyncKind::UnresolvedPeerWait
                }
            } else if is_sig {
                SyncKind::Signal
            } else {
                SyncKind::Wait
            };
            b.op_counter += 1;
            let op_id = b.op_counter;
            b.emit(CfgInst::SyncEvent {
                op_id,
                kind: ev_kind,
                src_unit: if is_sig {
                    pipe_v
                } else {
                    "CROSSCORE".to_string()
                },
                dst_unit: if is_sig {
                    "CROSSCORE".to_string()
                } else {
                    dst_pipe_v
                },
                channel: format!("cc_m{}_f{}", mode_v, flag_v),
                slot_index: None,
                sem_class: "crosscore_flag".to_string(),
                flag_id: flag_v,
                mode_id: mode_v,
                explicit_lag: 0,
                inst_guard: BoolExpr::Lit(true),
                uses: Vec::new(),
            });
        }
        "scf.for" => {
            if op.operands.len() >= 3 {
                if let Some(reg) = op.regions.first() {
                    let mut uses = Vec::new();
                    let lb_e = b.sym_tok(&op.operands[0], &mut uses);
                    let ub_e = b.sym_tok(&op.operands[1], &mut uses);
                    let st_e = b.sym_tok(&op.operands[2], &mut uses);
                    if matches!(st_e, SymExpr::Const(v) if v <= 0) {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: "Non-positive scf.for step".to_string(),
                        });
                        return Ok(());
                    }
                    let loop_id = b.blocks.len();
                    let iv_name = format!("step_{}", loop_id);
                    let parent_hdr = b.active_loop_stack.last().map(|(h, _)| *h);
                    let hdr_bb = b.new_block("for_hdr");
                    let body_bb = b.new_block("for_body");
                    let exit_bb = b.new_block("for_exit");

                    b.blocks[b.cur_bb].term = Terminator::Jump(hdr_bb);
                    let span = SymExpr::sub(ub_e.clone(), lb_e.clone());
                    let trip = match &st_e {
                        SymExpr::Const(1) => span,
                        SymExpr::Const(st_val) => SymExpr::CeilDiv(Box::new(span), *st_val),
                        other => {
                            let adj =
                                SymExpr::sub(SymExpr::add(span, other.clone()), SymExpr::Const(1));
                            SymExpr::SymDiv(Box::new(adj), Box::new(other.clone()))
                        }
                    };
                    b.blocks[hdr_bb].term = Terminator::Branch {
                        cond_reg: None,
                        cond_expr: BoolExpr::Cmp {
                            op: CmpOp::Lt,
                            lhs: Box::new(SymExpr::Var(iv_name.clone())),
                            rhs: Box::new(trip),
                        },
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    };

                    b.cur_bb = body_bb;
                    if let Some((iv_ssa, iv_ty)) = reg.args.first() {
                        if let Some(bits) = parse_narrow_mlir_int_bits(iv_ty) {
                            b.narrow_int_env.insert(
                                iv_ssa.clone(),
                                (
                                    SymExpr::Var(iv_ssa.clone()),
                                    bits,
                                    format!("mlir:scf.for:{}", iv_ssa),
                                ),
                            );
                        }
                        b.emit(CfgInst::AssignSym {
                            dst: iv_ssa.clone(),
                            expr: SymExpr::add(
                                lb_e.clone(),
                                SymExpr::mul(SymExpr::Var(iv_name.clone()), st_e.clone()),
                            ),
                            uses,
                        });
                    }
                    let start_blk_idx = hdr_bb;
                    b.active_loop_stack.push((hdr_bb, iv_name.clone()));
                    for child in &reg.ops {
                        lower_generic_op(child, line_starts, b)?;
                    }
                    let _ = b.active_loop_stack.pop();
                    let latch_bb = b.cur_bb;
                    b.blocks[latch_bb].term = Terminator::Jump(hdr_bb);

                    let mut body_set = BTreeSet::new();
                    for bid in start_blk_idx..=latch_bb {
                        if bid != exit_bb {
                            body_set.insert(bid);
                        }
                    }
                    b.structured_loops.push(StructuredLoopHint {
                        header: hdr_bb,
                        body_blocks: body_set,
                        iv_var: iv_name,
                        lower_bound: lb_e,
                        upper_bound: ub_e,
                        step: st_e,
                        parent_header: parent_hdr,
                    });
                    b.cur_bb = exit_bb;
                }
            }
        }
        "scf.if" => {
            if let Some(cond_ssa) = op.operands.first() {
                let pred_bb = b.cur_bb;
                let then_bb = b.new_block("if_then");
                let has_else = op.regions.len() >= 2 && !op.regions[1].ops.is_empty();
                let else_bb = if has_else { b.new_block("if_else") } else { 0 };
                let merge_bb = b.new_block("if_merge");
                let actual_else = if has_else { else_bb } else { merge_bb };
                b.blocks[pred_bb].term = Terminator::Branch {
                    cond_reg: Some(cond_ssa.clone()),
                    cond_expr: BoolExpr::Var(cond_ssa.clone()),
                    then_bb,
                    else_bb: actual_else,
                };
                b.cur_bb = then_bb;
                if let Some(r0) = op.regions.first() {
                    for child in &r0.ops {
                        lower_generic_op(child, line_starts, b)?;
                    }
                }
                b.blocks[b.cur_bb].term = Terminator::Jump(merge_bb);
                if has_else {
                    b.cur_bb = else_bb;
                    for child in &op.regions[1].ops {
                        lower_generic_op(child, line_starts, b)?;
                    }
                    b.blocks[b.cur_bb].term = Terminator::Jump(merge_bb);
                }
                b.cur_bb = merge_bb;
            }
        }
        other => {
            if other.starts_with("hivm.hir.v")
                || other.starts_with("hivm.hir.mmad")
                || other.starts_with("hivm.hir.matmul")
                || other.starts_with("hivm.hir.fixpipe")
            {
                if !op.operands.is_empty() {
                    let out_reg = &op.operands[op.operands.len() - 1];
                    let in_regs = &op.operands[..op.operands.len() - 1];
                    b.emit_hivm_compute(other, in_regs, out_reg, &meta);
                }
            } else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Unrecognized generic MLIR operation: {}", other),
                });
            }
        }
    }
    Ok(())
}

fn parse_generic_mlir_to_cfg(
    cleaned: &str,
    lead_offset: usize,
    line_starts: &[usize],
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    let mut parser = GenericParser {
        bytes: cleaned.as_bytes(),
        pos: 0,
        base_offset: lead_offset,
    };
    let root_op = parser.parse_op()?;
    let mut builder = MlirCfgBuilder::new(contract, arch);
    lower_generic_op(&root_op, line_starts, &mut builder)?;
    Ok(builder.finish())
}

enum ScopeFrame {
    Loop {
        hdr_bb: BlockId,
        exit_bb: BlockId,
        start_blk: BlockId,
        iv_name: String,
        lb: SymExpr,
        ub: SymExpr,
        step: SymExpr,
        parent_hdr: Option<BlockId>,
        iter_arg_phis: Vec<String>,
        yield_regs: Vec<String>,
        result_base: Option<String>,
    },
    WhileCond {
        hdr_bb: BlockId,
        body_bb: BlockId,
        exit_bb: BlockId,
        iter_arg_phis: Vec<String>,
        cond_args: Vec<String>,
        result_base: Option<String>,
    },
    WhileBody {
        hdr_bb: BlockId,
        exit_bb: BlockId,
        iter_arg_phis: Vec<String>,
        cond_args: Vec<String>,
        yield_regs: Vec<String>,
        result_base: Option<String>,
    },
    IfThen {
        pred_bb: BlockId,
        cond_ssa: String,
        then_bb: BlockId,
        merge_bb: BlockId,
        result_base: Option<String>,
        yield_regs: Vec<String>,
    },
    IfElse {
        cond_ssa: String,
        merge_bb: BlockId,
        result_base: Option<String>,
        then_yields: Vec<String>,
        yield_regs: Vec<String>,
    },
}

fn is_compiler_diagnostic_line(ln: &str) -> bool {
    ln.starts_with("bisheng:")
        || ln.starts_with("warning:")
        || ln.starts_with("loc(")
        || ln.ends_with("warning generated.")
        || ln.ends_with("warnings generated.")
}

fn line_brace_delta(ln: &str) -> i32 {
    let mut delta = 0i32;
    let mut in_str = false;
    let bytes = ln.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_str {
            if ch == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if ch == b'"' {
                in_str = false;
            }
        } else if ch == b'"' {
            in_str = true;
        } else if ch == b'{' {
            delta += 1;
        } else if ch == b'}' {
            delta -= 1;
        }
        i += 1;
    }
    delta
}

#[derive(Debug, Clone)]
enum MlirLocDef {
    File(SourceLocation),
    Callsite { callee: String, caller: String },
}

fn parse_mlir_inline_file_loc(spec: &str) -> Option<SourceLocation> {
    let inner = spec.trim().strip_prefix("loc(")?.strip_suffix(')')?.trim();
    if !inner.starts_with('"') {
        return None;
    }
    let bytes = inner.as_bytes();
    let mut idx = 1usize;
    let mut path = String::new();
    let mut closed = false;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' && idx + 1 < bytes.len() {
            path.push(bytes[idx + 1] as char);
            idx += 2;
            continue;
        }
        if bytes[idx] == b'"' {
            idx += 1;
            closed = true;
            break;
        }
        path.push(bytes[idx] as char);
        idx += 1;
    }
    if !closed {
        return None;
    }
    let tail = inner[idx..].trim().strip_prefix(':')?;
    let mut parts = tail.split(':');
    let line = parts.next()?.trim().parse::<u32>().ok()?;
    let col_raw = parts.next().and_then(|s| s.trim().parse::<u32>().ok());
    let col = match col_raw {
        Some(0) | None => None,
        Some(c) => Some(c),
    };
    Some(SourceLocation {
        file: path,
        line,
        col,
        origin: "mlir_loc".to_string(),
    })
}

fn collect_mlir_loc_defs(cleaned: &str) -> BTreeMap<String, MlirLocDef> {
    let mut defs = BTreeMap::new();
    for raw in cleaned.lines() {
        let ln = raw.trim();
        if !ln.starts_with("#loc") {
            continue;
        }
        let Some((lhs, rhs)) = ln.split_once('=') else {
            continue;
        };
        let key = lhs.trim().to_string();
        let val = rhs.trim();
        if let Some(fl) = parse_mlir_inline_file_loc(val) {
            defs.insert(key, MlirLocDef::File(fl));
        } else if let Some(cs) = val
            .strip_prefix("loc(callsite(")
            .and_then(|s| s.strip_suffix("))"))
        {
            if let Some((callee, caller)) = cs.split_once(" at ") {
                defs.insert(
                    key,
                    MlirLocDef::Callsite {
                        callee: callee.trim().to_string(),
                        caller: caller.trim().to_string(),
                    },
                );
            }
        }
    }
    defs
}

fn resolve_mlir_loc_ref(
    key: &str,
    defs: &BTreeMap<String, MlirLocDef>,
    depth: usize,
) -> (Option<SourceLocation>, Vec<SourceLocation>) {
    if depth > 8 {
        return (None, Vec::new());
    }
    if let Some(fl) = parse_mlir_inline_file_loc(key) {
        return (Some(fl), Vec::new());
    }
    let clean_k = key
        .trim()
        .strip_prefix("loc(")
        .and_then(|s| s.strip_suffix(')'))
        .map_or(key.trim(), str::trim);
    match defs.get(clean_k) {
        Some(MlirLocDef::File(fl)) => (Some(fl.clone()), Vec::new()),
        Some(MlirLocDef::Callsite { callee, caller }) => {
            let (p, mut chain) = resolve_mlir_loc_ref(callee, defs, depth + 1);
            let (cp, cchain) = resolve_mlir_loc_ref(caller, defs, depth + 1);
            if let Some(caller_loc) = cp {
                chain.push(caller_loc);
            }
            chain.extend(cchain);
            (p, chain)
        }
        None => (None, Vec::new()),
    }
}

fn strip_trailing_mlir_loc<'a>(
    ln: &'a str,
    defs: &BTreeMap<String, MlirLocDef>,
) -> (&'a str, Option<SourceLocation>, Vec<SourceLocation>) {
    if let Some(pos) = ln.rfind(" loc(") {
        let loc_part = ln[pos + 1..].trim();
        if loc_part.ends_with(')') {
            let (src, inl) = resolve_mlir_loc_ref(loc_part, defs, 0);
            return (ln[..pos].trim_end(), src, inl);
        }
    }
    (ln, None, Vec::new())
}

fn extract_pretty_mlir_opcode(ln: &str) -> String {
    let trimmed = ln.trim();
    let rhs = if trimmed.starts_with('%') {
        match trimmed.find('=') {
            Some(eq) => trimmed[eq + 1..].trim_start(),
            None => trimmed,
        }
    } else if let Some(after_brace) = trimmed.strip_prefix('}') {
        let rest = after_brace.trim_start();
        if rest.is_empty() {
            "}"
        } else {
            rest
        }
    } else {
        trimmed
    };
    let end = rhs
        .find(|c: char| c.is_whitespace() || c == '(' || c == '<' || c == '{' || c == '[')
        .map_or(rhs.len(), |v| v);
    rhs[..end].to_string()
}

fn join_pretty_mlir_lines(cleaned: &str, target_kernel: &str) -> (Vec<String>, Vec<IrSiteRecord>) {
    let loc_defs = collect_mlir_loc_defs(cleaned);
    let mut raw_lines: Vec<(String, IrSiteRecord)> = Vec::new();
    for (idx, raw) in cleaned.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || is_compiler_diagnostic_line(trimmed) || trimmed.starts_with("#loc")
        {
            continue;
        }
        let col = raw
            .bytes()
            .position(|b| b != b' ' && b != b'\t')
            .map(|p| p + 1);
        let (clean_stmt, source, inlined_at) = strip_trailing_mlir_loc(trimmed, &loc_defs);
        let site = IrSiteRecord {
            ir_line: idx + 1,
            ir_col: col,
            opcode: extract_pretty_mlir_opcode(clean_stmt),
            source,
            inlined_at,
        };
        raw_lines.push((clean_stmt.to_string(), site));
    }
    let mut merged: Vec<(String, IrSiteRecord)> = Vec::new();
    let mut i = 0usize;
    while i < raw_lines.len() {
        let (ref ln, ref site) = raw_lines[i];
        if ln.starts_with("func.func ") && !ln.ends_with('{') {
            let mut buf = vec![ln.clone()];
            let header_site = site.clone();
            i += 1;
            while i < raw_lines.len() {
                buf.push(raw_lines[i].0.clone());
                if raw_lines[i].0.ends_with('{') {
                    i += 1;
                    break;
                }
                i += 1;
            }
            merged.push((buf.join(" "), header_site));
        } else {
            merged.push((ln.clone(), site.clone()));
            i += 1;
        }
    }

    let mut func_blocks: Vec<(String, bool, Vec<(String, IrSiteRecord)>)> = Vec::new();
    let mut idx = 0usize;
    while idx < merged.len() {
        let ln = &merged[idx].0;
        if let Some((fname, _)) = extract_pretty_func_header(ln) {
            let is_host = ln.contains("#hacc.function_kind<HOST>");
            let mut depth = line_brace_delta(ln);
            let mut blk = vec![merged[idx].clone()];
            idx += 1;
            while idx < merged.len() && depth > 0 {
                depth += line_brace_delta(&merged[idx].0);
                blk.push(merged[idx].clone());
                idx += 1;
            }
            func_blocks.push((fname, is_host, blk));
        } else {
            idx += 1;
        }
    }

    let device_funcs: Vec<&(String, bool, Vec<(String, IrSiteRecord)>)> = func_blocks
        .iter()
        .filter(|(_, is_host, _)| !*is_host)
        .collect();
    let chosen_pairs = if device_funcs.is_empty() {
        merged
    } else if let Some((_, _, chosen)) = device_funcs
        .iter()
        .rev()
        .find(|(fname, _, _)| fname == target_kernel)
    {
        chosen.clone()
    } else {
        match device_funcs.last() {
            Some((_, _, chosen)) => chosen.clone(),
            None => merged,
        }
    };
    chosen_pairs.into_iter().unzip()
}

fn extract_pretty_func_header(ln: &str) -> Option<(String, Vec<(String, String)>)> {
    let fpos = ln.find("func.func ")?;
    let after = &ln[fpos + 10..];
    let at_pos = after.find('@')?;
    let after_at = &after[at_pos + 1..];
    let open_p = after_at.find('(')?;
    let name = after_at[..open_p].trim().to_string();
    let mut depth = 0i32;
    let mut close_p = None;
    for (idx, ch) in after_at[open_p..].char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 {
                close_p = Some(open_p + idx);
                break;
            }
        }
    }
    let end_p = close_p?;
    let arg_blob = &after_at[open_p + 1..end_p];
    let mut args = Vec::new();
    for piece in split_top_level_commas(arg_blob) {
        if let Some(colon) = piece.find(':') {
            args.push((
                piece[..colon].trim().to_string(),
                piece[colon + 1..].trim().to_string(),
            ));
        }
    }
    Some((name, args))
}

fn extract_bracket_list(s: &str, key: &str) -> Option<String> {
    let pos = s.find(key)?;
    let after = &s[pos + key.len()..];
    let open_b = after.find('[')?;
    let rest = &after[open_b + 1..];
    let close_b = rest.find(']')?;
    Some(rest[..close_b].trim().to_string())
}

fn reduction_length(signature: &str) -> Option<i64> {
    let (_, input) = signature.split_once("memref<")?;
    let (shape, _) = input.split([',', '>']).next()?.rsplit_once('x')?;
    let dims: Vec<_> = shape.split('x').collect();
    let axes = extract_bracket_list(signature, "reduce_dims")?;
    let mut used = BTreeSet::new();
    axes.split(',').try_fold(1i64, |n, axis| {
        let index = axis.trim().parse::<usize>().ok()?;
        if !used.insert(index) {
            return None;
        }
        let extent = dims.get(index)?.parse::<i64>().ok().filter(|v| *v > 0)?;
        n.checked_mul(extent)
    })
}

fn extract_positional_brackets(s: &str) -> Vec<Vec<String>> {
    let head = match s.find(':') {
        Some(c) => &s[..c],
        None => s,
    };
    let mut groups = Vec::new();
    let mut cur = head;
    while let Some(ob) = cur.find('[') {
        let rest = &cur[ob + 1..];
        match rest.find(']') {
            Some(cb) => {
                let items: Vec<String> = rest[..cb]
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
                groups.push(items);
                cur = &rest[cb + 1..];
            }
            None => break,
        }
    }
    groups
}

fn extract_ins_outs(ln: &str) -> Option<(Vec<String>, Vec<String>)> {
    let ins_pos = ln.find("ins(")?;
    let after_ins = &ln[ins_pos + 4..];
    let ins_close = after_ins.find(')')?;
    let ins_blob = &after_ins[..ins_close];
    let ins_left = match ins_blob.find(':') {
        Some(c) => &ins_blob[..c],
        None => ins_blob,
    };
    let in_regs: Vec<String> = ins_left
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with('%'))
        .collect();

    let after_ins_full = &after_ins[ins_close + 1..];
    let outs_pos = after_ins_full.find("outs(")?;
    let after_outs = &after_ins_full[outs_pos + 5..];
    let outs_close = after_outs.find(')')?;
    let outs_blob = &after_outs[..outs_close];
    let outs_left = match outs_blob.find(':') {
        Some(c) => &outs_blob[..c],
        None => outs_blob,
    };
    let out_regs: Vec<String> = outs_left
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| s.starts_with('%'))
        .collect();
    if out_regs.is_empty() {
        return None;
    }
    Some((in_regs, out_regs))
}

fn extract_sync_related_args(
    ln: &str,
    const_env: &BTreeMap<String, i64>,
) -> Option<(i64, i64, i64, i64)> {
    let pos = ln.find("sync_related_args(")?;
    let after = &ln[pos + 18..];
    let close_p = after.find(')')?;
    let blob = &after[..close_p];
    let left = match blob.find(':') {
        Some(c) => &blob[..c],
        None => blob,
    };
    let toks: Vec<&str> = left.split(',').map(|s| s.trim()).collect();
    if toks.len() < 4 {
        return None;
    }
    let resolve_one = |t: &str| -> Option<i64> {
        if let Ok(v) = t.parse::<i64>() {
            Some(v)
        } else {
            const_env.get(t).copied()
        }
    };
    Some((
        resolve_one(toks[0])?,
        resolve_one(toks[1])?,
        resolve_one(toks[2])?,
        resolve_one(toks[3])?,
    ))
}

#[derive(logos::Logos, Debug, Clone, PartialEq, Eq)]
#[logos(skip r"[ \t\r\n]+")]
enum AffineTok {
    #[regex(r"[0-9]+", |lex| lex.slice().parse::<i64>().ok())]
    Num(i64),
    #[regex(r"[A-Za-z_][A-Za-z0-9_]*", |lex| lex.slice().to_string())]
    Ident(String),
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("floordiv")]
    FloorDiv,
    #[token("ceildiv")]
    CeilDiv,
    #[token("mod")]
    Mod,
}

fn tokenize_affine_expr(s: &str) -> Result<Vec<AffineTok>, String> {
    use logos::Logos;
    AffineTok::lexer(s)
        .spanned()
        .map(|(token, span)| token.map_err(|()| format!("Invalid affine_map token '{}'", &s[span])))
        .collect()
}

struct AffineParser<'a> {
    toks: &'a [AffineTok],
    pos: usize,
    env: &'a BTreeMap<String, SymExpr>,
}

impl<'a> AffineParser<'a> {
    fn peek(&self) -> Option<&'a AffineTok> {
        self.toks.get(self.pos)
    }

    fn parse_expr(&mut self) -> Result<SymExpr, String> {
        let mut lhs = self.parse_term()?;
        while let Some(tk) = self.peek() {
            match tk {
                AffineTok::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = SymExpr::add(lhs, rhs);
                }
                AffineTok::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = SymExpr::sub(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<SymExpr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tk) = self.peek() {
            match tk {
                AffineTok::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = SymExpr::mul(lhs, rhs);
                }
                AffineTok::FloorDiv => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = match rhs {
                        SymExpr::Const(1) => lhs,
                        SymExpr::Const(d) if d > 0 => SymExpr::FloorDiv(Box::new(lhs), d),
                        other => SymExpr::SymDiv(Box::new(lhs), Box::new(other)),
                    };
                }
                AffineTok::CeilDiv => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = match rhs {
                        SymExpr::Const(1) => lhs,
                        SymExpr::Const(d) if d > 0 => SymExpr::CeilDiv(Box::new(lhs), d),
                        other => {
                            let adj =
                                SymExpr::sub(SymExpr::add(lhs, other.clone()), SymExpr::Const(1));
                            SymExpr::SymDiv(Box::new(adj), Box::new(other))
                        }
                    };
                }
                AffineTok::Mod => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = match rhs {
                        SymExpr::Const(1) => SymExpr::Const(0),
                        SymExpr::Const(d) if d > 0 => SymExpr::Mod(Box::new(lhs), d),
                        other => SymExpr::SymMod(Box::new(lhs), Box::new(other)),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<SymExpr, String> {
        match self.peek() {
            Some(AffineTok::Minus) => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(SymExpr::sub(SymExpr::Const(0), inner))
            }
            Some(AffineTok::LParen) => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                match self.peek() {
                    Some(AffineTok::RParen) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => Err("Unclosed parenthesis in affine_map".to_string()),
                }
            }
            Some(AffineTok::Num(v)) => {
                self.pos += 1;
                Ok(SymExpr::Const(*v))
            }
            Some(AffineTok::Ident(name)) => {
                self.pos += 1;
                match self.env.get(name) {
                    Some(e) => Ok(e.clone()),
                    None => Err(format!("Unbound affine symbol '{}'", name)),
                }
            }
            other => Err(format!("Unexpected affine token: {:?}", other)),
        }
    }
}

fn strip_enclosing_tuple_parens(s: &str) -> &str {
    let t = s.trim();
    if !t.starts_with('(') || !t.ends_with(')') {
        return t;
    }
    let mut depth = 0i32;
    for (idx, ch) in t.char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 && idx + 1 < t.len() {
                return t;
            }
        }
    }
    t[1..t.len() - 1].trim()
}

fn parse_paren_and_bracket_items(s: &str) -> (Vec<String>, Vec<String>) {
    let mut parens = Vec::new();
    let mut brackets = Vec::new();
    if let (Some(op), Some(cp)) = (s.find('('), s.find(')')) {
        if cp >= op {
            for item in s[op + 1..cp].split(',') {
                let it = item.trim();
                if !it.is_empty() {
                    parens.push(it.to_string());
                }
            }
        }
    }
    if let (Some(ob), Some(cb)) = (s.find('['), s.find(']')) {
        if cb >= ob {
            for item in s[ob + 1..cb].split(',') {
                let it = item.trim();
                if !it.is_empty() {
                    brackets.push(it.to_string());
                }
            }
        }
    }
    (parens, brackets)
}

fn eval_affine_rhs(
    rhs: &str,
    b: &MlirCfgBuilder<'_>,
    uses: &mut Vec<String>,
) -> Result<SymExpr, String> {
    let kind = if rhs.starts_with("affine.apply ") {
        "apply"
    } else if rhs.starts_with("affine.min ") {
        "min"
    } else if rhs.starts_with("affine.max ") {
        "max"
    } else {
        return Err(format!("Unsupported affine operation: {}", rhs));
    };
    let map_pos = rhs
        .find("affine_map<")
        .ok_or_else(|| format!("Missing affine_map in '{}'", rhs))?;
    let after_map = &rhs[map_pos + 11..];
    let bytes = after_map.as_bytes();
    let mut close_gt = None;
    for idx in 0..bytes.len() {
        if bytes[idx] == b'>' && (idx == 0 || bytes[idx - 1] != b'-') {
            close_gt = Some(idx);
            break;
        }
    }
    let end_gt = close_gt.ok_or_else(|| format!("Unclosed affine_map in '{}'", rhs))?;
    let map_spec = &after_map[..end_gt];
    let call_tail = match after_map[end_gt + 1..].find(':') {
        Some(c) => after_map[end_gt + 1..end_gt + 1 + c].trim(),
        None => after_map[end_gt + 1..].trim(),
    };

    let arrow_pos = map_spec
        .find("->")
        .ok_or_else(|| format!("Missing '->' in affine_map '{}'", map_spec))?;
    let params_part = map_spec[..arrow_pos].trim();
    let results_part = strip_enclosing_tuple_parens(&map_spec[arrow_pos + 2..]);

    let (d_names, s_names) = parse_paren_and_bracket_items(params_part);
    let (d_toks, s_toks) = parse_paren_and_bracket_items(call_tail);

    let mut env = BTreeMap::new();
    for (idx, dn) in d_names.iter().enumerate() {
        if let Some(dt) = d_toks.get(idx) {
            env.insert(dn.clone(), b.sym_tok(dt, uses));
        }
    }
    for (idx, sn) in s_names.iter().enumerate() {
        if let Some(st) = s_toks.get(idx) {
            env.insert(sn.clone(), b.sym_tok(st, uses));
        }
    }

    let expr_pieces = split_top_level_commas(results_part);
    if expr_pieces.is_empty() {
        return Err(format!("Empty affine_map result in '{}'", rhs));
    }
    let mut evaluated = Vec::with_capacity(expr_pieces.len());
    for piece in &expr_pieces {
        let toks = tokenize_affine_expr(piece)?;
        let mut ap = AffineParser {
            toks: &toks,
            pos: 0,
            env: &env,
        };
        let e = ap.parse_expr()?;
        evaluated.push(e);
    }

    let mut iter = evaluated.into_iter();
    let first = match iter.next() {
        Some(f) => f,
        None => return Err("Empty affine expressions".to_string()),
    };
    if kind == "apply" {
        return Ok(first);
    }
    let mut acc = first;
    for nxt in iter {
        acc = match (&acc, &nxt) {
            (SymExpr::Const(a), SymExpr::Const(c)) => {
                if kind == "min" {
                    SymExpr::Const((*a).min(*c))
                } else {
                    SymExpr::Const((*a).max(*c))
                }
            }
            _ => {
                let cmp_op = if kind == "min" { CmpOp::Le } else { CmpOp::Ge };
                SymExpr::Ite {
                    cond: Box::new(BoolExpr::Cmp {
                        op: cmp_op,
                        lhs: Box::new(acc.clone()),
                        rhs: Box::new(nxt.clone()),
                    }),
                    then_val: Box::new(acc),
                    else_val: Box::new(nxt),
                }
            }
        };
    }
    Ok(acc)
}

#[derive(logos::Logos, PartialEq)]
enum RegionToken {
    #[regex(r"%[a-zA-Z_0-9.$-]+")]
    Register,
    #[regex(r#""([^"\\]|\\.)*""#)]
    Quoted,
    #[regex(r#"[^%"]+"#)]
    Other,
}

fn scope_region_names(lines: &mut [String]) {
    use logos::Logos;
    let mut seen = BTreeSet::new();
    let mut outer = Vec::new();
    let mut aliases = BTreeMap::<String, String>::new();
    for (index, ln) in lines.iter_mut().enumerate() {
        if ln.starts_with('}') {
            if let Some(parent) = outer.pop() {
                aliases = parent;
            }
        }
        let region = ln.ends_with('{') && (ln.contains("scf.") || ln.starts_with('}'));
        let mut entered = false;
        let mut result = String::new();
        for (token, span) in RegionToken::lexer(ln).spanned() {
            let raw = &ln[span.clone()];
            if token == Ok(RegionToken::Register) {
                if region && !entered && ln[..span.start].contains("scf.") {
                    outer.push(aliases.clone());
                    entered = true;
                }
                let rest = ln[span.end..].trim_start();
                let definition = rest.starts_with('=')
                    || rest.strip_prefix(':').is_some_and(|r| {
                        r.trim_start_matches(|c: char| c.is_ascii_digit())
                            .trim_start()
                            .starts_with('=')
                    });
                if definition && !seen.insert(raw.to_owned()) {
                    aliases.insert(raw.to_owned(), format!("{raw}_region_{index}"));
                }
                result.push_str(aliases.get(raw).map_or(raw, String::as_str));
            } else {
                result.push_str(raw)
            }
        }
        if region && !entered {
            outer.push(aliases.clone())
        }
        *ln = result;
    }
}

pub fn parse_mlir_to_cfg(
    text: &str,
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Result<CfgProgram, String> {
    let cleaned = strip_mlir_comments(text);
    let mut line_starts = vec![0usize];
    for (idx, &b_ch) in cleaned.as_bytes().iter().enumerate() {
        if b_ch == b'\n' {
            line_starts.push(idx + 1);
        }
    }
    let trimmed = cleaned.trim_start();
    let lead_offset = cleaned.len() - trimmed.len();
    if trimmed.starts_with("\"builtin.module\"") || trimmed.starts_with("\"func.func\"") {
        return parse_generic_mlir_to_cfg(trimmed, lead_offset, &line_starts, contract, arch);
    }

    let (mut lines, line_sites) = join_pretty_mlir_lines(&cleaned, &contract.kernel_name);
    scope_region_names(&mut lines);
    let mut b = MlirCfgBuilder::new(contract, arch);
    let mut scopes: Vec<ScopeFrame> = Vec::new();
    let mut init_tmp_counter = 0usize;
    let mut in_func = false;

    for (ln, site) in lines.iter().zip(&line_sites) {
        b.set_active_site(Some(site.clone()));
        if ln.starts_with("module") {
            continue;
        }
        if let Some((fname, fargs)) = extract_pretty_func_header(ln) {
            b.kernel_name = fname;
            b.is_part_of_mix = ln.contains("hivm.part_of_mix");
            b.core_role = detect_mlir_core_role(ln, &b.kernel_name, b.is_part_of_mix);
            b.bind_func_arguments(&fargs)?;
            in_func = true;
            continue;
        }
        if !in_func {
            continue;
        }
        if let Some(after_y) = ln.strip_prefix("scf.yield") {
            let y_trim = after_y.trim();
            if !y_trim.is_empty() {
                let y_left = match y_trim.find(':') {
                    Some(c) => y_trim[..c].trim(),
                    None => y_trim,
                };
                match scopes.last_mut() {
                    Some(ScopeFrame::Loop { yield_regs, .. })
                    | Some(ScopeFrame::WhileBody { yield_regs, .. })
                    | Some(ScopeFrame::IfThen { yield_regs, .. })
                    | Some(ScopeFrame::IfElse { yield_regs, .. }) => {
                        *yield_regs = split_top_level_commas(y_left);
                    }
                    _ => {}
                }
            }
            continue;
        }
        if let Some(after_cond) = ln.strip_prefix("scf.condition") {
            let c_trim = after_cond.trim();
            if let (Some(op), Some(cp)) = (c_trim.find('('), c_trim.find(')')) {
                if cp > op {
                    let cond_ssa = c_trim[op + 1..cp].trim().to_string();
                    let rest = c_trim[cp + 1..].trim();
                    let args_left = match rest.find(':') {
                        Some(c) => rest[..c].trim(),
                        None => rest,
                    };
                    let c_args = if args_left.is_empty() {
                        Vec::new()
                    } else {
                        split_top_level_commas(args_left)
                    };
                    if let Some(ScopeFrame::WhileCond {
                        body_bb,
                        exit_bb,
                        cond_args,
                        ..
                    }) = scopes.last_mut()
                    {
                        let cur = b.cur_bb;
                        b.blocks[cur].term = Terminator::Branch {
                            cond_reg: Some(cond_ssa.clone()),
                            cond_expr: BoolExpr::Var(cond_ssa),
                            then_bb: *body_bb,
                            else_bb: *exit_bb,
                        };
                        *cond_args = c_args;
                    }
                }
            }
            continue;
        }
        if ln == "} do {" || ln.starts_with("} do {") {
            if let Some(ScopeFrame::WhileCond {
                hdr_bb,
                body_bb,
                exit_bb,
                iter_arg_phis,
                cond_args,
                result_base,
            }) = scopes.pop()
            {
                b.cur_bb = body_bb;
                scopes.push(ScopeFrame::WhileBody {
                    hdr_bb,
                    exit_bb,
                    iter_arg_phis,
                    cond_args,
                    yield_regs: Vec::new(),
                    result_base,
                });
            }
            continue;
        }
        if ln.starts_with('^') && ln.ends_with(':') {
            if let Some(ScopeFrame::WhileBody { cond_args, .. }) = scopes.last() {
                let c_args_snapshot = cond_args.clone();
                if let (Some(op), Some(cp)) = (ln.find('('), ln.rfind(')')) {
                    if cp > op {
                        for (idx, piece) in
                            split_top_level_commas(&ln[op + 1..cp]).iter().enumerate()
                        {
                            if let Some(colon) = piece.find(':') {
                                let barg = piece[..colon].trim();
                                let bty = piece[colon + 1..].trim();
                                if let Some(src_c) = c_args_snapshot.get(idx) {
                                    let src_clean = src_c.trim();
                                    if barg != src_clean {
                                        if let Some(mv) = b.mem_env.get(src_clean).cloned() {
                                            b.mem_env.insert(barg.to_string(), mv);
                                        } else if matches!(bty, "f16" | "bf16" | "f32" | "f64") {
                                            let uses = if src_clean.starts_with('%') {
                                                vec![src_clean.to_string()]
                                            } else {
                                                Vec::new()
                                            };
                                            b.emit(CfgInst::AssignVal {
                                                dst: barg.to_string(),
                                                val: ValueExpr::Var(src_clean.to_string()),
                                                uses,
                                            });
                                        } else {
                                            let mut uses = Vec::new();
                                            let se = b.sym_tok(src_clean, &mut uses);
                                            b.emit(CfgInst::AssignSym {
                                                dst: barg.to_string(),
                                                expr: se,
                                                uses,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }
        if ln.starts_with("return")
            || ln.starts_with("annotation.mark")
            || ln.starts_with("hivm.hir.set_mask_norm")
            || ln.starts_with("hivm.hir.set_ffts_base_addr")
            || ln.starts_with("hivm.hir.set_ctrl")
            || ln.starts_with("hivm.hir.debug")
            || ln.starts_with("hfusion.print")
            || ln.starts_with("hivm.hir.sync_block_lock")
            || ln.starts_with("hivm.hir.sync_block_unlock")
        {
            continue;
        }

        if ln.starts_with("} else {") {
            if let Some(ScopeFrame::IfThen {
                pred_bb,
                cond_ssa,
                then_bb,
                merge_bb,
                result_base,
                yield_regs,
            }) = scopes.pop()
            {
                let then_end = b.cur_bb;
                b.blocks[then_end].term = Terminator::Jump(merge_bb);
                let else_bb = b.new_block("if_else");
                b.blocks[pred_bb].term = Terminator::Branch {
                    cond_reg: Some(cond_ssa.clone()),
                    cond_expr: BoolExpr::Var(cond_ssa.clone()),
                    then_bb,
                    else_bb,
                };
                b.cur_bb = else_bb;
                scopes.push(ScopeFrame::IfElse {
                    cond_ssa,
                    merge_bb,
                    result_base,
                    then_yields: yield_regs,
                    yield_regs: Vec::new(),
                });
            }
            continue;
        }

        if ln == "}" || ln.starts_with("} {") {
            if let Some(frame) = scopes.pop() {
                match frame {
                    ScopeFrame::Loop {
                        hdr_bb,
                        exit_bb,
                        start_blk,
                        iv_name,
                        lb,
                        ub,
                        step,
                        parent_hdr,
                        iter_arg_phis,
                        yield_regs,
                        result_base,
                    } => {
                        let latch_bb = b.cur_bb;
                        for (p_idx, phi_dst) in iter_arg_phis.iter().enumerate() {
                            if let Some(y_reg) = yield_regs.get(p_idx) {
                                let y_clean = y_reg.trim().to_string();
                                for phi in &mut b.blocks[hdr_bb].phis {
                                    if &phi.dst == phi_dst {
                                        phi.incoming.push((latch_bb, y_clean.clone()));
                                    }
                                }
                            }
                        }
                        b.blocks[latch_bb].term = Terminator::Jump(hdr_bb);
                        let _ = b.active_loop_stack.pop();
                        let mut body_set = BTreeSet::new();
                        for bid in start_blk..=latch_bb {
                            if bid != exit_bb {
                                body_set.insert(bid);
                            }
                        }
                        b.structured_loops.push(StructuredLoopHint {
                            header: hdr_bb,
                            body_blocks: body_set,
                            iv_var: iv_name,
                            lower_bound: lb,
                            upper_bound: ub,
                            step,
                            parent_header: parent_hdr,
                        });
                        b.cur_bb = exit_bb;
                        let trip_for_mem = b
                            .structured_loops
                            .last()
                            .map(|sl| SymExpr::sub(sl.upper_bound.clone(), sl.lower_bound.clone()));
                        if let Some(rb) = result_base {
                            for (r_idx, p_dst) in iter_arg_phis.iter().enumerate() {
                                let init_m = b.mem_env.get(p_dst).cloned();
                                let yield_m = yield_regs
                                    .get(r_idx)
                                    .and_then(|yr| b.mem_env.get(yr.trim()).cloned());
                                let merged_m = match (init_m, yield_m) {
                                    (Some(mut im), Some(ym))
                                        if im.space == ym.space && im.buffer == ym.buffer =>
                                    {
                                        if im.byte_offset != ym.byte_offset {
                                            if let Some(ref te) = trip_for_mem {
                                                im.byte_offset = SymExpr::Ite {
                                                    cond: Box::new(BoolExpr::Cmp {
                                                        op: CmpOp::Le,
                                                        lhs: Box::new(te.clone()),
                                                        rhs: Box::new(SymExpr::Const(0)),
                                                    }),
                                                    then_val: Box::new(im.byte_offset),
                                                    else_val: Box::new(ym.byte_offset),
                                                };
                                            }
                                        }
                                        Some(im)
                                    }
                                    (Some(im), _) => Some(im),
                                    (None, Some(ym)) => Some(ym),
                                    (None, None) => None,
                                };
                                if let Some(mv) = merged_m {
                                    b.mem_env.insert(format!("{}#{}", rb, r_idx), mv.clone());
                                    if iter_arg_phis.len() == 1 {
                                        b.mem_env.insert(rb.clone(), mv);
                                    }
                                }
                            }
                            for (r_idx, p_dst) in iter_arg_phis.iter().enumerate() {
                                let out_i = format!("{}#{}", rb, r_idx);
                                if b.bool_ssa_set.contains(p_dst) {
                                    b.bool_ssa_set.insert(out_i.clone());
                                }
                                b.blocks[exit_bb].phis.push(PhiNode {
                                    dst: out_i,
                                    incoming: vec![(hdr_bb, p_dst.clone())],
                                });
                            }
                            if iter_arg_phis.len() == 1 {
                                let p0 = iter_arg_phis[0].clone();
                                if b.bool_ssa_set.contains(&p0) {
                                    b.bool_ssa_set.insert(rb.clone());
                                }
                                b.blocks[exit_bb].phis.push(PhiNode {
                                    dst: rb,
                                    incoming: vec![(hdr_bb, p0)],
                                });
                            }
                        }
                    }
                    ScopeFrame::WhileBody {
                        hdr_bb,
                        exit_bb,
                        iter_arg_phis,
                        cond_args,
                        yield_regs,
                        result_base,
                    } => {
                        let latch_bb = b.cur_bb;
                        for (p_idx, phi_dst) in iter_arg_phis.iter().enumerate() {
                            if let Some(y_reg) = yield_regs.get(p_idx) {
                                let y_clean = y_reg.trim().to_string();
                                for phi in &mut b.blocks[hdr_bb].phis {
                                    if &phi.dst == phi_dst {
                                        phi.incoming.push((latch_bb, y_clean.clone()));
                                    }
                                }
                            }
                        }
                        b.blocks[latch_bb].term = Terminator::Jump(hdr_bb);
                        let _ = b.active_loop_stack.pop();
                        b.cur_bb = exit_bb;
                        if let Some(rb) = result_base {
                            let out_srcs = if !cond_args.is_empty() {
                                &cond_args
                            } else {
                                &iter_arg_phis
                            };
                            for (r_idx, src_raw) in out_srcs.iter().enumerate() {
                                let src_s = src_raw.trim();
                                let out_i = format!("{}#{}", rb, r_idx);
                                if let Some(mv) = b.mem_env.get(src_s).cloned() {
                                    b.mem_env.insert(out_i.clone(), mv.clone());
                                    if out_srcs.len() == 1 {
                                        b.mem_env.insert(rb.clone(), mv);
                                    }
                                }
                                let sym_w = SymExpr::Var(format!(
                                    "__while_int_{}_{}",
                                    rb.trim_start_matches('%'),
                                    r_idx
                                ));
                                let uses_v = if src_s.starts_with('%') {
                                    vec![src_s.to_string()]
                                } else {
                                    Vec::new()
                                };
                                b.emit(CfgInst::AssignSym {
                                    dst: out_i.clone(),
                                    expr: sym_w.clone(),
                                    uses: Vec::new(),
                                });
                                b.emit(CfgInst::AssignVal {
                                    dst: out_i,
                                    val: ValueExpr::Var(src_s.to_string()),
                                    uses: uses_v.clone(),
                                });
                                if out_srcs.len() == 1 {
                                    b.emit(CfgInst::AssignSym {
                                        dst: rb.clone(),
                                        expr: sym_w,
                                        uses: Vec::new(),
                                    });
                                    b.emit(CfgInst::AssignVal {
                                        dst: rb.clone(),
                                        val: ValueExpr::Var(src_s.to_string()),
                                        uses: uses_v,
                                    });
                                }
                            }
                        }
                    }
                    ScopeFrame::WhileCond { exit_bb, .. } => {
                        let _ = b.active_loop_stack.pop();
                        b.cur_bb = exit_bb;
                    }
                    ScopeFrame::IfThen {
                        cond_ssa,
                        merge_bb,
                        result_base,
                        yield_regs,
                        ..
                    } => {
                        let end_bb = b.cur_bb;
                        b.blocks[end_bb].term = Terminator::Jump(merge_bb);
                        b.cur_bb = merge_bb;
                        if let Some(rb) = result_base {
                            for (r_idx, src_raw) in yield_regs.iter().enumerate() {
                                let src_s = src_raw.trim();
                                let out_i = format!("{}#{}", rb, r_idx);
                                if let Some(mv) = b.mem_env.get(src_s).cloned() {
                                    b.mem_env.insert(out_i.clone(), mv.clone());
                                    if yield_regs.len() == 1 {
                                        b.mem_env.insert(rb.clone(), mv);
                                    }
                                }
                                let mut uses_v = Vec::new();
                                if cond_ssa.starts_with('%') {
                                    uses_v.push(cond_ssa.clone());
                                }
                                let se = b.sym_tok(src_s, &mut uses_v);
                                b.emit(CfgInst::AssignSym {
                                    dst: out_i.clone(),
                                    expr: se.clone(),
                                    uses: uses_v.clone(),
                                });
                                b.emit(CfgInst::AssignVal {
                                    dst: out_i,
                                    val: ValueExpr::Var(src_s.to_string()),
                                    uses: uses_v.clone(),
                                });
                                if yield_regs.len() == 1 {
                                    b.emit(CfgInst::AssignSym {
                                        dst: rb.clone(),
                                        expr: se,
                                        uses: uses_v.clone(),
                                    });
                                    b.emit(CfgInst::AssignVal {
                                        dst: rb.clone(),
                                        val: ValueExpr::Var(src_s.to_string()),
                                        uses: uses_v,
                                    });
                                }
                            }
                        }
                    }
                    ScopeFrame::IfElse {
                        cond_ssa,
                        merge_bb,
                        result_base,
                        then_yields,
                        yield_regs,
                    } => {
                        let end_bb = b.cur_bb;
                        b.blocks[end_bb].term = Terminator::Jump(merge_bb);
                        b.cur_bb = merge_bb;
                        if let Some(rb) = result_base {
                            let n_out = then_yields.len().max(yield_regs.len());
                            for r_idx in 0..n_out {
                                let t_src = then_yields.get(r_idx).map_or("", |s| s.trim());
                                let e_src = yield_regs.get(r_idx).map_or("", |s| s.trim());
                                let out_i = format!("{}#{}", rb, r_idx);
                                let chosen_mem = b
                                    .mem_env
                                    .get(t_src)
                                    .cloned()
                                    .or_else(|| b.mem_env.get(e_src).cloned());
                                if let Some(mv) = chosen_mem {
                                    b.mem_env.insert(out_i.clone(), mv.clone());
                                    if n_out == 1 {
                                        b.mem_env.insert(rb.clone(), mv);
                                    }
                                } else {
                                    let mut uses_v = Vec::new();
                                    if cond_ssa.starts_with('%') {
                                        uses_v.push(cond_ssa.clone());
                                    }
                                    let t_sym = if t_src.is_empty() {
                                        SymExpr::Const(0)
                                    } else {
                                        b.sym_tok(t_src, &mut uses_v)
                                    };
                                    let e_sym = if e_src.is_empty() {
                                        t_sym.clone()
                                    } else {
                                        b.sym_tok(e_src, &mut uses_v)
                                    };
                                    let ite_e = SymExpr::Ite {
                                        cond: Box::new(BoolExpr::Var(cond_ssa.clone())),
                                        then_val: Box::new(t_sym),
                                        else_val: Box::new(e_sym),
                                    };
                                    let val_src = if !t_src.is_empty() { t_src } else { e_src };
                                    b.emit(CfgInst::AssignSym {
                                        dst: out_i.clone(),
                                        expr: ite_e.clone(),
                                        uses: uses_v.clone(),
                                    });
                                    b.emit(CfgInst::AssignVal {
                                        dst: out_i,
                                        val: ValueExpr::Var(val_src.to_string()),
                                        uses: uses_v.clone(),
                                    });
                                    if n_out == 1 {
                                        b.emit(CfgInst::AssignSym {
                                            dst: rb.clone(),
                                            expr: ite_e,
                                            uses: uses_v.clone(),
                                        });
                                        b.emit(CfgInst::AssignVal {
                                            dst: rb.clone(),
                                            val: ValueExpr::Var(val_src.to_string()),
                                            uses: uses_v,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                in_func = false;
            }
            continue;
        }

        if let Some(while_pos) = ln.find("scf.while") {
            if ln.ends_with('{') {
                let prefix_res = ln[..while_pos].trim();
                let result_base = if let Some(eq_l) = prefix_res.find('=') {
                    let raw_lhs = prefix_res[..eq_l].trim();
                    let base_name = raw_lhs.split(':').next().map_or("", |v| v.trim());
                    if base_name.starts_with('%') {
                        Some(base_name.to_string())
                    } else {
                        None
                    }
                } else {
                    None
                };
                let after_w = ln[while_pos + 9..].trim_end_matches('{').trim();
                let mut iter_pairs: Vec<(String, String)> = Vec::new();
                if let Some(op) = after_w.find('(') {
                    let rest_p = &after_w[op + 1..];
                    let mut p_depth = 1i32;
                    let mut p_end = None;
                    for (c_idx, ch) in rest_p.char_indices() {
                        if ch == '(' {
                            p_depth += 1;
                        } else if ch == ')' {
                            p_depth -= 1;
                            if p_depth == 0 {
                                p_end = Some(c_idx);
                                break;
                            }
                        }
                    }
                    if let Some(end_idx) = p_end {
                        for piece in split_top_level_commas(&rest_p[..end_idx]) {
                            if let Some(peq) = piece.find('=') {
                                let p_dst = piece[..peq].trim().to_string();
                                let p_init = piece[peq + 1..].trim().to_string();
                                iter_pairs.push((p_dst, p_init));
                            }
                        }
                    }
                }
                let pre_bb = b.cur_bb;
                let mut resolved_iter_phis = Vec::new();
                let mut hdr_phis = Vec::new();
                for (p_dst, p_init) in iter_pairs {
                    let init_reg = if p_init.starts_with('%') {
                        p_init
                    } else {
                        init_tmp_counter += 1;
                        let tmp_r = format!("%__while_init_{}", init_tmp_counter);
                        let mut i_uses = Vec::new();
                        let ie = b.sym_tok(&p_init, &mut i_uses);
                        b.emit(CfgInst::AssignSym {
                            dst: tmp_r.clone(),
                            expr: ie,
                            uses: i_uses,
                        });
                        tmp_r
                    };
                    if let Some(mv) = b.mem_env.get(&init_reg).cloned() {
                        b.mem_env.insert(p_dst.clone(), mv);
                    }
                    resolved_iter_phis.push(p_dst.clone());
                    hdr_phis.push(PhiNode {
                        dst: p_dst,
                        incoming: vec![(pre_bb, init_reg)],
                    });
                }
                let loop_id = b.blocks.len();
                let iv_name = format!("step_{}", loop_id);
                let hdr_bb = b.new_block("while_hdr");
                let body_bb = b.new_block("while_body");
                let exit_bb = b.new_block("while_exit");
                b.blocks[hdr_bb].phis = hdr_phis;
                b.blocks[pre_bb].term = Terminator::Jump(hdr_bb);
                b.cur_bb = hdr_bb;
                b.active_loop_stack.push((hdr_bb, iv_name));
                scopes.push(ScopeFrame::WhileCond {
                    hdr_bb,
                    body_bb,
                    exit_bb,
                    iter_arg_phis: resolved_iter_phis,
                    cond_args: Vec::new(),
                    result_base,
                });
                continue;
            }
        }

        if let Some(for_pos) = ln.find("scf.for ") {
            let prefix_res = ln[..for_pos].trim();
            let result_base = if let Some(eq_l) = prefix_res.find('=') {
                let raw_lhs = prefix_res[..eq_l].trim();
                let base_name = raw_lhs.split(':').next().map_or("", |v| v.trim());
                if base_name.starts_with('%') {
                    Some(base_name.to_string())
                } else {
                    None
                }
            } else {
                None
            };
            let after_for = ln[for_pos + 8..].trim_end_matches('{').trim();
            if let (Some(eq_p), Some(to_p), Some(st_p)) = (
                after_for.find('='),
                after_for.find(" to "),
                after_for.find(" step "),
            ) {
                let iv_ssa = after_for[..eq_p].trim().to_string();
                let lb_tok = after_for[eq_p + 1..to_p].trim();
                let ub_tok = after_for[to_p + 4..st_p].trim();
                let rest_step = after_for[st_p + 6..].trim();
                let st_tok = rest_step
                    .split(|c: char| c.is_ascii_whitespace() || c == ':')
                    .next()
                    .map_or("", |v| v)
                    .trim();
                if st_tok.is_empty() {
                    b.emit(CfgInst::UnsupportedEffect {
                        reason: format!("Missing scf.for step token in '{}'", ln),
                    });
                    continue;
                }

                let mut uses = Vec::new();
                let lb_e = b.sym_tok(lb_tok, &mut uses);
                let ub_e = b.sym_tok(ub_tok, &mut uses);
                let st_e = b.sym_tok(st_tok, &mut uses);
                if matches!(st_e, SymExpr::Const(v) if v <= 0) {
                    b.emit(CfgInst::UnsupportedEffect {
                        reason: format!("Non-positive scf.for step in '{}'", ln),
                    });
                    continue;
                }

                let mut iter_pairs: Vec<(String, String)> = Vec::new();
                if let Some(ia_pos) = after_for.find("iter_args(") {
                    let ia_after = &after_for[ia_pos + 10..];
                    let mut p_depth = 1i32;
                    let mut ia_end = None;
                    for (c_idx, ch) in ia_after.char_indices() {
                        if ch == '(' {
                            p_depth += 1;
                        } else if ch == ')' {
                            p_depth -= 1;
                            if p_depth == 0 {
                                ia_end = Some(c_idx);
                                break;
                            }
                        }
                    }
                    if let Some(end_idx) = ia_end {
                        for piece in split_top_level_commas(&ia_after[..end_idx]) {
                            if let Some(peq) = piece.find('=') {
                                let p_dst = piece[..peq].trim().to_string();
                                let p_init = piece[peq + 1..].trim().to_string();
                                iter_pairs.push((p_dst, p_init));
                            }
                        }
                    }
                }

                let pre_bb = b.cur_bb;
                let mut resolved_iter_phis = Vec::new();
                let mut hdr_phis = Vec::new();
                for (p_dst, p_init) in iter_pairs {
                    let init_reg = if p_init.starts_with('%') {
                        p_init
                    } else {
                        init_tmp_counter += 1;
                        let tmp_r = format!("%__for_init_{}", init_tmp_counter);
                        let mut i_uses = Vec::new();
                        let ie = b.sym_tok(&p_init, &mut i_uses);
                        b.emit(CfgInst::AssignSym {
                            dst: tmp_r.clone(),
                            expr: ie,
                            uses: i_uses,
                        });
                        tmp_r
                    };
                    if let Some(mv) = b.mem_env.get(&init_reg).cloned() {
                        b.mem_env.insert(p_dst.clone(), mv);
                    }
                    resolved_iter_phis.push(p_dst.clone());
                    hdr_phis.push(PhiNode {
                        dst: p_dst,
                        incoming: vec![(pre_bb, init_reg)],
                    });
                }

                let loop_id = b.blocks.len();
                let iv_name = format!("step_{}", loop_id);
                let parent_hdr = b.active_loop_stack.last().map(|(h, _)| *h);
                let hdr_bb = b.new_block("for_hdr");
                let body_bb = b.new_block("for_body");
                let exit_bb = b.new_block("for_exit");

                b.blocks[hdr_bb].phis = hdr_phis;
                b.blocks[pre_bb].term = Terminator::Jump(hdr_bb);
                let span = SymExpr::sub(ub_e.clone(), lb_e.clone());
                let trip = match &st_e {
                    SymExpr::Const(1) => span,
                    SymExpr::Const(st_val) => SymExpr::CeilDiv(Box::new(span), *st_val),
                    other => {
                        let adj =
                            SymExpr::sub(SymExpr::add(span, other.clone()), SymExpr::Const(1));
                        SymExpr::SymDiv(Box::new(adj), Box::new(other.clone()))
                    }
                };
                b.blocks[hdr_bb].term = Terminator::Branch {
                    cond_reg: None,
                    cond_expr: BoolExpr::Cmp {
                        op: CmpOp::Lt,
                        lhs: Box::new(SymExpr::Var(iv_name.clone())),
                        rhs: Box::new(trip),
                    },
                    then_bb: body_bb,
                    else_bb: exit_bb,
                };
                b.cur_bb = body_bb;
                if let Some((_, ty_tail)) = rest_step.rsplit_once(':') {
                    if !ty_tail.contains(')') {
                        if let Some(bits) = parse_narrow_mlir_int_bits(ty_tail) {
                            b.narrow_int_env.insert(
                                iv_ssa.clone(),
                                (
                                    SymExpr::Var(iv_ssa.clone()),
                                    bits,
                                    format!("mlir:scf.for:{}", iv_ssa),
                                ),
                            );
                        }
                    }
                }
                b.emit(CfgInst::AssignSym {
                    dst: iv_ssa,
                    expr: SymExpr::add(
                        lb_e.clone(),
                        SymExpr::mul(SymExpr::Var(iv_name.clone()), st_e.clone()),
                    ),
                    uses,
                });
                b.active_loop_stack.push((hdr_bb, iv_name.clone()));
                scopes.push(ScopeFrame::Loop {
                    hdr_bb,
                    exit_bb,
                    start_blk: hdr_bb,
                    iv_name,
                    lb: lb_e,
                    ub: ub_e,
                    step: st_e,
                    parent_hdr,
                    iter_arg_phis: resolved_iter_phis,
                    yield_regs: Vec::new(),
                    result_base,
                });
                continue;
            }
            b.emit(CfgInst::UnsupportedEffect {
                reason: format!("Malformed scf.for: {}", ln),
            });
            continue;
        }

        if let Some(if_pos) = ln.find("scf.if ") {
            let prefix_res = ln[..if_pos].trim();
            let result_base = if let Some(eq_l) = prefix_res.find('=') {
                let raw_lhs = prefix_res[..eq_l].trim();
                let base_name = raw_lhs.split(':').next().map_or("", |v| v.trim());
                if base_name.starts_with('%') {
                    Some(base_name.to_string())
                } else {
                    None
                }
            } else {
                None
            };
            let after_if = ln[if_pos + 7..].trim();
            let cond_ssa = after_if
                .split(|c: char| c.is_ascii_whitespace() || c == '{')
                .next()
                .map_or("", |v| v)
                .to_string();
            let pred_bb = b.cur_bb;
            let then_bb = b.new_block("if_then");
            let merge_bb = b.new_block("if_merge");
            b.blocks[pred_bb].term = Terminator::Branch {
                cond_reg: Some(cond_ssa.clone()),
                cond_expr: BoolExpr::Var(cond_ssa.clone()),
                then_bb,
                else_bb: merge_bb,
            };
            b.cur_bb = then_bb;
            scopes.push(ScopeFrame::IfThen {
                pred_bb,
                cond_ssa,
                then_bb,
                merge_bb,
                result_base,
                yield_regs: Vec::new(),
            });
            continue;
        }

        if !ln.starts_with("hivm.hir.") {
            if let Some(eq_pos) = ln.find('=') {
                let lhs = ln[..eq_pos].trim().to_string();
                let rhs = ln[eq_pos + 1..].trim();

                if let Some(after_esm) = rhs.strip_prefix("memref.extract_strided_metadata ") {
                    let src_ssa = after_esm
                        .split(|c: char| c.is_ascii_whitespace() || c == ':')
                        .next()
                        .map_or("", |v| v);
                    let res_list: Vec<&str> = lhs
                        .split(',')
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if let (Some(&res0), Some(sv)) =
                        (res_list.first(), b.mem_env.get(src_ssa).cloned())
                    {
                        b.mem_env.insert(
                            res0.to_string(),
                            MemRefDesc {
                                space: sv.space,
                                buffer: sv.buffer,
                                base_byte_offset: sv.base_byte_offset.clone(),
                                byte_offset: sv.base_byte_offset.clone(),
                                byte_len: sv.byte_len,
                                elem_bytes: sv.elem_bytes,
                                elem_dtype: sv.elem_dtype,
                                row_count: None,
                                row_stride_elems: None,
                            },
                        );
                        if let Some(&res1) = res_list.get(1) {
                            let rel = SymExpr::sub(sv.byte_offset, sv.base_byte_offset);
                            let elem_off = if sv.elem_bytes > 1 {
                                SymExpr::FloorDiv(Box::new(rel), sv.elem_bytes)
                            } else {
                                rel
                            };
                            if let SymExpr::Const(cv) = elem_off {
                                b.const_env.insert(res1.to_string(), cv);
                            }
                            b.emit(CfgInst::AssignSym {
                                dst: res1.to_string(),
                                expr: elem_off,
                                uses: Vec::new(),
                            });
                        }
                        for &r_extra in res_list.iter().skip(2) {
                            b.emit(CfgInst::AssignSym {
                                dst: r_extra.to_string(),
                                expr: SymExpr::Const(1),
                                uses: Vec::new(),
                            });
                        }
                    } else {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!(
                                "Unresolved source memref '{}' in extract_strided_metadata",
                                src_ssa
                            ),
                        });
                    }
                    continue;
                }

                if let Some(after_mul_ext) = rhs.strip_prefix("arith.mulsi_extended ") {
                    let left_no_ty = match after_mul_ext.find(':') {
                        Some(c) => after_mul_ext[..c].trim(),
                        None => after_mul_ext,
                    };
                    let parts = split_top_level_commas(left_no_ty);
                    let res_list: Vec<&str> = lhs
                        .split(',')
                        .map(|s| s.trim())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if parts.len() >= 2 && res_list.len() >= 2 {
                        let mut uses = Vec::new();
                        let ea = b.sym_tok(&parts[0], &mut uses);
                        let eb = b.sym_tok(&parts[1], &mut uses);
                        let prod = SymExpr::mul(ea, eb);
                        b.emit(CfgInst::AssignSym {
                            dst: res_list[0].to_string(),
                            expr: prod.clone(),
                            uses: uses.clone(),
                        });
                        b.emit(CfgInst::AssignSym {
                            dst: res_list[1].to_string(),
                            expr: SymExpr::FloorDiv(Box::new(prod), 1_i64 << 32),
                            uses,
                        });
                    }
                    continue;
                }

                if let Some(after_c) = rhs.strip_prefix("arith.constant ") {
                    let val_tok = after_c
                        .split_whitespace()
                        .next()
                        .ok_or("Missing constant")?
                        .trim_end_matches(':');
                    if val_tok == "true" || val_tok == "false" {
                        let iv = if val_tok == "true" { 1 } else { 0 };
                        b.const_env.insert(lhs.clone(), iv);
                        b.bool_ssa_set.insert(lhs.clone());
                        b.emit(CfgInst::AssignBool {
                            dst: lhs.clone(),
                            expr: BoolExpr::Lit(iv != 0),
                            uses: Vec::new(),
                        });
                        b.emit(CfgInst::AssignSym {
                            dst: lhs,
                            expr: SymExpr::Const(iv),
                            uses: Vec::new(),
                        });
                    } else if let Ok(iv) = val_tok.parse::<i64>() {
                        if let Some(width) = after_c
                            .rsplit_once(':')
                            .and_then(|(_, ty)| ty.trim().strip_prefix('i'))
                            .and_then(|w| w.parse::<u32>().ok())
                        {
                            b.emit(CfgInst::AssignVal {
                                dst: lhs.clone(),
                                val: ValueExpr::integer_literal(val_tok, width)?,
                                uses: Vec::new(),
                            });
                        }
                        b.const_env.insert(lhs.clone(), iv);
                        b.emit(CfgInst::AssignSym {
                            dst: lhs,
                            expr: SymExpr::Const(iv),
                            uses: Vec::new(),
                        });
                    } else {
                        if val_tok.parse::<f64>().is_err()
                            && !val_tok
                                .strip_prefix("0x")
                                .is_some_and(|h| u64::from_str_radix(h, 16).is_ok())
                        {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!("Invalid constant {val_tok}"),
                            });
                            continue;
                        }
                        b.fp_const_env.insert(lhs.clone(), val_tok.to_string());
                        b.emit(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::F32(val_tok.to_string()),
                            uses: Vec::new(),
                        });
                    }
                    continue;
                }

                if rhs.starts_with("tt.get_program_id") || rhs.starts_with("hivm.hir.get_block_idx")
                {
                    b.emit(CfgInst::AssignSym {
                        dst: lhs,
                        expr: SymExpr::Var("block_idx".to_string()),
                        uses: Vec::new(),
                    });
                    continue;
                }

                if rhs.starts_with("hivm.hir.get_sub_block_idx") {
                    b.emit(CfgInst::AssignSym {
                        dst: lhs,
                        expr: SymExpr::Var("sub_block_idx".to_string()),
                        uses: Vec::new(),
                    });
                    continue;
                }

                if rhs.starts_with("hivm.hir.create_sync_block_lock") {
                    continue;
                }

                if let Some(after_hbc) = rhs.strip_prefix("hivm.hir.bitcast ") {
                    let src_ssa = after_hbc
                        .split(|c: char| c.is_ascii_whitespace() || c == ':')
                        .next()
                        .map_or("", |v| v);
                    let Some(mut mv) = b.mem_env.get(src_ssa).cloned() else {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!(
                                "Unresolved source memref '{}' in hivm.hir.bitcast '{}'",
                                src_ssa, ln
                            ),
                        });
                        continue;
                    };
                    if let Some((st_elems, eb, _, dt)) = find_last_memref_type_info(rhs) {
                        mv.elem_bytes = eb;
                        mv.elem_dtype = dt;
                        if let Some(cnt) = st_elems {
                            let Some(total_b) = cnt.checked_mul(eb) else {
                                b.emit(CfgInst::UnsupportedEffect {
                                    reason: format!(
                                        "Overflowing byte extent in hivm.hir.bitcast '{}'",
                                        ln
                                    ),
                                });
                                continue;
                            };
                            mv.byte_len = SymExpr::Const(total_b);
                        }
                    }
                    b.mem_env.insert(lhs, mv);
                    continue;
                }

                if rhs.starts_with("memref_ext.alloc_workspace") {
                    let src_ssa = if let Some(fpos) = rhs.find("from ") {
                        rhs[fpos + 5..]
                            .split(|c: char| c.is_ascii_whitespace() || c == ':')
                            .next()
                            .map_or("", |v| v)
                    } else {
                        ""
                    };
                    let Some(base_v) = b.mem_env.get(src_ssa).cloned() else {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!(
                                "Unresolved workspace memref '{}' in '{}'",
                                src_ssa, ln
                            ),
                        });
                        continue;
                    };
                    let mut uses = Vec::new();
                    let off_b = match extract_bracket_list(rhs, "offset") {
                        Some(olist) => {
                            let first_o = olist.split(',').next().map_or("0", |v| v).trim();
                            b.sym_tok(first_o, &mut uses)
                        }
                        None => SymExpr::Const(0),
                    };
                    let (st_elems, eb, sp, dt) = match find_last_memref_type_info(rhs) {
                        Some(info) => info,
                        None => (
                            None,
                            base_v.elem_bytes,
                            base_v.space.clone(),
                            base_v.elem_dtype.clone(),
                        ),
                    };
                    let boff = SymExpr::add(base_v.byte_offset, off_b);
                    let blen = match st_elems {
                        Some(cnt) => match cnt.checked_mul(eb) {
                            Some(total_b) => SymExpr::Const(total_b),
                            None => {
                                b.emit(CfgInst::UnsupportedEffect {
                                    reason: format!(
                                        "Overflowing byte extent in alloc_workspace '{}'",
                                        ln
                                    ),
                                });
                                continue;
                            }
                        },
                        None => base_v.byte_len,
                    };
                    b.mem_env.insert(
                        lhs,
                        MemRefDesc {
                            space: sp,
                            buffer: base_v.buffer,
                            base_byte_offset: boff.clone(),
                            byte_offset: boff,
                            byte_len: blen,
                            elem_bytes: eb,
                            elem_dtype: dt,
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                    continue;
                }

                if let Some(after_mv) = rhs.strip_prefix("memref.view ") {
                    let src_ssa = after_mv
                        .split(|c: char| c.is_ascii_whitespace() || c == '[' || c == ':')
                        .next()
                        .map_or("", |v| v);
                    let Some(base_v) = b.mem_env.get(src_ssa).cloned() else {
                        b.emit(CfgInst::UnsupportedEffect {
                            reason: format!(
                                "Unresolved source memref '{}' in memref.view '{}'",
                                src_ssa, ln
                            ),
                        });
                        continue;
                    };
                    let mut uses = Vec::new();
                    let groups = extract_positional_brackets(rhs);
                    let shift_b = match groups.first().and_then(|g| g.first()) {
                        Some(tok) => b.sym_tok(tok, &mut uses),
                        None => SymExpr::Const(0),
                    };
                    let (st_elems, eb, sp, dt) = match find_last_memref_type_info(rhs) {
                        Some(info) => info,
                        None => (
                            None,
                            base_v.elem_bytes,
                            base_v.space.clone(),
                            base_v.elem_dtype.clone(),
                        ),
                    };
                    let boff = SymExpr::add(base_v.byte_offset, shift_b);
                    let blen = match st_elems {
                        Some(cnt) => match cnt.checked_mul(eb) {
                            Some(total_b) => SymExpr::Const(total_b),
                            None => {
                                b.emit(CfgInst::UnsupportedEffect {
                                    reason: format!(
                                        "Overflowing byte extent in memref.view '{}'",
                                        ln
                                    ),
                                });
                                continue;
                            }
                        },
                        None => base_v.byte_len,
                    };
                    b.mem_env.insert(
                        lhs,
                        MemRefDesc {
                            space: sp,
                            buffer: base_v.buffer,
                            base_byte_offset: boff.clone(),
                            byte_offset: boff,
                            byte_len: blen,
                            elem_bytes: eb,
                            elem_dtype: dt,
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                    continue;
                }

                if let Some(after_pc) = rhs.strip_prefix("hivm.hir.pointer_cast") {
                    let mut uses = Vec::new();
                    let (byte_len_e, eb, space, dt) = match find_last_memref_type_info(rhs) {
                        Some((Some(cnt), eb, sp, dt)) => match cnt.checked_mul(eb) {
                            Some(total_b) => (SymExpr::Const(total_b), eb, sp, dt),
                            None => {
                                b.emit(CfgInst::UnsupportedEffect {
                                    reason: format!(
                                        "Overflowing static byte extent in pointer_cast '{}'",
                                        ln
                                    ),
                                });
                                continue;
                            }
                        },
                        Some((None, eb, sp, dt)) => {
                            let bgrps = extract_positional_brackets(after_pc);
                            let Some(sz_tok) = bgrps.first().and_then(|g| g.first()) else {
                                b.emit(CfgInst::UnsupportedEffect {
                                    reason: format!(
                                        "Untyped or unbounded pointer_cast in '{}'",
                                        ln
                                    ),
                                });
                                continue;
                            };
                            let sz_e = b.sym_tok(sz_tok, &mut uses);
                            (SymExpr::mul(sz_e, SymExpr::Const(eb)), eb, sp, dt)
                        }
                        None => {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!("Untyped or unbounded pointer_cast in '{}'", ln),
                            });
                            continue;
                        }
                    };
                    let off_e =
                        if let (Some(op), Some(cp)) = (after_pc.find('('), after_pc.find(')')) {
                            if cp > op {
                                let inner_tok = after_pc[op + 1..cp]
                                    .split(',')
                                    .next()
                                    .map_or("0", |v| v)
                                    .trim();
                                b.sym_tok(inner_tok, &mut uses)
                            } else {
                                SymExpr::Const(0)
                            }
                        } else {
                            SymExpr::Const(0)
                        };
                    let buf_name = if space == "gm" {
                        "__raw_gm_ptr".to_string()
                    } else {
                        format!("__sram_{}", space)
                    };
                    b.mem_env.insert(
                        lhs,
                        MemRefDesc {
                            space: space.clone(),
                            buffer: buf_name,
                            base_byte_offset: off_e.clone(),
                            byte_offset: off_e,
                            byte_len: byte_len_e,
                            elem_bytes: eb,
                            elem_dtype: dt,
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                    continue;
                }

                if rhs.starts_with("affine.apply ")
                    || rhs.starts_with("affine.min ")
                    || rhs.starts_with("affine.max ")
                {
                    let mut uses = Vec::new();
                    match eval_affine_rhs(rhs, &b, &mut uses) {
                        Ok(expr) => {
                            if let SymExpr::Const(cv) = expr {
                                b.const_env.insert(lhs.clone(), cv);
                            }
                            b.emit(CfgInst::AssignSym {
                                dst: lhs,
                                expr,
                                uses,
                            });
                        }
                        Err(reason) => {
                            b.emit(CfgInst::UnsupportedEffect { reason });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("arith.index_cast ") || rhs.starts_with("arith.index_castui ") {
                    let is_unsigned_ic = rhs.starts_with("arith.index_castui ");
                    let after_ic = if is_unsigned_ic {
                        rhs.strip_prefix("arith.index_castui ").map_or("", |v| v)
                    } else {
                        rhs.strip_prefix("arith.index_cast ").map_or("", |v| v)
                    };
                    let src_t = after_ic
                        .split(|c: char| c.is_ascii_whitespace() || c == ':')
                        .next()
                        .map_or("", |v| v);
                    let mut uses = Vec::new();
                    let is_i1_src = after_ic.contains("i1 to ") || b.bool_ssa_set.contains(src_t);
                    let se = if is_i1_src {
                        if let Some(&cv) = b.const_env.get(src_t) {
                            let one_v = if is_unsigned_ic { 1 } else { -1 };
                            SymExpr::Const(if cv != 0 { one_v } else { 0 })
                        } else {
                            if src_t.starts_with('%') {
                                uses.push(src_t.to_string());
                            }
                            let one_v = if is_unsigned_ic { 1 } else { -1 };
                            SymExpr::Ite {
                                cond: Box::new(BoolExpr::Var(src_t.to_string())),
                                then_val: Box::new(SymExpr::Const(one_v)),
                                else_val: Box::new(SymExpr::Const(0)),
                            }
                        }
                    } else {
                        b.sym_tok(src_t, &mut uses)
                    };
                    if !is_i1_src
                        && (after_ic.contains("i32 to index")
                            || after_ic.contains("i16 to index")
                            || after_ic.contains("i8 to index"))
                    {
                        if let Some((raw_e, bits, site)) = b.narrow_int_env.get(src_t).cloned() {
                            b.emit(CfgInst::CastCheck {
                                site,
                                expr: raw_e,
                                bits,
                                signed: !is_unsigned_ic,
                                inst_guard: BoolExpr::Lit(true),
                                uses: uses.clone(),
                            });
                        }
                    }
                    if let SymExpr::Const(cv) = se {
                        b.const_env.insert(lhs.clone(), cv);
                    }
                    b.emit(CfgInst::AssignSym {
                        dst: lhs,
                        expr: se,
                        uses,
                    });
                    continue;
                }

                if let Some(after_bc) = rhs.strip_prefix("arith.bitcast ") {
                    if let Some(colon) = after_bc.find(':') {
                        let src_t = after_bc[..colon].trim();
                        let ty_part = after_bc[colon + 1..].trim();
                        let to_ty = match ty_part.find(" to ") {
                            Some(tp) => ty_part[tp + 4..].trim(),
                            None => ty_part,
                        };
                        let mut uses = Vec::new();
                        if src_t.starts_with('%') {
                            uses.push(src_t.to_string());
                        }
                        if matches!(to_ty, "f16" | "bf16" | "f32" | "f64") {
                            let val = if let Some(&cv) = b.const_env.get(src_t) {
                                let width = match to_ty {
                                    "f64" => 64,
                                    "f32" => 32,
                                    _ => 16,
                                };
                                let ValueExpr::Bits { value, .. } =
                                    ValueExpr::integer_literal(&cv.to_string(), width)?
                                else {
                                    unreachable!()
                                };
                                if width == 32 {
                                    ValueExpr::F32(format!("0x{value:08x}"))
                                } else {
                                    ValueExpr::Bits {
                                        ty: to_ty.to_ascii_uppercase(),
                                        width,
                                        value,
                                    }
                                }
                            } else {
                                ValueExpr::Var(format!("unresolved_bitcast_{src_t}"))
                            };
                            b.emit(CfgInst::AssignVal {
                                dst: lhs,
                                val,
                                uses,
                            });
                        } else {
                            b.emit(CfgInst::AssignSym {
                                dst: lhs.clone(),
                                expr: SymExpr::Var(format!(
                                    "__bitcast_int_{}",
                                    lhs.trim_start_matches('%')
                                )),
                                uses,
                            });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("arith.extsi ")
                    || rhs.starts_with("arith.extui ")
                    || rhs.starts_with("arith.trunci ")
                {
                    let is_trunc = rhs.starts_with("arith.trunci ");
                    let signed = rhs.starts_with("arith.extsi ");
                    if let Some(colon) = rhs.find(':') {
                        let left_part = rhs[..colon].trim();
                        let ty_part = rhs[colon + 1..].trim();
                        let src_t = left_part.split_whitespace().last().map_or("", |v| v);
                        if let Some(to_pos) = ty_part.find(" to ") {
                            let from_ty = ty_part[..to_pos].trim();
                            let to_ty = ty_part[to_pos + 4..].trim();
                            let check_ty = if is_trunc { to_ty } else { from_ty };
                            let bits = match check_ty.trim_start_matches('i').parse::<u32>() {
                                Ok(v) if (1..=64).contains(&v) => v,
                                _ => {
                                    b.emit(CfgInst::UnsupportedEffect {
                                        reason: format!(
                                            "Unrecognized integer cast bitwidth '{}' in '{}'",
                                            check_ty, ln
                                        ),
                                    });
                                    continue;
                                }
                            };
                            let mut uses = Vec::new();
                            if !is_trunc && (from_ty == "i1" || b.bool_ssa_set.contains(src_t)) {
                                let one_v = if signed { -1 } else { 1 };
                                let se = if let Some(&cv) = b.const_env.get(src_t) {
                                    SymExpr::Const(if cv != 0 { one_v } else { 0 })
                                } else {
                                    if src_t.starts_with('%') {
                                        uses.push(src_t.to_string());
                                    }
                                    SymExpr::Ite {
                                        cond: Box::new(BoolExpr::Var(src_t.to_string())),
                                        then_val: Box::new(SymExpr::Const(one_v)),
                                        else_val: Box::new(SymExpr::Const(0)),
                                    }
                                };
                                if let SymExpr::Const(cv) = se {
                                    b.const_env.insert(lhs.clone(), cv);
                                }
                                b.emit(CfgInst::AssignSym {
                                    dst: lhs,
                                    expr: se,
                                    uses,
                                });
                            } else {
                                let se = b.sym_tok(src_t, &mut uses);
                                b.emit(CfgInst::CastCheck {
                                    site: format!("mlir:cast:{}", lhs),
                                    expr: se.clone(),
                                    bits,
                                    signed: if is_trunc { false } else { signed },
                                    inst_guard: BoolExpr::Lit(true),
                                    uses: uses.clone(),
                                });
                                b.emit(CfgInst::AssignSym {
                                    dst: lhs,
                                    expr: se,
                                    uses,
                                });
                            }
                        }
                    }
                    continue;
                }

                if rhs.starts_with("arith.addf ")
                    || rhs.starts_with("arith.subf ")
                    || rhs.starts_with("arith.mulf ")
                    || rhs.starts_with("arith.divf ")
                    || rhs.starts_with("arith.maximumf ")
                    || rhs.starts_with("arith.minimumf ")
                    || rhs.starts_with("arith.maxnumf ")
                    || rhs.starts_with("arith.minnumf ")
                    || rhs.starts_with("arith.negf ")
                    || rhs.starts_with("arith.sitofp ")
                    || rhs.starts_with("arith.uitofp ")
                    || rhs.starts_with("arith.fptosi ")
                    || rhs.starts_with("arith.fptoui ")
                    || rhs.starts_with("arith.extf ")
                    || rhs.starts_with("arith.truncf ")
                    || rhs.starts_with("math.")
                {
                    let mut uses = Vec::new();
                    for tk in rhs.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ':') {
                        if tk.starts_with('%') {
                            uses.push(tk.to_string());
                        }
                    }
                    let mnem_f = rhs.split_whitespace().next().map_or("fp", |v| v);
                    let (left_no_ty, ty_tail) = match rhs.find(':') {
                        Some(c) => (rhs[..c].trim(), rhs[c + 1..].trim()),
                        None => (rhs, ""),
                    };
                    let args_str = left_no_ty.strip_prefix(mnem_f).map_or("", |v| v.trim());
                    let f_args = split_top_level_commas(args_str);
                    if (mnem_f == "arith.sitofp" || mnem_f == "arith.uitofp") && !f_args.is_empty()
                    {
                        let mut i_uses = Vec::new();
                        let se = b.sym_tok(f_args[0].trim(), &mut i_uses);
                        b.emit(CfgInst::AssignVal {
                            dst: lhs,
                            val: match ty_tail.split_once(" to ") {
                                Some((ty, "f32")) => ValueExpr::int_to_f32(
                                    se,
                                    AbiIntType::parse(ty, mnem_f)?.bits,
                                    mnem_f == "arith.sitofp",
                                ),
                                _ => ValueExpr::Var(f_args[0].clone()).unary("unknown_conversion"),
                            },
                            uses,
                        });
                    } else if matches!(
                        mnem_f,
                        "arith.addf"
                            | "arith.subf"
                            | "arith.mulf"
                            | "arith.divf"
                            | "arith.maximumf"
                            | "arith.maxnumf"
                            | "arith.minimumf"
                            | "arith.minnumf"
                    ) && f_args.len() >= 2
                    {
                        let op_tag = match mnem_f {
                            "arith.addf" => "add",
                            "arith.subf" => "sub",
                            "arith.mulf" => "mul",
                            "arith.divf" => "div",
                            "arith.maximumf" | "arith.maxnumf" => "max",
                            _ => "min",
                        };
                        let comm = matches!(op_tag, "add" | "mul" | "max" | "min");
                        b.emit(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::Binary {
                                op: op_tag.to_string(),
                                lhs: Box::new(ValueExpr::Var(f_args[0].trim().to_string())),
                                rhs: Box::new(ValueExpr::Var(f_args[1].trim().to_string())),
                                commutative: comm,
                            },
                            uses,
                        });
                    } else if matches!(
                        mnem_f,
                        "arith.negf"
                            | "arith.extf"
                            | "arith.truncf"
                            | "math.exp"
                            | "math.exp2"
                            | "math.log"
                            | "math.log2"
                            | "math.sqrt"
                            | "math.rsqrt"
                            | "math.absf"
                    ) && !f_args.is_empty()
                    {
                        let u_tag = match mnem_f {
                            "arith.negf" => "neg",
                            "arith.extf" => match ty_tail {
                                "f16 to f32" => "ext_f16",
                                "bf16 to f32" => "ext_bf16",
                                _ => "unknown_conversion",
                            },
                            "arith.truncf" => {
                                if ty_tail.contains("f8E4M3") {
                                    "trunc_fp8_e4m3"
                                } else {
                                    match ty_tail {
                                        "f32 to f16" => "cvt_f16",
                                        "f32 to bf16" => "cvt_bf16",
                                        _ => "unknown_conversion",
                                    }
                                }
                            }
                            "math.exp" => "exp",
                            "math.exp2" => "exp2",
                            "math.log" => "ln",
                            "math.log2" => "log2",
                            "math.sqrt" => "sqrt",
                            "math.rsqrt" => "rsqrt",
                            _ => "abs",
                        };
                        b.emit(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::Unary {
                                op: u_tag.to_string(),
                                arg: Box::new(ValueExpr::Var(f_args[0].trim().to_string())),
                            },
                            uses,
                        });
                    } else if matches!(mnem_f, "arith.fptosi" | "arith.fptoui")
                        && !f_args.is_empty()
                    {
                        if let Some(prefix) = parse_mlir_f2i_tag(mnem_f, ty_tail) {
                            let src_reg = f_args[0].trim();
                            b.emit(CfgInst::AssignSym {
                                dst: lhs.clone(),
                                expr: SymExpr::Var(format!("{prefix}:{src_reg}:{lhs}")),
                                uses,
                            });
                        } else {
                            b.emit(CfgInst::OpaqueCompute {
                                dst: Some(lhs),
                                mnemonic: mnem_f.to_string(),
                                uses,
                            });
                        }
                    } else {
                        b.emit(CfgInst::OpaqueCompute {
                            dst: Some(lhs),
                            mnemonic: mnem_f.to_string(),
                            uses,
                        });
                    }
                    continue;
                }

                let arith_int_ops = [
                    "arith.addi ",
                    "arith.subi ",
                    "arith.muli ",
                    "arith.divsi ",
                    "arith.divui ",
                    "arith.ceildivsi ",
                    "arith.remsi ",
                    "arith.remui ",
                    "arith.andi ",
                    "arith.ori ",
                    "arith.xori ",
                    "arith.maxsi ",
                    "arith.maxui ",
                    "arith.minsi ",
                    "arith.minui ",
                    "arith.shli ",
                    "arith.shrsi ",
                    "arith.shrui ",
                ];
                if arith_int_ops.iter().any(|p| rhs.starts_with(p)) {
                    let (left_no_ty, ty_suffix) = match rhs.find(':') {
                        Some(c) => (rhs[..c].trim(), rhs[c + 1..].trim()),
                        None => (rhs, ""),
                    };
                    let mut sp = left_no_ty.splitn(2, char::is_whitespace);
                    let op_full = sp.next().map_or("", |v| v);
                    let args_str = sp.next().map_or("", |v| v);
                    let parts = split_top_level_commas(args_str);
                    if parts.len() >= 2 {
                        let is_bool_i1 = (op_full == "arith.andi"
                            || op_full == "arith.ori"
                            || op_full == "arith.xori")
                            && ty_suffix == "i1";
                        if is_bool_i1 {
                            let a_tok = parts[0].trim();
                            let b_tok = parts[1].trim();
                            let mut uses = Vec::new();
                            if a_tok.starts_with('%') {
                                uses.push(a_tok.to_string());
                            }
                            if b_tok.starts_with('%') && !uses.contains(&b_tok.to_string()) {
                                uses.push(b_tok.to_string());
                            }
                            let ba = BoolExpr::Var(a_tok.to_string());
                            let bb = BoolExpr::Var(b_tok.to_string());
                            let bexpr = match op_full {
                                "arith.andi" => BoolExpr::And(Box::new(ba), Box::new(bb)),
                                "arith.ori" => BoolExpr::Or(Box::new(ba), Box::new(bb)),
                                _ => BoolExpr::Xor(Box::new(ba), Box::new(bb)),
                            };
                            b.bool_ssa_set.insert(lhs.clone());
                            b.emit(CfgInst::AssignBool {
                                dst: lhs,
                                expr: bexpr,
                                uses,
                            });
                            continue;
                        }
                        let mut uses = Vec::new();
                        let ea = b.sym_tok(&parts[0], &mut uses);
                        let eb = b.sym_tok(&parts[1], &mut uses);
                        if op_full == "arith.shli" && eb == SymExpr::Const(23) {
                            b.exp_shift23_set.insert(lhs.clone());
                        }
                        let expr = b.integer_binary(op_full, ty_suffix, &lhs, ea, eb, &uses)?;
                        if let Some(bits) = parse_narrow_mlir_int_bits(ty_suffix) {
                            if op_full == "arith.muli"
                                || op_full == "arith.addi"
                                || op_full == "arith.shli"
                            {
                                b.narrow_int_env.insert(
                                    lhs.clone(),
                                    (expr.clone(), bits, format!("mlir:{}:{}", op_full, lhs)),
                                );
                            }
                        }
                        if let SymExpr::Const(cv) = expr {
                            b.const_env.insert(lhs.clone(), cv);
                        }
                        b.emit(CfgInst::AssignSym {
                            dst: lhs,
                            expr,
                            uses,
                        });
                    }
                    continue;
                }

                if let Some(after_cmp) = rhs.strip_prefix("arith.cmpi ") {
                    let left_no_ty = match after_cmp.find(':') {
                        Some(c) => after_cmp[..c].trim(),
                        None => after_cmp,
                    };
                    let parts = split_top_level_commas(left_no_ty);
                    if parts.len() != 3
                        || !matches!(
                            parts[0].as_str(),
                            "eq" | "ne"
                                | "slt"
                                | "sle"
                                | "sgt"
                                | "sge"
                                | "ult"
                                | "ule"
                                | "ugt"
                                | "uge"
                        )
                    {
                        return Err(format!("Malformed arith.cmpi in '{ln}'"));
                    }
                    let mut uses = Vec::new();
                    let ea = b.sym_tok(&parts[1], &mut uses);
                    let eb = b.sym_tok(&parts[2], &mut uses);
                    b.bool_ssa_set.insert(lhs.clone());
                    b.emit(CfgInst::AssignBool {
                        dst: lhs,
                        expr: BoolExpr::cmp(CmpOp::from_token(&parts[0])?, ea, eb),
                        uses,
                    });
                    continue;
                }

                if let Some(after_cmpf) = rhs.strip_prefix("arith.cmpf ") {
                    let left_no_ty = match after_cmpf.find(':') {
                        Some(c) => after_cmpf[..c].trim(),
                        None => after_cmpf,
                    };
                    let parts = split_top_level_commas(left_no_ty);
                    let mut uses = Vec::new();
                    for p in &parts {
                        let pt = p.trim();
                        if pt.starts_with('%') {
                            uses.push(pt.to_string());
                        }
                    }
                    if parts.len() >= 3 {
                        let pred_tok = parts[0].trim();
                        let a_tok = parts[1].trim();
                        let b_tok = parts[2].trim();
                        if let Some(b_lit) = b.fp_const_env.get(b_tok) {
                            if b_lit.eq_ignore_ascii_case("0xff800000") || b_lit == "-inf" {
                                if pred_tok == "oeq" || pred_tok == "ueq" {
                                    b.fp_pred_guards
                                        .insert(lhs.clone(), format!("eq_neginf:{}", a_tok));
                                } else if pred_tok == "one" || pred_tok == "une" {
                                    b.fp_pred_guards
                                        .insert(lhs.clone(), format!("ne_neginf:{}", a_tok));
                                }
                            } else if b_lit.starts_with("0.0") || b_lit == "0x00000000" {
                                if pred_tok == "oeq" || pred_tok == "ueq" {
                                    b.fp_pred_guards
                                        .insert(lhs.clone(), format!("eq_zero:{}", a_tok));
                                } else if pred_tok == "one" || pred_tok == "une" {
                                    b.fp_pred_guards
                                        .insert(lhs.clone(), format!("ne_zero:{}", a_tok));
                                }
                            }
                        }
                    }
                    let sym_name = if parts.len() >= 3 {
                        format!(
                            "__f2i_cmpf_{}:{}:{}:{lhs}",
                            parts[0].trim(),
                            parts[1].trim(),
                            parts[2].trim()
                        )
                    } else {
                        format!("__f2i_cmpf_{}", lhs.trim_start_matches('%'))
                    };
                    b.bool_ssa_set.insert(lhs.clone());
                    let fp_cmp_sym = SymExpr::Var(sym_name);
                    b.emit(CfgInst::AssignBool {
                        dst: lhs,
                        expr: BoolExpr::Cmp {
                            op: CmpOp::Ne,
                            lhs: Box::new(fp_cmp_sym),
                            rhs: Box::new(SymExpr::Const(0)),
                        },
                        uses,
                    });
                    continue;
                }

                if let Some(after_sel) = rhs.strip_prefix("arith.select ") {
                    let (left_no_ty, ty_tail) = match after_sel.find(':') {
                        Some(c) => (after_sel[..c].trim(), after_sel[c + 1..].trim()),
                        None => (after_sel, ""),
                    };
                    let parts = split_top_level_commas(left_no_ty);
                    if parts.len() >= 3 {
                        let mut uses = Vec::new();
                        let c_tok = parts[0].trim();
                        if c_tok.starts_with('%') {
                            uses.push(c_tok.to_string());
                        }
                        let is_fp_sel = ty_tail.ends_with("f16")
                            || ty_tail.ends_with("bf16")
                            || ty_tail.ends_with("f32")
                            || ty_tail.ends_with("f64");
                        if is_fp_sel {
                            let t_tok = parts[1].trim();
                            let f_tok = parts[2].trim();
                            if t_tok.starts_with('%') && !uses.contains(&t_tok.to_string()) {
                                uses.push(t_tok.to_string());
                            }
                            if f_tok.starts_with('%') && !uses.contains(&f_tok.to_string()) {
                                uses.push(f_tok.to_string());
                            }
                            let cond_tag = match b.fp_pred_guards.get(c_tok) {
                                Some(tag) => tag.clone(),
                                None => c_tok.to_string(),
                            };
                            b.emit(CfgInst::AssignVal {
                                dst: lhs,
                                val: ValueExpr::Select {
                                    cond: cond_tag,
                                    cond_bool: None,
                                    then_val: Box::new(ValueExpr::Var(t_tok.to_string())),
                                    else_val: Box::new(ValueExpr::Var(f_tok.to_string())),
                                },
                                uses,
                            });
                        } else {
                            let te = b.sym_tok(&parts[1], &mut uses);
                            let fe = b.sym_tok(&parts[2], &mut uses);
                            b.emit(CfgInst::AssignSym {
                                dst: lhs,
                                expr: SymExpr::Ite {
                                    cond: Box::new(BoolExpr::Var(c_tok.to_string())),
                                    then_val: Box::new(te),
                                    else_val: Box::new(fe),
                                },
                                uses,
                            });
                        }
                    }
                    continue;
                }

                if rhs.starts_with("memref.alloc") {
                    let (st_elems, eb, space, dt) = match find_last_memref_type_info(rhs) {
                        Some((Some(cnt), eb, sp, dt)) => (cnt, eb, sp, dt),
                        _ => {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!("Untyped or unbounded memref.alloc in '{}'", ln),
                            });
                            continue;
                        }
                    };
                    let nbytes = st_elems * eb;
                    let mut uses = Vec::new();
                    let off_e = if let Some(off_pos) = rhs.find("offset") {
                        let after_o = &rhs[off_pos..];
                        if let Some(eq_o) = after_o.find('=') {
                            let v_part = after_o[eq_o + 1..].trim();
                            let end_o = v_part
                                .find(|c: char| c.is_ascii_whitespace() || c == '}' || c == ',')
                                .map_or(v_part.len(), |v| v);
                            b.sym_tok(&v_part[..end_o], &mut uses)
                        } else {
                            SymExpr::Const(0)
                        }
                    } else {
                        SymExpr::Const(0)
                    };
                    b.mem_env.insert(
                        lhs.clone(),
                        MemRefDesc {
                            space,
                            buffer: lhs.trim_start_matches('%').to_string(),
                            base_byte_offset: off_e.clone(),
                            byte_offset: off_e,
                            byte_len: SymExpr::Const(nbytes),
                            elem_bytes: eb,
                            elem_dtype: dt,
                            row_count: None,
                            row_stride_elems: None,
                        },
                    );
                    continue;
                }

                if let Some(after_mc) = rhs.strip_prefix("memref.cast ") {
                    let src_ssa = after_mc
                        .split(|c: char| c.is_ascii_whitespace() || c == ':')
                        .next()
                        .map_or("", |v| v);
                    if let Some(mv) = b.mem_env.get(src_ssa).cloned() {
                        b.mem_env.insert(lhs, mv);
                    }
                    continue;
                }

                if let Some(after_cs) = rhs.strip_prefix("memref.collapse_shape ") {
                    let src_ssa = after_cs
                        .split(|c: char| c.is_ascii_whitespace() || c == '[' || c == ':')
                        .next()
                        .map_or("", |v| v);
                    if let Some(mut mv) = b.mem_env.get(src_ssa).cloned() {
                        if let Some((_, eb, _, dt)) = find_last_memref_type_info(rhs) {
                            mv.elem_bytes = eb;
                            mv.elem_dtype = dt;
                        }
                        b.mem_env.insert(lhs, mv);
                    }
                    continue;
                }

                if rhs.starts_with("memref.reinterpret_cast ") {
                    let mut sp = rhs.split_whitespace();
                    let _ = sp.next();
                    let src_ssa = sp.next().map_or("", |v| v);
                    let base_v = match b.mem_env.get(src_ssa).cloned() {
                        Some(m) => m,
                        None => {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!(
                                    "Unresolved source memref '{}' in reinterpret_cast",
                                    src_ssa
                                ),
                            });
                            continue;
                        }
                    };
                    let mut uses = Vec::new();
                    let elem_off = if let Some(olist) = extract_bracket_list(rhs, "offset") {
                        let first_o = olist.split(',').next().map_or("0", |v| v).trim();
                        b.sym_tok(first_o, &mut uses)
                    } else {
                        SymExpr::Const(0)
                    };
                    let (st_elems, eb, _, dt) = match find_last_memref_type_info(rhs) {
                        Some(info) => info,
                        None => (
                            None,
                            base_v.elem_bytes,
                            base_v.space.clone(),
                            base_v.elem_dtype.clone(),
                        ),
                    };
                    let size_exprs: Vec<SymExpr> = match extract_bracket_list(rhs, "sizes") {
                        Some(slist) => slist
                            .split(',')
                            .map(|seg| seg.trim())
                            .filter(|seg| !seg.is_empty())
                            .map(|seg| b.sym_tok(seg, &mut uses))
                            .collect(),
                        None => Vec::new(),
                    };
                    let stride_exprs: Vec<SymExpr> = match extract_bracket_list(rhs, "strides") {
                        Some(stlist) => stlist
                            .split(',')
                            .map(|seg| seg.trim())
                            .filter(|seg| !seg.is_empty())
                            .map(|seg| b.sym_tok(seg, &mut uses))
                            .collect(),
                        None => Vec::new(),
                    };

                    let (byte_len_e, row_cnt, row_str) = if base_v.space == "gm"
                        && size_exprs.len() == 2
                        && stride_exprs.len() == 2
                        && stride_exprs[1] == SymExpr::Const(1)
                    {
                        (
                            SymExpr::mul(size_exprs[1].clone(), SymExpr::Const(eb)),
                            Some(size_exprs[0].clone()),
                            Some(stride_exprs[0].clone()),
                        )
                    } else if !size_exprs.is_empty() {
                        let mut prod = size_exprs[0].clone();
                        for s_it in &size_exprs[1..] {
                            prod = SymExpr::mul(prod, s_it.clone());
                        }
                        (SymExpr::mul(prod, SymExpr::Const(eb)), None, None)
                    } else if let Some(cnt) = st_elems {
                        (SymExpr::Const(cnt * eb), None, None)
                    } else {
                        (base_v.byte_len.clone(), None, None)
                    };

                    b.mem_env.insert(
                        lhs,
                        MemRefDesc {
                            space: base_v.space,
                            buffer: base_v.buffer,
                            base_byte_offset: base_v.base_byte_offset,
                            byte_offset: SymExpr::add(
                                base_v.byte_offset,
                                SymExpr::mul(elem_off, SymExpr::Const(eb)),
                            ),
                            byte_len: byte_len_e,
                            elem_bytes: eb,
                            elem_dtype: dt,
                            row_count: row_cnt,
                            row_stride_elems: row_str,
                        },
                    );
                    continue;
                }

                if rhs.starts_with("memref.collapse_shape ")
                    || rhs.starts_with("memref.expand_shape ")
                {
                    let mut sp = rhs.split_whitespace();
                    let _ = sp.next();
                    let src_ssa = sp.next().map_or("", |v| v);
                    if let Some(mut mv) = b.mem_env.get(src_ssa).cloned() {
                        if let Some((_, eb, _, dt)) = find_last_memref_type_info(rhs) {
                            mv.elem_bytes = eb;
                            mv.elem_dtype = dt;
                        }
                        b.mem_env.insert(lhs, mv);
                    }
                    continue;
                }

                if rhs.starts_with("memref.subview ") {
                    let mut sp = rhs.split_whitespace();
                    let _ = sp.next();
                    let src_raw = sp.next().map_or("", |v| v);
                    let src_ssa = match src_raw.find('[') {
                        Some(b_idx) => &src_raw[..b_idx],
                        None => src_raw,
                    };
                    let base_v = match b.mem_env.get(src_ssa).cloned() {
                        Some(m) => m,
                        None => {
                            b.emit(CfgInst::UnsupportedEffect {
                                reason: format!(
                                    "Unresolved source memref '{}' in subview",
                                    src_ssa
                                ),
                            });
                            continue;
                        }
                    };
                    let (st_elems, eb, _, dt) = match find_last_memref_type_info(rhs) {
                        Some(info) => info,
                        None => (
                            None,
                            base_v.elem_bytes,
                            base_v.space.clone(),
                            base_v.elem_dtype.clone(),
                        ),
                    };
                    let mut uses = Vec::new();
                    let groups = extract_positional_brackets(rhs);
                    let off_exprs: Vec<SymExpr> = match groups.first() {
                        Some(g0) => g0.iter().map(|s| b.sym_tok(s, &mut uses)).collect(),
                        None => Vec::new(),
                    };
                    let size_exprs: Vec<SymExpr> = match groups.get(1) {
                        Some(g1) => g1.iter().map(|s| b.sym_tok(s, &mut uses)).collect(),
                        None => Vec::new(),
                    };

                    if base_v.space == "gm" && size_exprs.len() == 2 {
                        let o0 = match off_exprs.first() {
                            Some(e) => e.clone(),
                            None => SymExpr::Const(0),
                        };
                        let o1 = match off_exprs.get(1) {
                            Some(e) => e.clone(),
                            None => SymExpr::Const(0),
                        };
                        let r_stride = match &base_v.row_stride_elems {
                            Some(rs) => rs.clone(),
                            None => size_exprs[1].clone(),
                        };
                        let add_elems = SymExpr::add(SymExpr::mul(o0, r_stride.clone()), o1);
                        b.mem_env.insert(
                            lhs,
                            MemRefDesc {
                                space: base_v.space,
                                buffer: base_v.buffer,
                                base_byte_offset: base_v.base_byte_offset,
                                byte_offset: SymExpr::add(
                                    base_v.byte_offset,
                                    SymExpr::mul(add_elems, SymExpr::Const(eb)),
                                ),
                                byte_len: SymExpr::mul(size_exprs[1].clone(), SymExpr::Const(eb)),
                                elem_bytes: eb,
                                elem_dtype: dt,
                                row_count: Some(size_exprs[0].clone()),
                                row_stride_elems: Some(r_stride),
                            },
                        );
                    } else if base_v.space != "gm"
                        && size_exprs.len() >= 2
                        && off_exprs.iter().all(|o| *o == SymExpr::Const(0))
                        && matches!(base_v.byte_len, SymExpr::Const(_))
                    {
                        b.mem_env.insert(lhs, base_v);
                    } else {
                        let elem_off = if off_exprs.len() == 2 && size_exprs.len() == 2 {
                            SymExpr::add(
                                SymExpr::mul(off_exprs[0].clone(), size_exprs[1].clone()),
                                off_exprs[1].clone(),
                            )
                        } else {
                            match off_exprs.first() {
                                Some(e) => e.clone(),
                                None => SymExpr::Const(0),
                            }
                        };
                        let byte_len_e = if !size_exprs.is_empty() {
                            let mut prod = size_exprs[0].clone();
                            for s_it in &size_exprs[1..] {
                                prod = SymExpr::mul(prod, s_it.clone());
                            }
                            SymExpr::mul(prod, SymExpr::Const(eb))
                        } else if let Some(cnt) = st_elems {
                            SymExpr::Const(cnt * eb)
                        } else {
                            base_v.byte_len.clone()
                        };
                        b.mem_env.insert(
                            lhs,
                            MemRefDesc {
                                space: base_v.space,
                                buffer: base_v.buffer,
                                base_byte_offset: base_v.base_byte_offset,
                                byte_offset: SymExpr::add(
                                    base_v.byte_offset,
                                    SymExpr::mul(elem_off, SymExpr::Const(eb)),
                                ),
                                byte_len: byte_len_e,
                                elem_bytes: eb,
                                elem_dtype: dt,
                                row_count: None,
                                row_stride_elems: None,
                            },
                        );
                    }
                    continue;
                }

                if let Some(after_bt) = rhs.strip_prefix("bufferization.to_tensor ") {
                    let src_s = after_bt.split_whitespace().next().map_or("", |v| v);
                    if let Some(mv) = b.mem_env.get(src_s).cloned() {
                        b.emit(CfgInst::AssignVal {
                            dst: lhs,
                            val: ValueExpr::Input {
                                tensor: mv.buffer,
                                byte_offset: mv.byte_offset,
                            },
                            uses: Vec::new(),
                        });
                    }
                    continue;
                }

                if let Some(after_ml) = rhs.strip_prefix("memref.load ") {
                    if let (Some(ob), Some(cb)) = (after_ml.find('['), after_ml.find(']')) {
                        let base_s = after_ml[..ob].trim();
                        let idx_s = after_ml[ob + 1..cb].trim();
                        if let Some(mv) = b.mem_env.get(base_s).cloned() {
                            let mut uses = Vec::new();
                            let mut idx_e = SymExpr::Const(0);
                            for sub_idx in idx_s.split(',') {
                                let st = sub_idx.trim();
                                if !st.is_empty() {
                                    idx_e = SymExpr::add(idx_e, b.sym_tok(st, &mut uses));
                                }
                            }
                            let origin_key = (mv.buffer.clone(), mv.byte_offset.clone());
                            let byte_index = SymExpr::mul(idx_e, SymExpr::Const(mv.elem_bytes));
                            let boff = SymExpr::add(mv.byte_offset, byte_index.clone());
                            let mut tset = BTreeSet::new();
                            kverify_ir::expr::collect_sym_vars(&boff, &mut tset);
                            for v in tset {
                                if v.starts_with('%') && !uses.contains(&v) {
                                    uses.push(v);
                                }
                            }
                            b.units_used.insert("PIPE_S".to_string());
                            b.op_counter += 1;
                            let op_id = b.op_counter;
                            let dcci = b.dcci_active;
                            b.emit(CfgInst::MemAccess {
                                op_id,
                                unit: "PIPE_S".to_string(),
                                kind: MemKind::Read,
                                space: mv.space.clone(),
                                buffer: mv.buffer.clone(),
                                logical_lo: boff.clone(),
                                logical_hi: SymExpr::add(
                                    boff.clone(),
                                    SymExpr::Const(mv.elem_bytes),
                                ),
                                physical_lo: boff.clone(),
                                physical_hi: SymExpr::add(
                                    boff.clone(),
                                    SymExpr::Const(mv.elem_bytes),
                                ),
                                alignment_req: mv.elem_bytes,
                                inst_guard: BoolExpr::Lit(true),
                                dcci_covered: dcci,
                                proxy_fenced: false,
                                value_expr: None,
                                uses: uses.clone(),
                                val_uses: Vec::new(),
                            });
                            let m_buf = mv.buffer.clone();
                            let loaded_dt = mv.elem_dtype.as_str();
                            let source = if mv.space == "gm" {
                                Some((mv.buffer, boff.clone()))
                            } else {
                                b.ub_origin.get(&origin_key).map(|(name, base)| {
                                    (name.clone(), SymExpr::add(base.clone(), byte_index))
                                })
                            };
                            if let Some((tensor, address)) = source.filter(|(name, _)| {
                                is_mlir_int_dtype(loaded_dt)
                                    && contract
                                        .tensors
                                        .get(name)
                                        .is_some_and(|t| t.access != "write_only")
                            }) {
                                let mut uses_set = BTreeSet::new();
                                kverify_ir::expr::collect_sym_vars(&address, &mut uses_set);
                                uses.extend(uses_set.into_iter().filter(|v| v.starts_with('%')));
                                b.emit(CfgInst::AssignSym {
                                    dst: lhs,
                                    expr: SymExpr::UninterpretedLoad {
                                        tensor,
                                        index: Box::new(address),
                                        bits: if loaded_dt == "i1" {
                                            1
                                        } else {
                                            (mv.elem_bytes * 8) as u8
                                        },
                                        signed: loaded_dt != "i1" && !loaded_dt.starts_with('u'),
                                    },
                                    uses,
                                });
                            } else {
                                if mv.space != "gm" && is_mlir_int_dtype(loaded_dt) {
                                    let resolved_sram = boff.eval_const_i64().and_then(|c_off| {
                                        b.sram_scalar_env
                                            .get(&(b.cur_bb, m_buf.clone(), c_off, mv.elem_bytes))
                                            .cloned()
                                    });
                                    if let Some((st_sym, st_bool, st_uses)) = resolved_sram {
                                        for u in st_uses {
                                            if u.starts_with('%') && !uses.contains(&u) {
                                                uses.push(u);
                                            }
                                        }
                                        if loaded_dt == "i1" {
                                            b.bool_ssa_set.insert(lhs.clone());
                                            let be = match st_bool {
                                                Some(bval) => bval,
                                                None => BoolExpr::Cmp {
                                                    op: CmpOp::Ne,
                                                    lhs: Box::new(st_sym.clone()),
                                                    rhs: Box::new(SymExpr::Const(0)),
                                                },
                                            };
                                            b.emit(CfgInst::AssignBool {
                                                dst: lhs.clone(),
                                                expr: be,
                                                uses: uses.clone(),
                                            });
                                        }
                                        b.emit(CfgInst::AssignSym {
                                            dst: lhs.clone(),
                                            expr: st_sym,
                                            uses: uses.clone(),
                                        });
                                    } else {
                                        let tag_ty = sram_opaque_int_tag(mv.elem_bytes, loaded_dt);
                                        let ub_sym = SymExpr::Var(format!(
                                            "__ub_int_{}_{}",
                                            tag_ty,
                                            lhs.trim_start_matches('%')
                                        ));
                                        if loaded_dt == "i1" {
                                            b.bool_ssa_set.insert(lhs.clone());
                                            b.emit(CfgInst::AssignBool {
                                                dst: lhs.clone(),
                                                expr: BoolExpr::Cmp {
                                                    op: CmpOp::Ne,
                                                    lhs: Box::new(ub_sym.clone()),
                                                    rhs: Box::new(SymExpr::Const(0)),
                                                },
                                                uses: uses.clone(),
                                            });
                                        }
                                        b.emit(CfgInst::AssignSym {
                                            dst: lhs.clone(),
                                            expr: ub_sym,
                                            uses: uses.clone(),
                                        });
                                    }
                                }
                                b.emit(CfgInst::AssignVal {
                                    dst: lhs,
                                    val: ValueExpr::Input {
                                        tensor: m_buf,
                                        byte_offset: boff,
                                    }
                                    .extend_input(loaded_dt),
                                    uses,
                                });
                            }
                        }
                    }
                    continue;
                }
            }
        }

        if let Some(after_ms) = ln.strip_prefix("memref.store ") {
            if let Some(comma) = after_ms.find(',') {
                let val_part = after_ms[..comma].trim();
                let target_part = after_ms[comma + 1..].trim();
                if let (Some(ob), Some(cb)) = (target_part.find('['), target_part.find(']')) {
                    let base_s = target_part[..ob].trim();
                    let idx_s = target_part[ob + 1..cb].trim();
                    if let Some(mv) = b.mem_env.get(base_s).cloned() {
                        let mut uses = Vec::new();
                        let mut idx_e = SymExpr::Const(0);
                        for sub_idx in idx_s.split(',') {
                            let st = sub_idx.trim();
                            if !st.is_empty() {
                                idx_e = SymExpr::add(idx_e, b.sym_tok(st, &mut uses));
                            }
                        }
                        let boff = SymExpr::add(
                            mv.byte_offset,
                            SymExpr::mul(idx_e, SymExpr::Const(mv.elem_bytes)),
                        );
                        let mut tset = BTreeSet::new();
                        kverify_ir::expr::collect_sym_vars(&boff, &mut tset);
                        for v in tset {
                            if v.starts_with('%') && !uses.contains(&v) {
                                uses.push(v);
                            }
                        }
                        let (v_expr_opt, val_uses_vec) = if val_part.starts_with('%') {
                            (
                                Some(ValueExpr::Var(val_part.to_string())),
                                vec![val_part.to_string()],
                            )
                        } else {
                            (None, Vec::new())
                        };
                        b.invalidate_sram_write(
                            &mv.space,
                            &mv.buffer,
                            &boff,
                            &SymExpr::Const(mv.elem_bytes),
                        );
                        if mv.space != "gm" && is_mlir_int_dtype(&mv.elem_dtype) {
                            if let Some(c_off) = boff.eval_const_i64() {
                                if let Some((mut val_sym, val_bool, mut s_uses)) =
                                    b.resolve_sram_or_scalar_int(val_part, None)
                                {
                                    if mv.elem_dtype == "i1" && val_bool.is_none() {
                                        val_sym = SymExpr::TruncBits {
                                            expr: Box::new(val_sym),
                                            bits: 1,
                                        };
                                    }
                                    for u in &uses {
                                        if u.starts_with('%') && !s_uses.contains(u) {
                                            s_uses.push(u.clone());
                                        }
                                    }
                                    b.sram_scalar_env.insert(
                                        (b.cur_bb, mv.buffer.clone(), c_off, mv.elem_bytes),
                                        (val_sym, val_bool, s_uses),
                                    );
                                }
                            }
                        }
                        b.units_used.insert("PIPE_S".to_string());
                        b.op_counter += 1;
                        let op_id = b.op_counter;
                        let dcci = b.dcci_active;
                        b.emit(CfgInst::MemAccess {
                            op_id,
                            unit: "PIPE_S".to_string(),
                            kind: MemKind::Write,
                            space: mv.space,
                            buffer: mv.buffer,
                            logical_lo: boff.clone(),
                            logical_hi: SymExpr::add(boff.clone(), SymExpr::Const(mv.elem_bytes)),
                            physical_lo: boff.clone(),
                            physical_hi: SymExpr::add(boff, SymExpr::Const(mv.elem_bytes)),
                            alignment_req: mv.elem_bytes,
                            inst_guard: BoolExpr::Lit(true),
                            dcci_covered: dcci,
                            proxy_fenced: false,
                            value_expr: v_expr_opt,
                            uses,
                            val_uses: val_uses_vec,
                        });
                    }
                }
            }
            continue;
        }

        if let Some(after_cp) = ln.strip_prefix("memref.copy ") {
            let left_no_ty = match after_cp.find(':') {
                Some(c) => after_cp[..c].trim(),
                None => after_cp,
            };
            let parts = split_top_level_commas(left_no_ty);
            if parts.len() >= 2 {
                if let (Some(sv), Some(dv)) = (
                    b.mem_env.get(parts[0].trim()).cloned(),
                    b.mem_env.get(parts[1].trim()).cloned(),
                ) {
                    let pipe = if sv.space == "gm" {
                        "PIPE_MTE2"
                    } else if dv.space == "gm" {
                        "PIPE_MTE3"
                    } else {
                        "PIPE_MTE1"
                    };
                    b.emit_dma_pair(&sv, &dv, pipe, false, None);
                }
            }
            continue;
        }

        if let Some(after_mat) = ln.strip_prefix("bufferization.materialize_in_destination ") {
            let toks: Vec<&str> = after_mat.split_whitespace().collect();
            if toks.len() >= 4 && toks[1] == "in" && toks[2] == "writable" {
                let val_s = toks[0];
                let dst_s = toks[3].trim_end_matches(':');
                if let Some(dv) = b.mem_env.get(dst_s).cloned() {
                    b.invalidate_sram_write(&dv.space, &dv.buffer, &dv.byte_offset, &dv.byte_len);
                    b.units_used.insert("PIPE_MTE3".to_string());
                    let gran = b.arch.dma_min_granularity_bytes;
                    let phys_len = if dv.space == "gm" {
                        SymExpr::align_up(dv.byte_len.clone(), gran)
                    } else {
                        dv.byte_len.clone()
                    };
                    let mut uses = Vec::new();
                    if val_s.starts_with('%') {
                        uses.push(val_s.to_string());
                    }
                    let mut tset = BTreeSet::new();
                    kverify_ir::expr::collect_sym_vars(&dv.byte_offset, &mut tset);
                    for v in tset {
                        if v.starts_with('%') && !uses.contains(&v) {
                            uses.push(v);
                        }
                    }
                    b.op_counter += 1;
                    let op_id = b.op_counter;
                    let dcci = b.dcci_active;
                    b.emit(CfgInst::MemAccess {
                        op_id,
                        unit: "PIPE_MTE3".to_string(),
                        kind: MemKind::Write,
                        space: dv.space,
                        buffer: dv.buffer,
                        logical_lo: dv.byte_offset.clone(),
                        logical_hi: SymExpr::add(dv.byte_offset.clone(), dv.byte_len),
                        physical_lo: dv.byte_offset.clone(),
                        physical_hi: SymExpr::add(dv.byte_offset, phys_len),
                        alignment_req: dv.elem_bytes,
                        inst_guard: BoolExpr::Lit(true),
                        dcci_covered: dcci,
                        proxy_fenced: false,
                        value_expr: Some(ValueExpr::Var(val_s.to_string())),
                        uses: uses
                            .iter()
                            .filter(|u| u.as_str() != val_s)
                            .cloned()
                            .collect(),
                        val_uses: if val_s.starts_with('%') {
                            vec![val_s.to_string()]
                        } else {
                            Vec::new()
                        },
                    });
                }
            }
            continue;
        }

        if ln.starts_with("hivm.hir.copy ") {
            let Some((in_regs, out_regs)) = extract_ins_outs(ln) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Malformed ins/outs in hivm.hir.copy '{}'", ln),
                });
                continue;
            };
            let Some((in0, out0)) = in_regs.first().zip(out_regs.first()) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operand in hivm.hir.copy '{}'", ln),
                });
                continue;
            };
            let (Some(sv), Some(dv)) = (b.mem_env.get(in0).cloned(), b.mem_env.get(out0).cloned())
            else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in hivm.hir.copy '{}'",
                        in0, out0, ln
                    ),
                });
                continue;
            };
            if sv.space == "gm" || dv.space == "gm" {
                let pipe = if sv.space == "gm" {
                    "PIPE_MTE2"
                } else {
                    "PIPE_MTE3"
                };
                let atag = extract_atomic_op_tag(ln);
                b.emit_dma_pair(&sv, &dv, pipe, ln.contains("pad_mode"), atag.as_deref());
            } else {
                b.emit_hivm_compute("hivm.hir.copy", &in_regs, out0, ln);
            }
            continue;
        }

        if ln.starts_with("hivm.hir.load ") || ln.starts_with("hivm.hir.store ") {
            let is_load = ln.starts_with("hivm.hir.load ");
            let padded = ln.contains("pad_mode");
            let atag = extract_atomic_op_tag(ln);
            let Some((in_regs, out_regs)) = extract_ins_outs(ln) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Malformed ins/outs in HIVM memory op '{}'", ln),
                });
                continue;
            };
            let Some((in0, out0)) = in_regs.first().zip(out_regs.first()) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operand in HIVM memory op '{}'", ln),
                });
                continue;
            };
            let (Some(sv), Some(dv)) = (b.mem_env.get(in0).cloned(), b.mem_env.get(out0).cloned())
            else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in HIVM memory op '{}'",
                        in0, out0, ln
                    ),
                });
                continue;
            };
            let pipe = if is_load { "PIPE_MTE2" } else { "PIPE_MTE3" };
            b.emit_dma_pair(&sv, &dv, pipe, padded, atag.as_deref());
            continue;
        }

        if ln.starts_with("hivm.hir.nd2nz") {
            let Some((in_regs, out_regs)) = extract_ins_outs(ln) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Malformed ins/outs in hivm.hir.nd2nz '{}'", ln),
                });
                continue;
            };
            let Some((in0, out0)) = in_regs.first().zip(out_regs.first()) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operand in hivm.hir.nd2nz '{}'", ln),
                });
                continue;
            };
            let (Some(sv), Some(dv)) = (b.mem_env.get(in0).cloned(), b.mem_env.get(out0).cloned())
            else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in hivm.hir.nd2nz '{}'",
                        in0, out0, ln
                    ),
                });
                continue;
            };
            b.emit_dma_pair(&sv, &dv, "PIPE_MTE2", true, None);
            continue;
        }

        if ln.starts_with("hivm.hir.fixpipe") {
            let padded = ln.contains("pad_mode");
            let Some((in_regs, out_regs)) = extract_ins_outs(ln) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Malformed ins/outs in hivm.hir.fixpipe '{}'", ln),
                });
                continue;
            };
            let Some((in0, out0)) = in_regs.first().zip(out_regs.first()) else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!("Missing memref operand in hivm.hir.fixpipe '{}'", ln),
                });
                continue;
            };
            let (Some(sv), Some(dv)) = (b.mem_env.get(in0).cloned(), b.mem_env.get(out0).cloned())
            else {
                b.emit(CfgInst::UnsupportedEffect {
                    reason: format!(
                        "Unresolved memref operand '{}' or '{}' in hivm.hir.fixpipe '{}'",
                        in0, out0, ln
                    ),
                });
                continue;
            };
            b.emit_dma_pair(&sv, &dv, "PIPE_FIX", padded, None);
            continue;
        }

        if ln.starts_with("hivm.hir.mmadL1") {
            if let Some((in_regs, out_regs)) = extract_ins_outs(ln) {
                if let Some(out0) = out_regs.first() {
                    let sync_ev = extract_sync_related_args(ln, &b.const_env);
                    b.emit_mmad_l1(&in_regs, out0, sync_ev);
                }
            }
            continue;
        }

        if ln.starts_with("hivm.hir.v")
            || ln.starts_with("hivm.hir.mmad")
            || ln.starts_with("hivm.hir.matmul")
        {
            let op_name = if ln.starts_with("hivm.hir.vreduce") && ln.contains("<max") {
                "hivm.hir.vreduce_max"
            } else if ln.starts_with("hivm.hir.vreduce") && ln.contains("<min") {
                "hivm.hir.vreduce_min"
            } else if ln.starts_with("hivm.hir.vreduce") && ln.contains("<sum>") {
                "hivm.hir.vreduce_sum"
            } else if ln.starts_with("hivm.hir.vcmp") {
                "hivm.hir.vcmp"
            } else {
                ln.split_whitespace().next().map_or("hivm.hir.vop", |v| v)
            };
            if let Some((in_regs, out_regs)) = extract_ins_outs(ln) {
                for (out_idx, out_reg) in out_regs.iter().enumerate() {
                    if out_idx == 0 {
                        b.emit_hivm_compute(op_name, &in_regs, out_reg, ln);
                    } else {
                        b.emit_hivm_compute("hivm.hir.varange", &[], out_reg, ln);
                    }
                }
            }
            continue;
        }

        if ln.starts_with("hivm.hir.set_flag") || ln.starts_with("hivm.hir.wait_flag") {
            let is_sig = ln.starts_with("hivm.hir.set_flag");
            let pipes = extract_pipe_tokens(ln)?;
            if pipes.len() != 2 {
                return Err("Expected two synchronization pipes".into());
            }
            {
                let src_p = pipes[0].clone();
                let dst_p = pipes[1].clone();
                let ev_id = extract_event_id(ln)?;
                let lag = if ln.contains("lag_stage") { -1 } else { 0 };
                b.op_counter += 1;
                let op_id = b.op_counter;
                b.emit(CfgInst::SyncEvent {
                    op_id,
                    kind: if is_sig {
                        SyncKind::Signal
                    } else {
                        SyncKind::Wait
                    },
                    src_unit: src_p.clone(),
                    dst_unit: dst_p.clone(),
                    channel: format!("{}_{}_ev{}", src_p, dst_p, ev_id),
                    slot_index: None,
                    sem_class: "hard_event".to_string(),
                    flag_id: ev_id,
                    mode_id: 0,
                    explicit_lag: lag,
                    inst_guard: BoolExpr::Lit(true),
                    uses: Vec::new(),
                });
            }
            continue;
        }

        if ln.starts_with("hivm.hir.pipe_barrier") {
            let pipes = extract_pipe_tokens(ln)?;
            if let Some(p_name) = pipes.first() {
                b.op_counter += 1;
                let op_id = b.op_counter;
                if p_name == "PIPE_ALL" {
                    let all_u = b.arch.units.clone();
                    for ua in &all_u {
                        for ub in &all_u {
                            b.emit(CfgInst::SyncEvent {
                                op_id,
                                kind: SyncKind::Barrier,
                                src_unit: ua.clone(),
                                dst_unit: ub.clone(),
                                channel: "PIPE_ALL".to_string(),
                                slot_index: None,
                                sem_class: "hard_event".to_string(),
                                flag_id: 0,
                                mode_id: 0,
                                explicit_lag: 0,
                                inst_guard: BoolExpr::Lit(true),
                                uses: Vec::new(),
                            });
                        }
                    }
                } else {
                    b.emit(CfgInst::SyncEvent {
                        op_id,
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
                }
            }
            continue;
        }

        if ln.starts_with("hivm.hir.sync_block_set") || ln.starts_with("hivm.hir.sync_block_wait") {
            let is_sig = ln.starts_with("hivm.hir.sync_block_set");
            let (Some(ob), Some(cb)) = (ln.find('['), ln.find(']')) else {
                return Err(format!("Missing synchronization attributes in {ln}"));
            };
            if ob >= cb {
                return Err(format!("Invalid synchronization attributes in {ln}"));
            }
            {
                let inner = &ln[ob + 1..cb];
                let segs = split_top_level_commas(inner);
                if segs.len() < 3 {
                    return Err(format!("Incomplete synchronization attributes in {ln}"));
                }
                {
                    let mode_v = if matches!(
                        segs[0].trim().trim_matches(['<', '>']),
                        "CUBE" | "SYNC_MODE_CUBE"
                    ) {
                        0
                    } else if matches!(
                        segs[0].trim().trim_matches(['<', '>']),
                        "VECTOR" | "SYNC_MODE_VECTOR"
                    ) {
                        1
                    } else {
                        segs[0]
                            .trim()
                            .trim_matches(['<', '>'])
                            .parse::<i64>()
                            .map_err(|_| format!("Invalid synchronization mode {ln}"))?
                    };
                    let pipe_v = segs[1]
                        .trim_matches(|c: char| c == '<' || c == '>')
                        .trim()
                        .to_string();
                    let wait_pipe_raw = segs[2].trim_matches(|c: char| c == '<' || c == '>').trim();
                    let dst_pipe_v = if wait_pipe_raw.is_empty()
                        || wait_pipe_raw.chars().all(|c| c.is_ascii_digit())
                    {
                        pipe_v.clone()
                    } else {
                        wait_pipe_raw.to_string()
                    };
                    let flag_v = match extract_attr_int(ln, "flag")? {
                        Some(fv) => fv,
                        None => wait_pipe_raw
                            .parse::<i64>()
                            .map_err(|_| format!("Missing cross-core flag in {ln}"))?,
                    };
                    let legal_mix_flag = flag_v >= 0
                        && flag_v <= b.arch.max_crosscore_flag_id
                        && !b.arch.reserved_crosscore_flags.contains(&flag_v);
                    if b.is_part_of_mix && b.core_role == CoreRole::Single {
                        b.core_role = if mode_v == 0 {
                            CoreRole::MixAic
                        } else {
                            CoreRole::MixAiv
                        };
                    }
                    let ev_kind = if b.is_part_of_mix && legal_mix_flag {
                        if is_sig {
                            SyncKind::UnresolvedPeerSignal
                        } else {
                            SyncKind::UnresolvedPeerWait
                        }
                    } else if is_sig {
                        SyncKind::Signal
                    } else {
                        SyncKind::Wait
                    };
                    b.op_counter += 1;
                    let op_id = b.op_counter;
                    b.emit(CfgInst::SyncEvent {
                        op_id,
                        kind: ev_kind,
                        src_unit: if is_sig {
                            pipe_v
                        } else {
                            "CROSSCORE".to_string()
                        },
                        dst_unit: if is_sig {
                            "CROSSCORE".to_string()
                        } else {
                            dst_pipe_v
                        },
                        channel: format!("cc_m{}_f{}", mode_v, flag_v),
                        slot_index: None,
                        sem_class: "crosscore_flag".to_string(),
                        flag_id: flag_v,
                        mode_id: mode_v,
                        explicit_lag: 0,
                        inst_guard: BoolExpr::Lit(true),
                        uses: Vec::new(),
                    });
                }
            }
            continue;
        }

        if ln.starts_with("hivm.hir.sync_all") {
            b.emit(CfgInst::GlobalBarrier);
            continue;
        }

        if ln.starts_with("hivm.hir.dcci") {
            b.dcci_active = true;
            b.op_counter += 1;
            let op_id = b.op_counter;
            b.emit(CfgInst::SyncEvent {
                op_id,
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

        b.emit(CfgInst::UnsupportedEffect {
            reason: format!("Unrecognized MLIR statement: {}", ln),
        });
    }

    Ok(b.finish())
}
