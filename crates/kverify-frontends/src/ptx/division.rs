use super::{
    extract_canonical_param, invert_u32_magic_divisor, type_bytes, CfgInst, CfgProgram, FlatItem,
    HardwareSpec, KernelContract, PtxParsedInst, SharedArena, SymExpr,
};
use kverify_ir::expr::{parse_contract_expr, subst_sym};
use std::collections::BTreeMap;

type Witness = BTreeMap<String, i64>;

#[derive(Clone, Copy)]
enum Value {
    Int(i64),
    Global(usize, i64),
    Shared(i64),
}

impl Value {
    fn int(self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(n),
            _ => None,
        }
    }
}

type Registers = BTreeMap<String, Value>;

struct Execution<'a> {
    contract: &'a KernelContract,
    params: BTreeMap<(String, i64), (i64, Value)>,
    shared: SharedArena,
    words: BTreeMap<i64, u32>,
    shared_writes: BTreeMap<i64, bool>,
    global_writes: BTreeMap<(usize, i64), bool>,
    witness: Witness,
}

fn evaluate(text: &str, dims: &Witness) -> Option<i64> {
    let mut expr = parse_contract_expr(text).ok()?;
    for (name, value) in dims {
        expr = subst_sym(&expr, name, &SymExpr::Const(*value));
    }
    expr.eval_const_i64()
}

fn address(operand: &str) -> Option<&str> {
    operand.strip_prefix('[')?.strip_suffix(']')
}

fn ftz(f: f32) -> f32 {
    if f.is_subnormal() {
        0.0f32.copysign(f)
    } else {
        f
    }
}

impl<'a> Execution<'a> {
    fn new(cfg: &CfgProgram, contract: &'a KernelContract, shared: SharedArena) -> Option<Self> {
        let mut witness = Witness::new();
        for (key, dim) in &contract.dims {
            witness.insert(key.clone(), dim.first_valid_point()?);
        }
        if evaluate(&contract.block_dim_expr, &witness)? != 1 {
            return None;
        }
        for (key, binding) in &contract.scalar_bindings {
            if binding.raw_bits.is_some() || binding.has_float_constraints() {
                return None;
            }
            let n = evaluate(&binding.expr, &witness)?;
            if binding
                .abi_type
                .is_some_and(|ty| !(ty.min_i128()..=ty.max_i128()).contains(&i128::from(n)))
            {
                return None;
            }
            witness.insert(key.clone(), n);
        }
        for (name, t) in &contract.tensors {
            if t.value_domain.is_some()
                || t.min_abs_f32_bits.is_some()
                || t.logical_slice_bytes_per_block_expr.is_some()
            {
                return None;
            }
            if let Some(dom) = &t.index_domain {
                if evaluate(&dom.min_expr, &witness)? > 0
                    || evaluate(&dom.max_exclusive_dim, &witness)? <= 0
                {
                    return None;
                }
            }
            witness.insert(format!("{name}[*]"), 0);
        }
        let mut params = BTreeMap::new();
        for abi in &cfg.abi_bindings {
            let key = &abi.contract_target;
            let value = match abi.binding_kind.as_str() {
                "tensor_ptr" => {
                    Value::Global(contract.tensor_order.iter().position(|s| s == key)?, 0)
                }
                "scalar_binding" | "dim_scalar" => Value::Int(*witness.get(key)?),
                "unbound_field" if abi.byte_width == 4 && matches!(abi.byte_offset, 4 | 8) => {
                    let d = *witness.get(&format!("{}_byte_0", abi.param_symbol))?;
                    let shift = i64::from(u32::try_from(d).ok()?.checked_ilog2()?) - 1;
                    let multiplier = 1i64 << 31;
                    if invert_u32_magic_divisor(multiplier, shift)? != d {
                        return None;
                    }
                    let v = if abi.byte_offset == 4 {
                        multiplier
                    } else {
                        shift
                    };
                    witness.insert(format!("{}+{}", abi.param_symbol, abi.byte_offset), v);
                    Value::Int(v)
                }
                _ => return None,
            };
            if params
                .insert(
                    (abi.param_symbol.clone(), abi.byte_offset),
                    (abi.byte_width, value),
                )
                .is_some()
            {
                return None;
            }
        }
        Some(Self {
            contract,
            params,
            shared,
            words: BTreeMap::new(),
            shared_writes: BTreeMap::new(),
            global_writes: BTreeMap::new(),
            witness,
        })
    }

    fn global_word(&self, ptr: Value, write: bool) -> Option<(usize, i64)> {
        let Value::Global(index, off) = ptr else {
            return None;
        };
        let tensor = self
            .contract
            .tensors
            .get(self.contract.tensor_order.get(index)?)?;
        let bytes =
            evaluate(&tensor.total_elements_expr, &self.witness)?.checked_mul(tensor.elem_bytes)?;
        if off < 0
            || off % 4 != 0
            || off.checked_add(4)? > bytes
            || self
                .global_writes
                .get(&(index, off))
                .is_some_and(|prior| write || *prior)
            || (write && tensor.access == "read_only")
            || (!write && tensor.access == "write_only")
        {
            return None;
        }
        Some((index, off))
    }

    fn instruction(
        &mut self,
        inst: &PtxParsedInst,
        registers: &mut Registers,
        lane: usize,
    ) -> Option<bool> {
        let op = inst.mnemonic.as_str();
        let operands = &inst.ops;
        let dst = operands.first()?;
        let read = |raw: &str| {
            if let Some(bits) = raw.strip_prefix("0f") {
                return Some(Value::Int(i64::from(u32::from_str_radix(bits, 16).ok()?)));
            }
            if let Some((_, offset)) = self.shared.lookup(raw) {
                if offset < 0
                    || offset % 4 != 0
                    || offset.checked_add(4)? > self.shared.static_smem_bytes
                {
                    return None;
                }
                return Some(Value::Shared(offset));
            }
            registers
                .get(raw)
                .copied()
                .or_else(|| raw.parse().ok().map(Value::Int))
        };
        let arg = |n: usize| read(operands.get(n)?);
        let int = |n| arg(n)?.int();
        let word = |n| Some(int(n)? as u32);
        let float = |n| Some(ftz(f32::from_bits(word(n)?)));
        let ptr = |n: usize| read(address(operands.get(n)?)?);
        let shared_addr = |n| match ptr(n)? {
            Value::Shared(o) => Some(o),
            _ => None,
        };
        let v = match op {
            "ld.param.s8" | "ld.param.u32" | "ld.param.u64" => {
                let key = extract_canonical_param(address(operands.get(1)?)?)?;
                let &(width, val) = self.params.get(&key)?;
                if type_bytes(op) != width {
                    return None;
                }
                match (op, val) {
                    ("ld.param.s8", Value::Int(x)) => Value::Int(i64::from(i8::try_from(x).ok()?)),
                    ("ld.param.u32", Value::Int(x)) => {
                        Value::Int(i64::from(u32::try_from(x).ok()?))
                    }
                    ("ld.param.u64", Value::Global(..)) => val,
                    _ => return None,
                }
            }
            "mov.u32" | "cvta.to.global.u64" => arg(1)?,
            "add.s64" => {
                let Value::Global(t, off) = arg(1)? else {
                    return None;
                };
                Value::Global(t, off.checked_add(int(2)?)?)
            }
            "ld.global.u32" => {
                let key = self.global_word(ptr(1)?, false)?;
                self.global_writes.insert(key, false);
                Value::Int(0)
            }
            "st.global.u32" => {
                let key = self.global_word(ptr(0)?, true)?;
                word(1)?;
                self.global_writes.insert(key, true);
                return Some(false);
            }
            "st.shared.u32" => {
                let off = shared_addr(0)?;
                let val = word(1)?;
                if self.shared_writes.insert(off, true).is_some() {
                    return None;
                }
                self.words.insert(off, val);
                return Some(false);
            }
            "atom.shared.add.u32" => {
                let off = shared_addr(1)?;
                let add = word(2)?;
                if self.shared_writes.insert(off, true).is_some() {
                    return None;
                }
                let old = self.words.get_mut(&off)?;
                let result = *old;
                *old = old.wrapping_add(add);
                Value::Int(i64::from(result))
            }
            "ld.shared.u32" => {
                let off = shared_addr(1)?;
                if self.shared_writes.insert(off, false) == Some(true) {
                    return None;
                }
                Value::Int(i64::from(*self.words.get(&off)?))
            }
            "setp.eq.s64" if int(2)? == 0 => Value::Int(i64::from(match arg(1)? {
                Value::Global(..) => false,
                Value::Int(n) => n == 0,
                _ => return None,
            })),
            "setp.eq.s16" => Value::Int(i64::from(int(1)? as i16 == int(2)? as i16)),
            "setp.eq.s32" => Value::Int(i64::from(word(1)? == word(2)?)),
            "setp.ne.s32" => Value::Int(i64::from(word(1)? != word(2)?)),
            "setp.ge.s32" => Value::Int(i64::from(word(1)? as i32 >= word(2)? as i32)),
            "setp.gt.s32" => Value::Int(i64::from(word(1)? as i32 > word(2)? as i32)),
            "or.pred" | "or.b32" => Value::Int(i64::from(word(1)? | word(2)?)),
            "and.b32" => Value::Int(i64::from(word(1)? & word(2)?)),
            "selp.b32" => arg(if int(3)? != 0 { 1 } else { 2 })?,
            "add.s32" => Value::Int(i64::from(word(1)?.wrapping_add(word(2)?))),
            "sub.s32" => Value::Int(i64::from(word(1)?.wrapping_sub(word(2)?))),
            "neg.s32" => Value::Int(i64::from(word(1)?.wrapping_neg())),
            "mul.lo.s32" => Value::Int(i64::from(word(1)?.wrapping_mul(word(2)?))),
            "mad.lo.s32" => Value::Int(i64::from(
                word(1)?.wrapping_mul(word(2)?).wrapping_add(word(3)?),
            )),
            "mul.wide.s32" => Value::Int(i64::from(word(1)? as i32) * i64::from(word(2)? as i32)),
            "mul.hi.u32" => Value::Int(((u64::from(word(1)?) * u64::from(word(2)?)) >> 32) as i64),
            "shr.u32" => Value::Int((u64::from(word(1)?) >> word(2)?.min(u32::BITS)) as i64),
            "cvt.rn.f32.s32" => Value::Int(i64::from((word(1)? as i32 as f32).to_bits())),
            "mul.ftz.f32" => Value::Int(i64::from(ftz(float(1)? * float(2)?).to_bits())),
            "div.approx.ftz.f32"
                if float(1)? == 0.0
                    && float(2)?.is_normal()
                    && float(2)?.abs() <= 2f32.powi(126) =>
            {
                Value::Int(i64::from((float(1)? / float(2)?).to_bits()))
            }
            "cvt.rpi.ftz.f32.f32" => Value::Int(i64::from(float(1)?.ceil().to_bits())),
            "cvt.rzi.ftz.s32.f32" => {
                let x = float(1)?.trunc();
                if !(i32::MIN as f32..-(i32::MIN as f32)).contains(&x) {
                    return None;
                }
                Value::Int(i64::from(x as i32))
            }
            "div.s32" | "div.u32" | "rem.s32" | "rem.u32" if word(2)? == 0 => {
                self.witness.insert("tid".into(), lane as i64);
                self.witness.insert("block_idx".into(), 0);
                self.witness.insert(
                    format!("dividend({dst})"),
                    if op.ends_with(".s32") {
                        i64::from(word(1)? as i32)
                    } else {
                        i64::from(word(1)?)
                    },
                );
                self.witness.insert(operands.get(2)?.clone(), 0);
                for (offset, value) in &self.words {
                    self.witness
                        .insert(format!("load(smem,{offset})"), i64::from(*value));
                }
                for (key, val) in registers.iter().filter(|(k, _)| k.starts_with("%f")) {
                    self.witness.insert(format!("bits({key})"), val.int()?);
                }
                return Some(true);
            }
            _ => return None,
        };
        registers.insert(dst.clone(), v);
        Some(false)
    }
}

fn shuffle(ops: &[String], regs: &mut [Registers]) -> Option<()> {
    let (dst, pred) = ops.first()?.split_once('|')?;
    let src = ops.get(1)?;
    let values = regs
        .iter()
        .map(|r| r.get(src).copied())
        .collect::<Option<Vec<_>>>()?;
    for (lane, r) in regs.iter_mut().enumerate() {
        let delta = usize::try_from(r.get(ops.get(2)?)?.int()?).ok()?;
        if delta >= values.len()
            || r.get(ops.get(3)?)?.int()? != values.len() as i64 - 1
            || r.get(ops.get(4)?)?.int()? as u32 != u32::MAX
        {
            return None;
        }
        let in_range = lane + delta < values.len();
        r.insert(
            dst.to_owned(),
            values[if in_range { lane + delta } else { lane }],
        );
        r.insert(pred.to_owned(), Value::Int(i64::from(in_range)));
    }
    Some(())
}

pub(super) fn zero_input_division_witness(
    flat: &[FlatItem],
    instructions: &[PtxParsedInst],
    shared: SharedArena,
    cfg: &CfgProgram,
    param_extents: &[i64],
    contract: &KernelContract,
    arch: &HardwareSpec,
) -> Option<Witness> {
    let width = contract.threads_per_block;
    let converts_to_int = cfg.blocks.iter().flat_map(|b|&b.insts).any(|inst| {
        matches!(inst, CfgInst::AssignSym {expr: SymExpr::Var(name), ..} if name.starts_with("__f2i_"))
    });
    if width != arch.warp_threads
        || width != i64::from(u32::BITS)
        || contract.launch_grid.is_some()
        || contract.dynamic_shared_mem_bytes_expr.is_some()
        || shared.has_extern_dynamic_smem
        || shared.static_smem_bytes > arch.sram_pools.get("smem")?.user_allocatable_bytes
        || cfg.launch_reqs.req_ntid.is_some_and(|v| v != (width, 1, 1))
        || cfg.launch_reqs.max_ntid.is_some_and(|(x, _, _)| x < width)
        || !converts_to_int
    {
        return None;
    }
    for abi in &cfg.abi_bindings {
        if abi.byte_offset < 0
            || abi.byte_offset.checked_add(abi.byte_width)? > *param_extents.get(abi.param_index)?
        {
            return None;
        }
    }
    let mut exec = Execution::new(cfg, contract, shared)?;
    let mut regs = (0..width)
        .map(|lane| {
            BTreeMap::from([
                ("%tid.x".into(), Value::Int(lane)),
                ("%ctaid.x".into(), Value::Int(0)),
                ("%nctaid.x".into(), Value::Int(1)),
            ])
        })
        .collect::<Vec<Registers>>();
    let mut next = vec![0; regs.len()];
    for (pc, item) in flat.iter().enumerate() {
        let pred = match item {
            FlatItem::Label(_) => continue,
            FlatItem::Return { pred }
            | FlatItem::Branch { pred, .. }
            | FlatItem::Inst { pred, .. } => pred,
        };
        let mut active = Vec::new();
        for (lane, r) in regs.iter().enumerate() {
            if next[lane] <= pc {
                if let Some((p, neg)) = pred {
                    if (r.get(p)?.int()? != 0) == *neg {
                        continue;
                    }
                }
                active.push(lane);
            }
        }
        if active.is_empty() {
            continue;
        }
        match item {
            FlatItem::Branch { target, .. } => {
                let dest = flat
                    .iter()
                    .position(|i| matches!(i,FlatItem::Label(l) if l==target))?;
                if dest <= pc {
                    return None;
                }
                for lane in active {
                    next[lane] = dest;
                }
            }
            FlatItem::Inst { payload_id, .. } => {
                let inst = instructions.get(*payload_id)?;
                match inst.mnemonic.as_str() {
                    "shfl.sync.down.b32" if active.len() == regs.len() => {
                        shuffle(&inst.ops, &mut regs)?
                    }
                    "bar.sync"
                        if active.len() == regs.len()
                            && inst.ops.len() == 1
                            && inst.ops[0] == "0" =>
                    {
                        exec.shared_writes.clear()
                    }
                    _ => {
                        for lane in active {
                            if exec.instruction(inst, &mut regs[lane], lane)? {
                                return Some(exec.witness);
                            }
                        }
                    }
                }
            }
            _ => return None,
        }
    }
    None
}
