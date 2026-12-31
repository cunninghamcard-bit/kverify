use super::*;
use kverify_ir::expr::parse_contract_expr;

#[derive(Clone)]
struct Sample {
    value: f32,
    term: String,
    lower_bound: bool,
}

impl Sample {
    fn literal(value: f32) -> Self {
        Self {
            value,
            lower_bound: false,
            term: f32_bits_to_smt2(value.to_bits()),
        }
    }
}

#[derive(Clone, Copy)]
enum Pattern {
    Uniform,
    Opposite,
    Adjacent,
    Zero,
    Exponential,
}

struct Execution<'a> {
    kernel: &'a AnalyzedKernel,
    cfg: &'a CfgProgram,
    ctx: SmtContext<'a>,
    fp: QfFpNumBuilder<'a>,
    pattern: Pattern,
    terms: BTreeMap<String, String>,
    slots: BTreeMap<(usize, i64, i64), Sample>,
    pins: Vec<String>,
    active: Vec<usize>,
    first_tensor: Option<String>,
    inputs: BTreeMap<String, i64>,
}

fn invariant_sum(x: f32, y: f32, n: usize) -> Option<f32> {
    if !x.is_finite() || !y.is_finite() || n > 1024 {
        return None;
    }
    let mut uniform = vec![(x, x)];
    let mut mixed = vec![(y, y)];
    for len in 2..=n {
        let mut a = (f32::INFINITY, f32::NEG_INFINITY);
        let mut b = a;
        for i in 1..len {
            let (l, h) = uniform[len - i - 1];
            for (out, (v, w)) in [(&mut a, uniform[i - 1]), (&mut b, mixed[i - 1])] {
                let low = l + v;
                let high = h + w;
                if !low.is_finite() || !high.is_finite() {
                    return None;
                }
                out.0 = out.0.min(low);
                out.1 = out.1.max(high);
            }
        }
        uniform.push(a);
        mixed.push(b);
    }
    let &(lo, hi) = mixed.last()?;
    (lo.to_bits() == hi.to_bits()).then_some(lo)
}

impl Execution<'_> {
    fn constant(&self, e: &SymExpr, tid: i64) -> Option<i64> {
        let mut e = subst_sym(e, "tid", &SymExpr::Const(tid));
        let mut vars = BTreeSet::new();
        kverify_ir::expr::collect_sym_vars(&e, &mut vars);
        for v in vars {
            let &(lo, hi) = self.ctx.var_bounds.get(&v)?;
            if lo == hi {
                e = subst_sym(&e, &v, &SymExpr::Const(i64::try_from(lo).ok()?));
            }
        }
        if let Some(n) = e.eval_const_i64() {
            return Some(n);
        }
        let (lo, hi) = self.ctx.infer_bounds(&e)?;
        if lo != hi {
            return None;
        }
        i64::try_from(lo).ok()
    }

    fn enabled(&self, b: &BoolExpr, tid: i64) -> Option<bool> {
        if let BoolExpr::And(a, b) = b {
            return Some(self.enabled(a, tid)? && self.enabled(b, tid)?);
        }
        if let BoolExpr::Or(a, b) = b {
            return Some(self.enabled(a, tid)? || self.enabled(b, tid)?);
        }
        let mut b = subst_bool(b, "tid", &SymExpr::Const(tid));
        let mut vars = BTreeSet::new();
        kverify_ir::expr::collect_bool_vars(&b, &mut vars);
        for v in vars {
            let &(lo, hi) = self.ctx.var_bounds.get(&v)?;
            if lo == hi {
                b = subst_bool(&b, &v, &SymExpr::Const(i64::try_from(lo).ok()?));
            }
        }
        kverify_ir::expr::eval_const_bool(&b).or_else(|| self.ctx.eval_static_bool(&b))
    }

    fn bind(&mut self, term: String, value: f32) -> Option<Sample> {
        let term = if let Some(t) = self.terms.get(&term) {
            t.clone()
        } else {
            let t = format!("__fp_eval_{}", self.terms.len());
            self.fp.defs.push_str(&format!(
                "(define-fun {t} () (_ FloatingPoint 8 24) {term})\n"
            ));
            self.terms.insert(term, t.clone());
            t
        };
        Some(Sample {
            value,
            term,
            lower_bound: false,
        })
    }

    fn input(&mut self, tensor: &str, offset: i64, lane: i64) -> Option<Sample> {
        let tb = self.ctx.contract.tensors.get(tensor)?;
        let count = self.constant(&parse_contract_expr(&tb.total_elements_expr).ok()?, 0)?;
        if offset < 0
            || offset % tb.elem_bytes != 0
            || offset / tb.elem_bytes >= count
            || !matches!(tb.elem_bytes, 2 | 4)
        {
            return None;
        }
        let max = tb.max_abs_f32().map_or(f32::MAX, |v| v);
        let first = self.first_tensor.get_or_insert_with(|| tensor.to_owned()) == tensor;
        let value = match self.pattern {
            Pattern::Uniform
                if matches!(
                    tb.value_domain,
                    Some(FloatValueDomain::MaskedLogit | FloatValueDomain::LogProb)
                ) =>
            {
                f32::NEG_INFINITY
            }
            Pattern::Uniform => max,
            Pattern::Opposite if lane == 1 && first => -max,
            Pattern::Opposite => max,
            Pattern::Adjacent => {
                let power = 2.0f32.powi(max.log2().floor() as i32);
                if !power.is_normal() {
                    return None;
                }
                power + if lane == 0 { 0.5 } else { 1.0 }
            }
            Pattern::Zero => 0.0,
            Pattern::Exponential if first => max,
            Pattern::Exponential if tb.elem_bytes == 2 => 1.0,
            Pattern::Exponential => -1.0,
        };
        if tb.elem_bytes == 2 && value != 1.0 && value != 0.0 {
            return None;
        }
        let key = (tensor.to_string(), SymExpr::Const(offset));
        let idx = self.fp.leaves.len();
        let idx = *self.fp.leaf_indices.entry(key.clone()).or_insert_with(|| {
            self.fp.leaves.push(key);
            idx
        });
        let term = format!("__fp_in_{idx}");
        self.pins.push(format!(
            "(assert (= {term} {}))",
            f32_bits_to_smt2(value.to_bits())
        ));
        Some(Sample {
            value,
            term,
            lower_bound: false,
        })
    }

    fn load(
        &mut self,
        tensor: &str,
        off: &SymExpr,
        before: usize,
        tid: i64,
        lane: i64,
        depth: usize,
    ) -> Option<Sample> {
        let start = self.constant(off, tid)?;
        if let Some(tb) = self.ctx.contract.tensors.get(tensor) {
            let offset = start.checked_add(lane.checked_mul(tb.elem_bytes)?)?;
            return self.input(tensor, offset, lane);
        }
        let kernel = self.kernel;
        for m in kernel
            .mem_ops
            .iter()
            .rev()
            .filter(|m| m.seq_order < before && m.buffer == tensor && m.kind != MemKind::Read)
        {
            let mut producer = None;
            for thread in 0..self.ctx.contract.threads_per_block {
                if !self.enabled(&m.guard, thread)? {
                    continue;
                }
                let lo = self.constant(&m.logical_lo, thread)?;
                let hi = self.constant(&m.logical_hi, thread)?;
                if lo == start && hi >= start.checked_add((lane + 1) * 4)? {
                    producer = Some(thread);
                    break;
                }
                if lo <= start && start < hi {
                    return None;
                }
            }
            if let Some(t) = producer {
                if m.kind != MemKind::Write {
                    return None;
                }
                let key = (m.seq_order, t, lane);
                if let Some(s) = self.slots.get(&key) {
                    return Some(s.clone());
                }
                let s = self.eval(m.value_expr.as_ref()?, m.seq_order, t, lane, depth + 1)?;
                self.slots.insert(key, s.clone());
                return Some(s);
            }
        }
        None
    }

    fn reduce(
        &mut self,
        op: &str,
        n: i64,
        topology: ReduceTopology,
        arg: &ValueExpr,
        before: usize,
        tid: i64,
        depth: usize,
    ) -> Option<Sample> {
        if n < 1 {
            return None;
        }
        let y = self.eval(arg, before, tid, 0, depth + 1)?;
        if y.lower_bound {
            return None;
        }
        if n == 1 {
            return Some(y);
        }
        let x = self.eval(arg, before, tid, 1, depth + 1)?;
        if x.lower_bound {
            return None;
        }
        let (a, b) = (&y.term, &x.term);
        if matches!(op, "sum" | "add")
            && (y.value.is_nan()
                || x.value.is_nan()
                || (y.value.is_infinite() && x.value == -y.value))
        {
            self.inputs.insert("reduction_lanes".into(), n);
            return self.bind(format!("(fp.add RNE {a} {b})"), y.value + x.value);
        }
        if n > 1024 {
            return None;
        }
        for i in 2..n {
            let other = self.eval(arg, before, tid, i, depth + 1)?;
            if other.value.to_bits() != x.value.to_bits() {
                return None;
            }
        }
        if op == "max" && x.value == y.value {
            return Some(x);
        }
        if !matches!(op, "sum" | "add") {
            return None;
        }
        let mut acc = y.clone();
        let mut repeated = x.clone();
        let mut len = 1;
        if topology == ReduceTopology::FixedUnknownImplTree
            && x.value.is_infinite()
            && x.value == y.value
        {
            return Some(x);
        }
        if topology == ReduceTopology::FixedUnknownImplTree {
            invariant_sum(x.value, y.value, n as usize)?;
        }
        while len < n {
            acc = self.bind(
                format!("(fp.add RNE {} {})", acc.term, repeated.term),
                acc.value + repeated.value,
            )?;
            if topology == ReduceTopology::SerialLeftFold {
                len += 1;
            } else {
                if n.count_ones() != 1 {
                    return None;
                }
                len *= 2;
                repeated = self.bind(
                    format!("(fp.add RNE {0} {0})", repeated.term),
                    repeated.value + repeated.value,
                )?;
            }
        }
        self.inputs.insert("reduction_lanes".into(), n);
        Some(acc)
    }

    fn eval(
        &mut self,
        v: &ValueExpr,
        before: usize,
        tid: i64,
        lane: i64,
        depth: usize,
    ) -> Option<Sample> {
        if depth > 80 {
            return None;
        }
        let next = depth + 1;
        match v {
            ValueExpr::Bits { ty, value, .. } if ty == "B32" => {
                Some(Sample::literal(f32::from_bits(*value as u32)))
            }
            ValueExpr::Bits { .. } => None,
            ValueExpr::F32(s) => {
                if let Some(name) = s.strip_prefix("fp_param:") {
                    let sb = resolve_scalar_binding(self.ctx.contract, name)?;
                    match sb.resolve_f32_value(&self.ctx.contract.dims, name).ok()? {
                        FloatScalarValue::ConstantBits(b) => {
                            Some(Sample::literal(f32::from_bits(b)))
                        }
                        FloatScalarValue::Symbol(_) => {
                            let bits = sb.min_abs_f32_bits.map_or(1, |b| b.max(1));
                            let term = self.fp.lower(v, 0)?;
                            self.pins
                                .push(format!("(assert (= {term} {}))", f32_bits_to_smt2(bits)));
                            Some(Sample {
                                value: f32::from_bits(bits),
                                term,
                                lower_bound: false,
                            })
                        }
                    }
                } else {
                    Some(Sample::literal(parse_const_f32(s)?))
                }
            }
            ValueExpr::Var(r) => {
                let kernel = self.kernel;
                let cfg = self.cfg;
                let lp = kernel
                    .loops
                    .iter()
                    .find(|lp| cfg.blocks[lp.header].phis.iter().any(|p| p.dst == *r))?;
                let phi = cfg.blocks[lp.header].phis.iter().find(|p| p.dst == *r)?;
                let mut entry = phi
                    .incoming
                    .iter()
                    .filter(|(p, _)| !lp.body_blocks.contains(p));
                let (_, name) = entry.next()?;
                if entry.next().is_some() {
                    return None;
                }
                if !self.active.contains(&lp.loop_idx) && self.constant(&lp.trip_count, tid)? != 1 {
                    return None;
                }
                let init = self.fp.state.val_defs.get(name)?;
                if !matches!(init, ValueExpr::F32(_) | ValueExpr::Bits { width: 32, .. }) {
                    return None;
                }
                self.eval(&init.clone(), before, tid, lane, next)
            }
            ValueExpr::FromInt(e, ..) => Some(Sample::literal(self.constant(e, tid)? as f32)),
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => self.load(tensor, byte_offset, before, tid, lane, depth),
            ValueExpr::Reduce {
                op,
                arg,
                topology,
                elem_count,
            } => self.reduce(op, *elem_count, *topology, arg, before, tid, depth),
            ValueExpr::Select {
                cond,
                cond_bool,
                then_val,
                else_val,
            } => {
                let choose = match cond_bool.as_deref() {
                    Some(BoolExpr::FpCmp {
                        op: CmpOp::Eq,
                        lhs,
                        rhs,
                        unordered_true: false,
                    }) => {
                        let a = self.eval(lhs, before, tid, lane, next)?;
                        let b = self.eval(rhs, before, tid, lane, next)?;
                        if a.lower_bound || b.lower_bound {
                            return None;
                        }
                        a.value == b.value
                    }
                    Some(b) => self.enabled(b, tid)?,
                    None if cond.starts_with("sram_bool:") => {
                        let a = self.eval(then_val, before, tid, lane, next)?;
                        let b = self.eval(else_val, before, tid, lane, next)?;
                        return (a.value.to_bits() == b.value.to_bits()).then_some(a);
                    }
                    _ => return None,
                };
                self.eval(
                    if choose { then_val } else { else_val },
                    before,
                    tid,
                    lane,
                    next,
                )
            }
            ValueExpr::Unary { op, arg } => {
                if let Some(m) = op.strip_prefix("shfl_bfly:") {
                    let mask = m.parse::<i64>().ok()?;
                    if !(0..self.fp.warp_threads).contains(&mask) {
                        return None;
                    }
                    return self.eval(arg, before, tid ^ mask, lane, next);
                }
                let a = self.eval(arg, before, tid, lane, next)?;
                match op.as_str() {
                    "copy" | "initial_read" => Some(a),
                    "ext_bf16" | "ext_f16" => {
                        if self
                            .fp
                            .source_formats
                            .insert(a.term.clone(), op.clone())
                            .is_some_and(|t| t != *op)
                        {
                            return None;
                        }
                        Some(a)
                    }
                    "ex2_approx_ftz" | "ex2_approx"
                        if !a.lower_bound && a.value >= 2.0 && a.value <= 126.0 =>
                    {
                        self.pins.push(format!(
                            "(assert (fp.geq {} {}))",
                            a.term,
                            f32_bits_to_smt2(2.0f32.to_bits())
                        ));
                        let lower = step_f32_down(step_f32_down(2.0f32.exp2()));
                        Some(Sample {
                            lower_bound: true,
                            ..Sample::literal(lower)
                        })
                    }
                    _ => None,
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                if op == "fma" {
                    let ValueExpr::Binary {
                        op: pair,
                        lhs: l,
                        rhs: r,
                        ..
                    } = lhs.as_ref()
                    else {
                        return None;
                    };
                    if pair != "fma_pair" {
                        return None;
                    }
                    let a = self.eval(l, before, tid, lane, next)?;
                    let b = self.eval(r, before, tid, lane, next)?;
                    let c = self.eval(rhs, before, tid, lane, next)?;
                    if a.lower_bound || b.lower_bound || c.lower_bound {
                        return None;
                    }
                    return self.bind(
                        format!("(fp.fma RNE {} {} {})", a.term, b.term, c.term),
                        a.value.mul_add(b.value, c.value),
                    );
                }
                let a = self.eval(lhs, before, tid, lane, next)?;
                let b = self.eval(rhs, before, tid, lane, next)?;
                let (x, y) = (a.value, b.value);
                if a.lower_bound || b.lower_bound {
                    if op != "mul" || a.lower_bound || !x.is_finite() || !(x * y).is_infinite() {
                        return None;
                    }
                    self.inputs
                        .insert("ex2_lower_bound_bits".into(), i64::from(y.to_bits()));
                }
                let (name, value) = match op.as_str() {
                    "add" | "vadd" => ("add RNE", x + y),
                    "sub" | "vsub" => ("sub RNE", x - y),
                    "mul" | "vmul" => ("mul RNE", x * y),
                    "div" | "vdiv" => ("div RNE", x / y),
                    "div_full" if x == 0.0 && y.is_normal() => ("div RNE", x / y),
                    "max" | "vmax" => ("max", x.max(y)),
                    _ => return None,
                };
                self.bind(format!("(fp.{name} {} {})", a.term, b.term), value)
            }
        }
    }
}

pub(super) fn find(
    state: &EvalState<'_>,
    kernel: &AnalyzedKernel,
    cfg: &CfgProgram,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
    rule: &str,
) -> Option<Finding> {
    let mut restricted = state.contract.clone();
    for tensor in restricted.tensors.values_mut() {
        if let Some(domain) = &mut tensor.index_domain {
            if let (Ok(lo), Ok(hi)) = (
                domain.min_expr.parse::<i64>(),
                domain.max_exclusive_dim.parse::<i64>(),
            ) {
                if lo < hi {
                    domain.max_exclusive_dim = (lo + 1).to_string();
                }
            }
        }
    }
    let contract = &restricted;
    let mut sites = Vec::new();
    for v in &kernel.val_ops {
        let expr = &v.value_expr;
        let pattern = match (rule, expr) {
            ("DOMAIN_VIOLATION_NAN", ValueExpr::Unary { op, .. }) if op == "sqrt" => {
                Pattern::Adjacent
            }
            ("FLOAT_DIVIDE_BY_ZERO", ValueExpr::Unary { op, .. }) if op == "rsqrt_approx_ftz" => {
                Pattern::Zero
            }
            ("NONFINITE_NARROW_CONVERSION", ValueExpr::Unary { op, .. })
                if matches!(op.as_str(), "cvt_bf16" | "cvt_f16") =>
            {
                Pattern::Exponential
            }
            ("IEEE754_INDETERMINATE_NAN", ValueExpr::Binary { op, .. }) if op == "sub" => {
                Pattern::Uniform
            }
            _ => continue,
        };
        sites.push((
            v.seq_order,
            None,
            Some(v.dst.as_str()),
            &v.guard,
            &v.active_loops,
            expr,
            pattern,
        ));
    }
    if rule == "IEEE754_INDETERMINATE_NAN" {
        for m in &kernel.mem_ops {
            if let Some(v @ ValueExpr::Reduce { op, .. }) = &m.value_expr {
                if matches!(op.as_str(), "sum" | "add") {
                    sites.push((
                        m.seq_order,
                        Some(m.op_id),
                        None,
                        &m.guard,
                        &m.active_loops,
                        v,
                        Pattern::Opposite,
                    ));
                }
            }
        }
    }
    for (order, op_id_opt, val_dst_opt, guard, loops, v, pattern) in sites {
        let mut ctx = SmtContext::new(contract).ok()?;
        if ctx.bind_exec_domain(arch, kernel, loops).is_err() {
            continue;
        }
        let mut path = BoolExpr::and(
            guard.clone(),
            build_causal_prefix_guard(kernel, contract, &ctx, order, loops),
        );
        let mut point = ctx.default_dim_point();
        for name in [
            "tid",
            "block_idx",
            "sub_block_idx",
            "ctaid_x",
            "ctaid_y",
            "ctaid_z",
        ]
        .into_iter()
        .chain(loops.iter().map(|&id| kernel.loops[id].iv_name.as_str()))
        {
            if ctx.allowed_symbols.contains(name) {
                point.insert(name.into(), 0);
            }
        }
        for (name, &n) in &point {
            path = BoolExpr::and(
                path,
                BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(name.clone()), SymExpr::Const(n)),
            );
            ctx.set_var_bounds(name, n, n);
        }
        ctx.set_var_bounds("__dma_row", 0, 0);
        for name in &contract.scalar_order {
            let Some(binding) = contract.scalar_bindings.get(name) else {
                continue;
            };
            if let Ok(expr) = parse_contract_expr(&binding.expr) {
                if let Some((lo, hi)) = ctx.infer_bounds(&expr) {
                    ctx.set_var_bounds_i128(name, lo, hi);
                }
            }
        }
        let mut exec = Execution {
            kernel,
            cfg,
            ctx,
            pattern,
            fp: QfFpNumBuilder::new(state, arch.warp_threads),
            pins: vec![],
            inputs: point,
            terms: BTreeMap::new(),
            slots: BTreeMap::new(),
            active: loops.to_vec(),
            first_tensor: None,
        };
        let arg = if let ValueExpr::Unary { arg, .. } = v {
            arg.as_ref()
        } else {
            v
        };
        let Some(sample) = exec.eval(arg, order, 0, 0, 0) else {
            continue;
        };
        if sample.lower_bound {
            continue;
        }
        let value = sample.value;
        let term = sample.term;
        let pred = match pattern {
            Pattern::Adjacent if value < 0.0 => format!("(fp.lt {term} (_ +zero 8 24))"),
            Pattern::Zero if value.abs() < f32::MIN_POSITIVE => format!(
                "(fp.lt (fp.abs {term}) {})",
                f32_bits_to_smt2(f32::MIN_POSITIVE.to_bits())
            ),
            Pattern::Exponential if value.is_infinite() => format!("(fp.isInfinite {term})"),
            Pattern::Uniform | Pattern::Opposite if value.is_nan() => format!("(fp.isNaN {term})"),
            _ => continue,
        };
        let fp = exec.fp;
        if fp.leaves.is_empty() {
            continue;
        }
        let mut script = String::new();
        let mut leaves = Vec::new();
        for (i, (name, off)) in fp.leaves.iter().enumerate() {
            let sym = format!("__fp_in_{i}");
            let tb = contract.tensors.get(name)?;
            declare_input(
                &sym,
                tb.elem_bytes,
                fp.source_formats.get(&sym).map(String::as_str),
                &mut script,
            )?;
            emit_num_domain_smt2(
                &sym,
                tb.value_domain.map_or(FloatValueDomain::Finite, |d| d),
                tb.min_abs_f32_bits,
                tb.max_abs_f32_bits,
                &mut script,
            );
            leaves.push((sym, name.clone(), Some(off.clone())));
        }
        for key in &fp.scalar_params {
            let scalar = resolve_scalar_binding(contract, key)?;
            let sym = format!(
                "__fp_param_{}",
                key.chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect::<String>()
            );
            script.push_str(&format!("(declare-const {sym} (_ FloatingPoint 8 24))\n"));
            emit_num_domain_smt2(
                &sym,
                scalar.value_domain.map_or(FloatValueDomain::Finite, |d| d),
                scalar.min_abs_f32_bits,
                scalar.max_abs_f32_bits,
                &mut script,
            );
        }
        script.push_str(&fp.defs);
        script.push_str(&exec.pins.join("\n"));
        script.push_str(&format!("\n(assert {pred})\n"));
        match exec.ctx.check_qf_fp_with_offsets(
            z3,
            &path,
            &leaves,
            &script,
            &["tid", "block_idx"],
            2500,
        ) {
            Ok(SatOutcome::Sat(mut witness)) => {
                witness.extend(exec.inputs);
                witness.insert("seq_order".into(), order as i64);
                let mut locs = Vec::new();
                if let Some(oid) = op_id_opt {
                    if let Some(sr) = kernel.locations.op_sites.get(&oid) {
                        locs.push(sr.into_location("primary"));
                    }
                } else if let Some(vd) = val_dst_opt {
                    if let Some(sr) = kernel.locations.val_sites.get(vd) {
                        locs.push(sr.into_location("primary"));
                    }
                }
                let storage_inputs = build_storage_input_witnesses(
                    &leaves,
                    &fp.source_formats,
                    state.contract,
                    &witness,
                );
                let mut cfields = Vec::new();
                for (_, t_n, _) in &leaves {
                    let fld = format!("tensors.{t_n}.value_domain");
                    if !cfields.contains(&fld) {
                        cfields.push(fld);
                    }
                }
                return Some(
                    Finding::violation(
                        "numerical",
                        rule,
                        format!("Floating violation at operation {order} for concrete input bits"),
                        witness,
                    )
                    .with_locations(locs)
                    .with_contract_fields(cfields)
                    .with_storage_inputs(storage_inputs),
                );
            }
            Ok(SatOutcome::Unsat | SatOutcome::Unknown(_)) | Err(_) => continue,
        }
    }
    None
}
