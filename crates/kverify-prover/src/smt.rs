use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_ir::expr::{parse_contract_expr, BoolExpr, CmpOp, SymExpr};
use kverify_middle::model::AnalyzedKernel;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SatOutcome {
    Unsat,
    Sat(BTreeMap<String, i64>),
    Unknown(String),
}

pub struct Z3Process {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pub transcript: Vec<String>,
    pub record_transcript: bool,
}

fn find_z3_binary() -> Result<PathBuf, String> {
    if let Ok(env_p) = std::env::var("KVERIFY_Z3_BIN") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let candidates = ["/usr/local/bin/z3", "/usr/bin/z3", "/opt/homebrew/bin/z3"];
    for c in &candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Ok(p);
        }
    }
    Ok(PathBuf::from("z3"))
}

impl Z3Process {
    pub fn spawn(record_transcript: bool) -> Result<Self, String> {
        let z3_bin = find_z3_binary()?;
        let mut child = Command::new(&z3_bin)
            .arg("-in")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed spawning Z3 solver '{}': {}", z3_bin.display(), e))?;
        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => return Err("Missing Z3 stdin pipe".to_string()),
        };
        let stdout_raw = match child.stdout.take() {
            Some(s) => s,
            None => return Err("Missing Z3 stdout pipe".to_string()),
        };
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout_raw),
            transcript: Vec::new(),
            record_transcript,
        })
    }

    pub fn execute_script(&mut self, script: &str) -> Result<Vec<String>, String> {
        if self.record_transcript {
            self.transcript.push(script.to_string());
        }
        let sentinel_cmd = "(echo \"__KVERIFY_SYNC__\")\n";
        self.stdin
            .write_all(script.as_bytes())
            .map_err(|e| format!("Z3 pipe write failed: {}", e))?;
        if !script.ends_with('\n') {
            self.stdin
                .write_all(b"\n")
                .map_err(|e| format!("Z3 pipe newline write failed: {}", e))?;
        }
        self.stdin
            .write_all(sentinel_cmd.as_bytes())
            .map_err(|e| format!("Z3 sentinel write failed: {}", e))?;
        self.stdin
            .flush()
            .map_err(|e| format!("Z3 pipe flush failed: {}", e))?;

        let mut lines = Vec::new();
        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self
                .stdout
                .read_line(&mut buf)
                .map_err(|e| format!("Z3 pipe read failed: {}", e))?;
            if n == 0 {
                return Err("Unexpected EOF from Z3 solver process".to_string());
            }
            let trimmed = buf.trim();
            if trimmed.trim_matches('"') == "__KVERIFY_SYNC__" {
                break;
            }
            if !trimmed.is_empty() {
                lines.push(trimmed.to_string());
            }
        }
        Ok(lines)
    }
}

impl Drop for Z3Process {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"(exit)\n");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

fn parse_sexprs(input: &str) -> Vec<SExpr> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();

    fn parse_one(bytes: &[u8], pos: &mut usize) -> Option<SExpr> {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos >= bytes.len() {
            return None;
        }
        if bytes[*pos] == b'(' {
            *pos += 1;
            let mut items = Vec::new();
            loop {
                while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if *pos >= bytes.len() {
                    break;
                }
                if bytes[*pos] == b')' {
                    *pos += 1;
                    break;
                }
                if let Some(child) = parse_one(bytes, pos) {
                    items.push(child);
                } else {
                    break;
                }
            }
            Some(SExpr::List(items))
        } else {
            let start = *pos;
            while *pos < bytes.len()
                && !bytes[*pos].is_ascii_whitespace()
                && bytes[*pos] != b'('
                && bytes[*pos] != b')'
            {
                *pos += 1;
            }
            let s = match std::str::from_utf8(&bytes[start..*pos]) {
                Ok(v) => v.to_string(),
                Err(_) => String::new(),
            };
            Some(SExpr::Atom(s))
        }
    }

    while let Some(item) = parse_one(bytes, &mut pos) {
        out.push(item);
    }
    out
}

fn eval_sexpr_int(se: &SExpr) -> Option<i64> {
    match se {
        SExpr::Atom(s) => s.parse::<i64>().ok(),
        SExpr::List(items) => {
            if items.len() == 2 {
                if let SExpr::Atom(op) = &items[0] {
                    if op == "-" {
                        return Some(-eval_sexpr_int(&items[1])?);
                    }
                }
            }
            None
        }
    }
}

pub fn parse_get_value_output(lines: &[String]) -> BTreeMap<String, i64> {
    let joined = lines.join(" ");
    let mut map = BTreeMap::new();
    for root in parse_sexprs(&joined) {
        if let SExpr::List(pairs) = root {
            for pair in pairs {
                if let SExpr::List(kv) = pair {
                    if kv.len() == 2 {
                        if let SExpr::Atom(k) = &kv[0] {
                            if let Some(iv) = eval_sexpr_int(&kv[1]) {
                                map.insert(k.clone(), iv);
                            }
                        }
                    }
                }
            }
        }
    }
    map
}

pub fn smt_i128(v: i128) -> String {
    if v < 0 {
        format!("(- {})", -v)
    } else {
        v.to_string()
    }
}

pub fn smt_int(v: i64) -> String {
    smt_i128(v as i128)
}

pub struct SmtContext<'a> {
    pub contract: &'a KernelContract,
    pub declared_vars: BTreeSet<String>,
    pub allowed_symbols: BTreeSet<String>,
    pub var_bounds: BTreeMap<String, (i128, i128)>,
    pub assertions: Vec<String>,
    pub bilinear_obligations: Vec<(String, String, String)>,
    euclid_cache: BTreeMap<(String, i64), (String, String)>,
    sym_euclid_cache: BTreeMap<(String, String), (String, String)>,
    pub uninterp_cache: BTreeMap<(String, String), String>,
    scalar_exprs: BTreeMap<String, SymExpr>,
    prod_cache: BTreeMap<(String, String), String>,
    term_alias: BTreeMap<String, String>,
    fresh_counter: usize,
}

impl<'a> SmtContext<'a> {
    pub fn new(contract: &'a KernelContract) -> Result<Self, String> {
        let mut ctx = Self {
            contract,
            declared_vars: BTreeSet::new(),
            allowed_symbols: BTreeSet::new(),
            var_bounds: BTreeMap::new(),
            assertions: Vec::new(),
            bilinear_obligations: Vec::new(),
            euclid_cache: BTreeMap::new(),
            sym_euclid_cache: BTreeMap::new(),
            uninterp_cache: BTreeMap::new(),
            scalar_exprs: BTreeMap::new(),
            prod_cache: BTreeMap::new(),
            term_alias: BTreeMap::new(),
            fresh_counter: 0,
        };
        ctx.set_var_bounds("__dma_row", 0, 4096);
        ctx.set_var_bounds("__dma_row_1", 0, 4096);
        ctx.set_var_bounds("__dma_row_2", 0, 4096);
        for d_name in &contract.dim_order {
            if let Some(d_bound) = contract.dims.get(d_name) {
                let v = ctx.declare_var(d_name);
                ctx.set_var_bounds_i128(
                    d_name,
                    i128::from(d_bound.min_val),
                    i128::from(d_bound.max_val),
                );
                ctx.assertions
                    .push(format!("(>= {} {})", v, smt_int(d_bound.min_val)));
                ctx.assertions
                    .push(format!("(<= {} {})", v, smt_int(d_bound.max_val)));
                if d_bound.divisible_by > 1 {
                    let (_, rem) =
                        ctx.decompose_euclid(&v, &format!("dim_{}", d_name), d_bound.divisible_by)?;
                    ctx.assertions.push(format!("(= {} 0)", rem));
                }
            }
        }
        for s_name in &contract.scalar_order {
            if let Some(sb) = contract.scalar_bindings.get(s_name) {
                let s_expr = parse_contract_expr(&sb.expr)?;
                let inferred = ctx.infer_bounds(&s_expr);
                let sv = ctx.declare_var(s_name);
                if let Some((slo, shi)) = inferred {
                    ctx.set_var_bounds_i128(s_name, slo, shi);
                }
                let lowered = ctx.lower_sym(&s_expr)?;
                ctx.assertions.push(format!("(= {} {})", sv, lowered));
                if !matches!(&s_expr, SymExpr::Var(vn) if vn == s_name) {
                    ctx.scalar_exprs.insert(s_name.clone(), s_expr);
                }
                if ctx.declared_vars.contains(&lowered) {
                    ctx.term_alias.insert(sv, lowered);
                }
            }
        }
        Ok(ctx)
    }

    pub fn declare_var(&mut self, name: &str) -> String {
        self.allowed_symbols.insert(name.to_string());
        self.declared_vars.insert(name.to_string());
        name.to_string()
    }

    pub fn set_var_bounds_i128(&mut self, name: &str, lo: i128, hi: i128) {
        self.allowed_symbols.insert(name.to_string());
        self.var_bounds.insert(name.to_string(), (lo, hi));
    }

    pub fn set_var_bounds(&mut self, name: &str, lo: i64, hi: i64) {
        self.set_var_bounds_i128(name, i128::from(lo), i128::from(hi));
    }

    pub fn fresh_var(&mut self, prefix: &str) -> String {
        self.fresh_counter += 1;
        let name = format!("__{}_{}", prefix, self.fresh_counter);
        self.allowed_symbols.insert(name.clone());
        self.declared_vars.insert(name.clone());
        name
    }

    pub fn decompose_euclid(
        &mut self,
        smt_term: &str,
        key_repr: &str,
        divisor: i64,
    ) -> Result<(String, String), String> {
        if divisor <= 0 {
            return Err(format!("Non-positive Euclidean divisor {}", divisor));
        }
        let key = (key_repr.to_string(), divisor);
        if let Some(pair) = self.euclid_cache.get(&key) {
            return Ok(pair.clone());
        }
        let q = self.fresh_var(&format!("q_{}", divisor));
        let r = self.fresh_var(&format!("r_{}", divisor));
        self.assertions.push(format!(
            "(= {} (+ (* {} {}) {}))",
            smt_term,
            smt_int(divisor),
            q,
            r
        ));
        self.assertions.push(format!("(>= {} 0)", r));
        self.assertions
            .push(format!("(< {} {})", r, smt_int(divisor)));
        self.euclid_cache.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    pub fn decompose_sym_euclid(
        &mut self,
        num_e: &SymExpr,
        den_e: &SymExpr,
    ) -> Result<(String, String), String> {
        if let SymExpr::Const(d) = den_e {
            let ns = self.lower_sym(num_e)?;
            return self.decompose_euclid(&ns, &format!("{:?}", num_e), *d);
        }
        let key = (format!("{:?}", num_e), format!("{:?}", den_e));
        if let Some(pair) = self.sym_euclid_cache.get(&key) {
            return Ok(pair.clone());
        }
        let num_s = self.lower_sym(num_e)?;
        let den_s = self.lower_sym(den_e)?;
        let (n_lo, n_hi) = self.infer_bounds(num_e).ok_or_else(|| {
            format!("Unbounded numerator in symbolic division: {:?}", num_e)
        })?;
        let q = self.fresh_var("sym_q");
        let r = self.fresh_var("sym_r");
        let q_lo = if n_lo >= 0 { 0 } else { n_lo.min(-n_hi) };
        let q_hi = n_hi.abs().max(n_lo.abs());
        self.set_var_bounds_i128(&q, q_lo, q_hi);
        let q_expr = SymExpr::Var(q.clone());
        let prod_s = self.mccormick_product(&q_expr, den_e, &q, &den_s)?;
        self.assertions.push(format!("(>= {} 1)", den_s));
        self.assertions
            .push(format!("(= {} (+ {} {}))", num_s, prod_s, r));
        self.assertions.push(format!("(>= {} 0)", r));
        self.assertions.push(format!("(< {} {})", r, den_s));
        self.assertions
            .push(format!("(>= {} {})", q, smt_i128(q_lo)));
        self.assertions
            .push(format!("(<= {} {})", q, smt_i128(q_hi)));
        self.sym_euclid_cache.insert(key, (q.clone(), r.clone()));
        Ok((q, r))
    }

    pub fn infer_bounds(&self, expr: &SymExpr) -> Option<(i128, i128)> {
        match expr {
            SymExpr::Const(v) => {
                let cv = i128::from(*v);
                Some((cv, cv))
            }
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    return Some((0, i128::from(i32::MAX)));
                }
                if let Some(bv) = self.var_bounds.get(n).copied() {
                    return Some(bv);
                }
                if let Some(se) = self.scalar_exprs.get(n) {
                    return self.infer_bounds(se);
                }
                None
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.infer_bounds(inner),
            SymExpr::Add(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                Some((bl.0.checked_add(br.0)?, bl.1.checked_add(br.1)?))
            }
            SymExpr::Sub(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                Some((bl.0.checked_sub(br.1)?, bl.1.checked_sub(br.0)?))
            }
            SymExpr::Mul(l, r) => {
                let bl = self.infer_bounds(l)?;
                let br = self.infer_bounds(r)?;
                let c0 = bl.0.checked_mul(br.0)?;
                let c1 = bl.0.checked_mul(br.1)?;
                let c2 = bl.1.checked_mul(br.0)?;
                let c3 = bl.1.checked_mul(br.1)?;
                let lo = c0.min(c1).min(c2).min(c3);
                let hi = c0.max(c1).max(c2).max(c3);
                Some((lo, hi))
            }
            SymExpr::FloorDiv(n, d) if *d > 0 => {
                let bn = self.infer_bounds(n)?;
                let dv = i128::from(*d);
                Some((bn.0.div_euclid(dv), bn.1.div_euclid(dv)))
            }
            SymExpr::CeilDiv(n, d) if *d > 0 => {
                let bn = self.infer_bounds(n)?;
                let dv = i128::from(*d);
                Some((
                    bn.0.checked_add(dv - 1)?.div_euclid(dv),
                    bn.1.checked_add(dv - 1)?.div_euclid(dv),
                ))
            }
            SymExpr::Mod(_, d) if *d > 0 => Some((0, i128::from(*d) - 1)),
            SymExpr::SymDiv(n, d) => {
                let bn = self.infer_bounds(n)?;
                let bd = self.infer_bounds(d)?;
                if bd.1 <= 0 {
                    return None;
                }
                let d_min = bd.0.max(1);
                let d_max = bd.1.max(1);
                let c0 = bn.0.div_euclid(d_min);
                let c1 = bn.0.div_euclid(d_max);
                let c2 = bn.1.div_euclid(d_min);
                let c3 = bn.1.div_euclid(d_max);
                Some((c0.min(c1).min(c2).min(c3), c0.max(c1).max(c2).max(c3)))
            }
            SymExpr::SymMod(_, d) => {
                let bd = self.infer_bounds(d)?;
                if bd.1 <= 0 {
                    None
                } else {
                    Some((0, (bd.1 - 1).max(0)))
                }
            }
            SymExpr::AlignUp(e, a) if *a > 0 => {
                let bn = self.infer_bounds(e)?;
                let av = i128::from(*a);
                let lo_a = bn.0.checked_add(av - 1)?.div_euclid(av).checked_mul(av)?;
                let hi_a = bn.1.checked_add(av - 1)?.div_euclid(av).checked_mul(av)?;
                Some((lo_a, hi_a))
            }
            SymExpr::Ite {
                then_val, else_val, ..
            } => {
                let bt = self.infer_bounds(then_val)?;
                let be = self.infer_bounds(else_val)?;
                Some((bt.0.min(be.0), bt.1.max(be.1)))
            }
            SymExpr::UninterpretedLoad { tensor, .. } => {
                let tb = self.contract.tensors.get(tensor)?;
                let dom = tb.index_domain.as_ref()?;
                let min_e = parse_contract_expr(&dom.min_expr).ok()?;
                let max_e = parse_contract_expr(&dom.max_exclusive_dim).ok()?;
                let bmin = self.infer_bounds(&min_e)?;
                let bmax = self.infer_bounds(&max_e)?;
                Some((bmin.0, bmax.1.checked_sub(1)?))
            }
            _ => None,
        }
    }

    pub fn bind_exec_domain(
        &mut self,
        arch: &HardwareSpec,
        kernel: &AnalyzedKernel,
        active_loops: &[usize],
    ) -> Result<(), String> {
        let has_nd_grid = self.contract.has_nd_grid();
        let bdim_e = if has_nd_grid {
            SymExpr::Const(1)
        } else {
            parse_contract_expr(&self.contract.block_dim_expr)?
        };
        let bdim_bounds = self.infer_bounds(&bdim_e);
        let bdim_s = self.lower_sym(&bdim_e)?;
        let bid = self.declare_var("block_idx");
        if let Some((_, hi)) = bdim_bounds {
            self.set_var_bounds_i128("block_idx", 0, (hi - 1).max(0));
        }
        let tid = self.declare_var("tid");
        self.set_var_bounds("tid", 0, (self.contract.threads_per_block - 1).max(0));
        let sub_id = self.declare_var("sub_block_idx");
        self.set_var_bounds("sub_block_idx", 0, (arch.sub_cores_per_core - 1).max(0));

        self.assertions.push(format!("(>= {} 1)", bdim_s));
        self.assertions.push(format!("(>= {} 0)", bid));
        self.assertions.push(format!("(< {} {})", bid, bdim_s));
        self.assertions.push(format!("(>= {} 0)", tid));
        self.assertions.push(format!(
            "(< {} {})",
            tid,
            smt_int(self.contract.threads_per_block)
        ));
        self.assertions.push(format!("(>= {} 0)", sub_id));
        self.assertions.push(format!(
            "(< {} {})",
            sub_id,
            smt_int(arch.sub_cores_per_core.max(1))
        ));

        if has_nd_grid {
            let axes = [
                ("ctaid_x", Some(self.contract.grid_x_expr())),
                ("ctaid_y", self.contract.grid_y_expr()),
                ("ctaid_z", self.contract.grid_z_expr()),
            ];
            for (cvar, gopt) in axes {
                let ge = match gopt {
                    Some(gs) => parse_contract_expr(gs)?,
                    None => SymExpr::Const(1),
                };
                let g_bounds = self.infer_bounds(&ge);
                let cv = self.declare_var(cvar);
                if let Some((_, hi)) = g_bounds {
                    self.set_var_bounds_i128(cvar, 0, (hi - 1).max(0));
                }
                let gs = self.lower_sym(&ge)?;
                self.assertions.push(format!("(>= {} 1)", gs));
                self.assertions.push(format!("(>= {} 0)", cv));
                self.assertions.push(format!("(< {} {})", cv, gs));
            }
        }

        for &lp_idx in active_loops {
            if let Some(lp) = kernel.loops.get(lp_idx) {
                let t_bounds = self.infer_bounds(&lp.trip_count);
                let iv = self.declare_var(&lp.iv_name);
                if let Some((_, hi)) = t_bounds {
                    self.set_var_bounds_i128(&lp.iv_name, 0, (hi - 1).max(0));
                }
                let trip_s = self.lower_sym(&lp.trip_count)?;
                self.assertions.push(format!("(>= {} 0)", iv));
                self.assertions.push(format!("(< {} {})", iv, trip_s));
            }
        }
        Ok(())
    }

    fn canonicalize_factor(&mut self, smt_term: &str) -> String {
        let mut cur = smt_term.to_string();
        for _ in 0..4 {
            if let Some(mapped) = self.term_alias.get(&cur) {
                cur = mapped.clone();
            } else {
                break;
            }
        }
        if cur.starts_with('(') {
            let alias = self.fresh_var("lin_fac");
            self.assertions.push(format!("(= {} {})", alias, cur));
            self.term_alias.insert(cur, alias.clone());
            return alias;
        }
        cur
    }

    fn mccormick_product(
        &mut self,
        lhs_e: &SymExpr,
        rhs_e: &SymExpr,
        lhs_s: &str,
        rhs_s: &str,
    ) -> Result<String, String> {
        let c_lhs = self.canonicalize_factor(lhs_s);
        let c_rhs = self.canonicalize_factor(rhs_s);
        let key = (c_lhs.clone(), c_rhs.clone());
        let rev_key = (c_rhs.clone(), c_lhs.clone());
        if let Some(p) = self.prod_cache.get(&key) {
            return Ok(p.clone());
        }
        if let Some(p) = self.prod_cache.get(&rev_key) {
            return Ok(p.clone());
        }
        let (x_lo, x_hi) = self.infer_bounds(lhs_e).ok_or_else(|| {
            format!("Unbounded symbolic product: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let (y_lo, y_hi) = self.infer_bounds(rhs_e).ok_or_else(|| {
            format!("Unbounded symbolic product: {:?} * {:?}", lhs_e, rhs_e)
        })?;

        let p = self.fresh_var("mccormick_prod");
        let p_xlo_ylo = x_lo.checked_mul(y_lo).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xhi_yhi = x_hi.checked_mul(y_hi).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xhi_ylo = x_hi.checked_mul(y_lo).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;
        let p_xlo_yhi = x_lo.checked_mul(y_hi).ok_or_else(|| {
            format!("128-bit McCormick envelope overflow: {:?} * {:?}", lhs_e, rhs_e)
        })?;

        let p_lo = p_xlo_ylo
            .min(p_xhi_yhi)
            .min(p_xhi_ylo)
            .min(p_xlo_yhi);
        let p_hi = p_xlo_ylo
            .max(p_xhi_yhi)
            .max(p_xhi_ylo)
            .max(p_xlo_yhi);
        self.set_var_bounds_i128(&p, p_lo, p_hi);
        self.assertions
            .push(format!("(>= {} {})", p, smt_i128(p_lo)));
        self.assertions
            .push(format!("(<= {} {})", p, smt_i128(p_hi)));

        self.assertions.push(format!(
            "(>= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_lo),
            c_rhs,
            smt_i128(y_lo),
            c_lhs,
            smt_i128(p_xlo_ylo)
        ));
        self.assertions.push(format!(
            "(>= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_hi),
            c_rhs,
            smt_i128(y_hi),
            c_lhs,
            smt_i128(p_xhi_yhi)
        ));
        self.assertions.push(format!(
            "(<= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_hi),
            c_rhs,
            smt_i128(y_lo),
            c_lhs,
            smt_i128(p_xhi_ylo)
        ));
        self.assertions.push(format!(
            "(<= {} (- (+ (* {} {}) (* {} {})) {}))",
            p,
            smt_i128(x_lo),
            c_rhs,
            smt_i128(y_hi),
            c_lhs,
            smt_i128(p_xlo_yhi)
        ));

        self.bilinear_obligations
            .push((p.clone(), c_lhs, c_rhs));
        self.prod_cache.insert(key, p.clone());
        Ok(p)
    }

    pub fn lower_sym(&mut self, expr: &SymExpr) -> Result<String, String> {
        match expr {
            SymExpr::Const(v) => Ok(smt_int(*v)),
            SymExpr::Var(n) => {
                if n.starts_with("__f2i_") {
                    let had_bounds = self.var_bounds.contains_key(n);
                    let v = self.declare_var(n);
                    if !had_bounds {
                        let i32_max = i128::from(i32::MAX);
                        self.set_var_bounds_i128(n, 0, i32_max);
                        self.assertions.push(format!("(>= {} 0)", v));
                        self.assertions.push(format!("(<= {} {})", v, smt_i128(i32_max)));
                    }
                    return Ok(v);
                }
                if let Some(se) = self.scalar_exprs.get(n).cloned() {
                    return self.lower_sym(&se);
                }
                if !self.allowed_symbols.contains(n) {
                    return Err(format!(
                        "Unbound symbolic identifier '{}' outside closed contract environment",
                        n
                    ));
                }
                Ok(self.declare_var(n))
            }
            SymExpr::Add(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                Ok(format!("(+ {} {})", ls, rs))
            }
            SymExpr::Sub(l, r) => {
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                Ok(format!("(- {} {})", ls, rs))
            }
            SymExpr::Mul(l, r) => {
                let ul = match l.as_ref() {
                    SymExpr::Var(vn) => self.scalar_exprs.get(vn).cloned().map(Box::new),
                    _ => None,
                };
                let ur = match r.as_ref() {
                    SymExpr::Var(vn) => self.scalar_exprs.get(vn).cloned().map(Box::new),
                    _ => None,
                };
                if ul.is_some() || ur.is_some() {
                    let nl = match ul {
                        Some(v) => v,
                        None => l.clone(),
                    };
                    let nr = match ur {
                        Some(v) => v,
                        None => r.clone(),
                    };
                    return self.lower_sym(&SymExpr::Mul(nl, nr));
                }
                if let SymExpr::Const(c) = **l {
                    let rs = self.lower_sym(r)?;
                    return Ok(format!("(* {} {})", smt_int(c), rs));
                }
                if let SymExpr::Const(c) = **r {
                    let ls = self.lower_sym(l)?;
                    return Ok(format!("(* {} {})", smt_int(c), ls));
                }
                if let SymExpr::Mul(ref il, ref ir) = **l {
                    if let SymExpr::Const(c) = **ir {
                        let rest = self.lower_sym(&SymExpr::Mul(il.clone(), r.clone()))?;
                        return Ok(format!("(* {} {})", smt_int(c), rest));
                    }
                    if il != ir && ir == r {
                        return self.lower_sym(&SymExpr::Mul(
                            il.clone(),
                            Box::new(SymExpr::Mul(ir.clone(), r.clone())),
                        ));
                    }
                }
                if let SymExpr::Mul(ref il, ref ir) = **r {
                    if let SymExpr::Const(c) = **ir {
                        let rest = self.lower_sym(&SymExpr::Mul(l.clone(), il.clone()))?;
                        return Ok(format!("(* {} {})", smt_int(c), rest));
                    }
                }
                let ls = self.lower_sym(l)?;
                let rs = self.lower_sym(r)?;
                self.mccormick_product(l, r, &ls, &rs)
            }
            SymExpr::FloorDiv(n, d) => {
                let ns = self.lower_sym(n)?;
                let (q, _) = self.decompose_euclid(&ns, &format!("{:?}", n), *d)?;
                Ok(q)
            }
            SymExpr::Mod(n, d) => {
                let ns = self.lower_sym(n)?;
                let (_, r) = self.decompose_euclid(&ns, &format!("{:?}", n), *d)?;
                Ok(r)
            }
            SymExpr::SymDiv(n, d) => {
                let (q, _) = self.decompose_sym_euclid(n, d)?;
                Ok(q)
            }
            SymExpr::SymMod(n, d) => {
                let (_, r) = self.decompose_sym_euclid(n, d)?;
                Ok(r)
            }
            SymExpr::CeilDiv(n, d) => {
                let ns = self.lower_sym(n)?;
                let (q, r) = self.decompose_euclid(&ns, &format!("{:?}", n), *d)?;
                Ok(format!("(ite (= {} 0) {} (+ {} 1))", r, q, q))
            }
            SymExpr::AlignUp(e, a) => {
                if *a <= 1 {
                    return self.lower_sym(e);
                }
                let es = self.lower_sym(e)?;
                let (q, r) = self.decompose_euclid(&es, &format!("{:?}", e), *a)?;
                Ok(format!(
                    "(ite (= {} 0) (* {} {}) (* {} (+ {} 1)))",
                    r,
                    smt_int(*a),
                    q,
                    smt_int(*a),
                    q
                ))
            }
            SymExpr::NarrowCast { expr: inner, .. } => self.lower_sym(inner),
            SymExpr::UninterpretedLoad { tensor, index } => {
                let u_key = (tensor.clone(), format!("{:?}", index));
                if let Some(cached) = self.uninterp_cache.get(&u_key) {
                    return Ok(cached.clone());
                }
                let tb = self.contract.tensors.get(tensor).ok_or_else(|| {
                    format!("Unknown indirect index tensor '{}'", tensor)
                })?;
                let dom = tb.index_domain.as_ref().ok_or_else(|| {
                    format!("Missing index_domain contract on indirect tensor '{}'", tensor)
                })?;
                let sym_v = self.fresh_var(&format!("load_{}", tensor));
                let min_e = parse_contract_expr(&dom.min_expr)?;
                let max_e = parse_contract_expr(&dom.max_exclusive_dim)?;
                let min_s = self.lower_sym(&min_e)?;
                let max_s = self.lower_sym(&max_e)?;
                self.assertions.push(format!("(>= {} {})", sym_v, min_s));
                self.assertions.push(format!("(< {} {})", sym_v, max_s));
                self.uninterp_cache.insert(u_key, sym_v.clone());
                Ok(sym_v)
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => {
                let cs = self.lower_bool(cond)?;
                let ts = self.lower_sym(then_val)?;
                let es = self.lower_sym(else_val)?;
                let ite_term = format!("(ite {} {} {})", cs, ts, es);
                if let Some(cached_v) = self.term_alias.get(&ite_term) {
                    return Ok(cached_v.clone());
                }
                let v_ite = self.fresh_var("ite");
                if let Some((lo, hi)) = self.infer_bounds(expr) {
                    self.set_var_bounds_i128(&v_ite, lo, hi);
                }
                self.assertions.push(format!("(= {} {})", v_ite, ite_term));
                self.term_alias.insert(ite_term, v_ite.clone());
                Ok(v_ite)
            }
            SymExpr::BitAnd(_, _) | SymExpr::BitXor(_, _) | SymExpr::UnknownVal(_) => {
                Err(format!("Non-lowerable expression in SMT context: {:?}", expr))
            }
        }
    }

    pub fn lower_bool(&mut self, bexpr: &BoolExpr) -> Result<String, String> {
        match bexpr {
            BoolExpr::Lit(true) => Ok("true".to_string()),
            BoolExpr::Lit(false) => Ok("false".to_string()),
            BoolExpr::Not(a) => Ok(format!("(not {})", self.lower_bool(a)?)),
            BoolExpr::And(l, r) => Ok(format!(
                "(and {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Or(l, r) => Ok(format!(
                "(or {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Xor(l, r) => Ok(format!(
                "(xor {} {})",
                self.lower_bool(l)?,
                self.lower_bool(r)?
            )),
            BoolExpr::Cmp { op, lhs, rhs } => {
                let ls = self.lower_sym(lhs)?;
                let rs = self.lower_sym(rhs)?;
                if *op == CmpOp::Ne {
                    Ok(format!("(not (= {} {}))", ls, rs))
                } else {
                    Ok(format!("({} {} {})", op.as_smt(), ls, rs))
                }
            }
            BoolExpr::Var(v) | BoolExpr::UnknownPred(v) => {
                Err(format!("Unresolved predicate '{}' in SMT context", v))
            }
        }
    }

    fn build_script_body(
        &self,
        logic: Option<&str>,
        timeout_ms: u32,
        extra_assertions: &[String],
        include_exact_products: bool,
    ) -> String {
        let mut s = String::new();
        s.push_str("(reset)\n");
        s.push_str("(set-option :produce-models true)\n");
        s.push_str(&format!("(set-option :timeout {})\n", timeout_ms));
        if let Some(lg) = logic {
            s.push_str(&format!("(set-logic {})\n", lg));
        }
        for v in &self.declared_vars {
            s.push_str(&format!("(declare-const {} Int)\n", v));
        }
        for a in &self.assertions {
            s.push_str(&format!("(assert {})\n", a));
        }
        for ea in extra_assertions {
            s.push_str(&format!("(assert {})\n", ea));
        }
        if include_exact_products {
            for (p, x, y) in &self.bilinear_obligations {
                s.push_str(&format!("(assert (= {} (* {} {})))\n", p, x, y));
            }
        } else {
            for (p, x, y) in &self.bilinear_obligations {
                s.push_str(&format!("(assert (=> (= {} 0) (= {} 0)))\n", x, p));
                s.push_str(&format!("(assert (=> (= {} 0) (= {} 0)))\n", y, p));
                s.push_str(&format!("(assert (=> (= {} 1) (= {} {})))\n", x, p, y));
                s.push_str(&format!("(assert (=> (= {} 1) (= {} {})))\n", y, p, x));
                s.push_str(&format!(
                    "(assert (=> (and (>= {} 1) (>= {} 1)) (and (>= {} {}) (>= {} {}))))\n",
                    x, y, p, x, p, y
                ));
            }
            for i in 0..self.bilinear_obligations.len() {
                for j in (i + 1)..self.bilinear_obligations.len() {
                    let (p1, a1, b1) = &self.bilinear_obligations[i];
                    let (p2, a2, b2) = &self.bilinear_obligations[j];
                    let shared = if b1 == b2 {
                        Some((b1.as_str(), a1.as_str(), a2.as_str()))
                    } else if a1 == a2 {
                        Some((a1.as_str(), b1.as_str(), b2.as_str()))
                    } else if a1 == b2 {
                        Some((a1.as_str(), b1.as_str(), a2.as_str()))
                    } else if b1 == a2 {
                        Some((b1.as_str(), a1.as_str(), b2.as_str()))
                    } else {
                        None
                    };
                    if let Some((yf, x1, x2)) = shared {
                        s.push_str(&format!("(assert (=> (= {} {}) (= {} {})))\n", x1, x2, p1, p2));
                        s.push_str(&format!(
                            "(assert (=> (and (>= {} 1) (>= (- {} {}) 1)) (>= (- {} {}) {})))\n",
                            yf, x1, x2, p1, p2, yf
                        ));
                        s.push_str(&format!(
                            "(assert (=> (and (>= {} 1) (>= (- {} {}) 1)) (>= (- {} {}) {})))\n",
                            yf, x2, x1, p2, p1, yf
                        ));
                    }
                }
            }
        }
        s.push_str("(check-sat)\n");
        s
    }

    pub fn check_sat(
        &self,
        z3: &mut Z3Process,
        extra_assertions: &[String],
        witness_vars: &[&str],
    ) -> Result<SatOutcome, String> {
        let mut query_vars: Vec<String> = self.contract.dim_order.clone();
        for &wv in witness_vars {
            if self.declared_vars.contains(wv) && !query_vars.iter().any(|x| x == wv) {
                query_vars.push(wv.to_string());
            }
        }
        for (_, u_var) in &self.uninterp_cache {
            if !query_vars.contains(u_var) {
                query_vars.push(u_var.clone());
            }
        }
        let mut eval_vars = query_vars.clone();
        for (p, x, y) in &self.bilinear_obligations {
            for term in &[p, x, y] {
                if self.declared_vars.contains(*term) && !eval_vars.contains(*term) {
                    eval_vars.push((*term).clone());
                }
            }
        }

        let saved_transcript_len = z3.transcript.len();
        let lia_script = self.build_script_body(Some("QF_LIA"), 6000, extra_assertions, false);
        let lia_out = z3.execute_script(&lia_script)?;
        let status = match lia_out.first() {
            Some(st) => st.as_str(),
            None => return Ok(SatOutcome::Unknown("Empty Z3 response".to_string())),
        };
        if status == "unsat" {
            return Ok(SatOutcome::Unsat);
        }
        if status != "sat" {
            return Ok(SatOutcome::Unknown(format!("Z3 returned '{}'", status)));
        }

        let gv_cmd = if eval_vars.is_empty() {
            String::new()
        } else {
            format!("(get-value ({}))\n", eval_vars.join(" "))
        };
        let raw_vals = if gv_cmd.is_empty() {
            BTreeMap::new()
        } else {
            let v_lines = z3.execute_script(&gv_cmd)?;
            parse_get_value_output(&v_lines)
        };

        let mut bilinear_exact = true;
        if !self.bilinear_obligations.is_empty() {
            let mut check_terms = Vec::new();
            for (p, x, y) in &self.bilinear_obligations {
                check_terms.push(p.clone());
                check_terms.push(format!("(* {} {})", x, y));
            }
            let prod_lines =
                z3.execute_script(&format!("(get-value ({}))\n", check_terms.join(" ")))?;
            let joined = prod_lines.join(" ");
            let parsed_roots = parse_sexprs(&joined);
            if let Some(SExpr::List(pairs)) = parsed_roots.first() {
                let mut idx = 0usize;
                while idx + 1 < pairs.len() {
                    let pv = match &pairs[idx] {
                        SExpr::List(kv) if kv.len() == 2 => eval_sexpr_int(&kv[1]),
                        _ => None,
                    };
                    let xyv = match &pairs[idx + 1] {
                        SExpr::List(kv) if kv.len() == 2 => eval_sexpr_int(&kv[1]),
                        _ => None,
                    };
                    if pv != xyv {
                        bilinear_exact = false;
                        break;
                    }
                    idx += 2;
                }
            }
        }

        let final_vals = if bilinear_exact {
            raw_vals
        } else {
            z3.transcript.truncate(saved_transcript_len);
            let nia_script = self.build_script_body(None, 3000, extra_assertions, true);
            let nia_out = z3.execute_script(&nia_script)?;
            let nia_status = match nia_out.first() {
                Some(st) => st.as_str(),
                None => return Ok(SatOutcome::Unknown("Empty Z3 QF_NIA response".to_string())),
            };
            if nia_status == "unsat" {
                return Ok(SatOutcome::Unsat);
            }
            if nia_status != "sat" {
                return Ok(SatOutcome::Unknown(format!(
                    "Z3 QF_NIA returned '{}'",
                    nia_status
                )));
            }
            if gv_cmd.is_empty() {
                BTreeMap::new()
            } else {
                let v_lines = z3.execute_script(&gv_cmd)?;
                parse_get_value_output(&v_lines)
            }
        };

        let mut witness = BTreeMap::new();
        for d in &self.contract.dim_order {
            if let Some(&v) = final_vals.get(d) {
                witness.insert(d.clone(), v);
            }
        }
        for &wv in witness_vars {
            if let Some(&v) = final_vals.get(wv) {
                witness.insert(wv.to_string(), v);
            }
        }
        for ((t_name, _), u_var) in &self.uninterp_cache {
            if let Some(&v) = final_vals.get(u_var) {
                witness.insert(format!("load({})", t_name), v);
            }
        }
        Ok(SatOutcome::Sat(witness))
    }

    pub fn minimize_dims(
        &self,
        z3: &mut Z3Process,
        extra_assertions: &[String],
    ) -> Result<Option<BTreeMap<String, i64>>, String> {
        if self.contract.dim_order.is_empty() {
            return Ok(None);
        }
        let mut s = String::new();
        s.push_str("(reset)\n");
        s.push_str("(set-option :produce-models true)\n");
        s.push_str("(set-option :timeout 1500)\n");
        for v in &self.declared_vars {
            s.push_str(&format!("(declare-const {} Int)\n", v));
        }
        for a in &self.assertions {
            s.push_str(&format!("(assert {})\n", a));
        }
        for ea in extra_assertions {
            s.push_str(&format!("(assert {})\n", ea));
        }
        for (p, x, y) in &self.bilinear_obligations {
            s.push_str(&format!("(assert (= {} (* {} {})))\n", p, x, y));
        }
        let sum_term = if self.contract.dim_order.len() == 1 {
            self.contract.dim_order[0].clone()
        } else {
            format!("(+ {})", self.contract.dim_order.join(" "))
        };
        s.push_str(&format!("(minimize {})\n", sum_term));
        s.push_str("(check-sat)\n");

        let out = z3.execute_script(&s)?;
        let status = match out.first() {
            Some(st) => st.as_str(),
            None => return Ok(None),
        };
        if status != "sat" {
            return Ok(None);
        }
        let gv = z3.execute_script(&format!(
            "(get-value ({}))\n",
            self.contract.dim_order.join(" ")
        ))?;
        let vals = parse_get_value_output(&gv);
        let mut sol = BTreeMap::new();
        for d in &self.contract.dim_order {
            match vals.get(d) {
                Some(&v) => {
                    sol.insert(d.clone(), v);
                }
                None => return Ok(None),
            }
        }
        Ok(Some(sol))
    }
}
