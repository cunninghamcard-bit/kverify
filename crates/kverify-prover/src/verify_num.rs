mod witness;
use std::collections::{BTreeMap, BTreeSet};

use crate::verify_mem::build_causal_prefix_guard;
use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{FloatScalarValue, FloatValueDomain, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{CfgInst, CfgProgram, MemKind, SyncKind, Terminator};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{
    subst_bool, subst_sym, BoolExpr, CmpOp, ReduceTopology, SymExpr, ValueExpr,
};
use kverify_middle::model::AnalyzedKernel;

use crate::smt::{f32_bits_to_smt2, SatOutcome, SmtContext, Z3Process};

const NEG_INF: u8 = 1 << 0;
const NEG_FIN: u8 = 1 << 1;
const NEG_ZERO: u8 = 1 << 2;
const POS_ZERO: u8 = 1 << 3;
const POS_FIN: u8 = 1 << 4;
const POS_INF: u8 = 1 << 5;
const NAN_BIT: u8 = 1 << 6;

const ZERO_MASK: u8 = NEG_ZERO | POS_ZERO;
const FINITE_MASK: u8 = NEG_FIN | ZERO_MASK | POS_FIN;
const INF_MASK: u8 = NEG_INF | POS_INF;

const F32_MAX_F64: f64 = f32::MAX as f64;
const F32_MIN_SUB_F64: f64 = 1.401298464324817e-45;
const F32_EXP_HI_LIMIT: f64 = 88.72283172607422;
const F32_EXP_LO_ZERO: f64 = -103.97207641601562;

fn step_f32_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == f32::NEG_INFINITY {
        return -f32::MAX;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    if x > 0.0 {
        f32::from_bits(x.to_bits() + 1)
    } else {
        f32::from_bits(x.to_bits() - 1)
    }
}

fn step_f32_down(x: f32) -> f32 {
    -step_f32_up(-x)
}

fn outward_f32_hi(v: f64) -> (f64, bool) {
    if !v.is_finite() || v > F32_MAX_F64 {
        return (F32_MAX_F64, true);
    }
    let f = v as f32;
    if !f.is_finite() {
        return (F32_MAX_F64, true);
    }
    if f64::from(f) < v {
        let fu = step_f32_up(f);
        if !fu.is_finite() {
            return (F32_MAX_F64, true);
        }
        return (f64::from(fu), false);
    }
    (f64::from(f), false)
}

fn outward_f32_lo(v: f64) -> (f64, bool) {
    if !v.is_finite() || v < -F32_MAX_F64 {
        return (-F32_MAX_F64, true);
    }
    let f = v as f32;
    if !f.is_finite() {
        return (-F32_MAX_F64, true);
    }
    if f64::from(f) > v {
        let fd = step_f32_down(f);
        if !fd.is_finite() {
            return (-F32_MAX_F64, true);
        }
        return (f64::from(fd), false);
    }
    (f64::from(f), false)
}

fn default_bounds_for_bits(bits: u8) -> (f64, f64) {
    let has_neg = (bits & NEG_FIN) != 0;
    let has_zero = (bits & ZERO_MASK) != 0;
    let has_pos = (bits & POS_FIN) != 0;
    match (has_neg, has_zero, has_pos) {
        (true, _, true) => (-F32_MAX_F64, F32_MAX_F64),
        (true, true, false) => (-F32_MAX_F64, 0.0),
        (true, false, false) => (-F32_MAX_F64, -F32_MIN_SUB_F64),
        (false, true, true) => (0.0, F32_MAX_F64),
        (false, false, true) => (F32_MIN_SUB_F64, F32_MAX_F64),
        (false, true, false) => (0.0, 0.0),
        (false, false, false) => (0.0, 0.0),
    }
}

fn bits_from_finite_interval(lo: f64, hi: f64) -> u8 {
    if lo > hi {
        return 0;
    }
    let mut b = 0u8;
    if lo < 0.0 {
        b |= NEG_FIN;
    }
    if lo <= 0.0 && hi >= 0.0 {
        b |= POS_ZERO;
    }
    if hi > 0.0 {
        b |= POS_FIN;
    }
    b
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HazardCause {
    rule_id: &'static str,
    detail: String,
}

#[derive(Debug, Clone)]
struct FpVal {
    bits: u8,
    fin_lo: f64,
    fin_hi: f64,
    pad_neginf_only: bool,
    pad_zero_only: bool,
    ssa_origin: Option<String>,
    negated_of: Option<String>,
    hazard: Option<HazardCause>,
}

impl PartialEq for FpVal {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
            && self.fin_lo.to_bits() == other.fin_lo.to_bits()
            && self.fin_hi.to_bits() == other.fin_hi.to_bits()
            && self.pad_neginf_only == other.pad_neginf_only
            && self.pad_zero_only == other.pad_zero_only
            && self.ssa_origin == other.ssa_origin
            && self.negated_of == other.negated_of
            && self.hazard == other.hazard
    }
}

impl Eq for FpVal {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SramBoolState {
    Unknown,
    ConstTrue,
    ConstFalse,
}

impl FpVal {
    fn unresolved(site: &str) -> Self {
        let mut fv = Self::clean(FINITE_MASK | INF_MASK | NAN_BIT);
        fv.hazard = Some(HazardCause {
            rule_id: "UNRESOLVED_FLOAT_VALUE",
            detail: format!("Unresolved floating value at {site}"),
        });
        fv
    }

    fn approximate(mut self, op: &str) -> Self {
        if self.bits & FINITE_MASK == 0 {
            return self;
        }
        let (lo, hi) = (self.fin_lo, self.fin_hi);
        let error = |v: f64| match op.trim_end_matches("_ftz") {
            "lg2_approx" => v.abs().max(1.0) * 2f64.powi(-22),
            "sqrt_approx" => v.abs() * 2f64.powi(-23),
            "rsqrt_approx" => v.abs() * 2f64.powi(-22),
            "rcp_approx" => (v.abs() * f64::from(f32::EPSILON)).max(F32_MIN_SUB_F64),
            "div_approx" | "div_full" | "ex2_approx" => {
                2.0 * (v.abs() * f64::from(f32::EPSILON)).max(F32_MIN_SUB_F64)
            }
            _ => 0.0,
        };
        let (mut l, under) = outward_f32_lo(lo - error(lo));
        let (mut h, over) = outward_f32_hi(hi + error(hi));
        if under {
            self.bits |= NEG_INF;
        }
        if over {
            self.bits |= POS_INF;
        }
        if !op.starts_with("lg2") {
            if lo >= 0.0 {
                l = l.max(0.0);
            }
            if hi <= 0.0 {
                h = h.min(0.0);
            }
        }
        self.fin_lo = l;
        self.fin_hi = h;
        self.bits |= bits_from_finite_interval(l, h);
        if l <= 0.0 && h >= 0.0 && lo < 0.0 {
            self.bits |= NEG_ZERO;
        }
        self
    }

    fn flush(mut self) -> Self {
        if self.fin_lo.abs().max(self.fin_hi.abs()) < f64::from(f32::MIN_POSITIVE) {
            if self.bits & POS_FIN != 0 {
                self.bits |= POS_ZERO;
            }
            if self.bits & NEG_FIN != 0 {
                self.bits |= NEG_ZERO;
            }
            self.bits &= !(POS_FIN | NEG_FIN);
            self.fin_lo = 0.0;
            self.fin_hi = 0.0;
            return self;
        }
        if self.fin_lo < f64::from(f32::MIN_POSITIVE) && self.fin_hi > -f64::from(f32::MIN_POSITIVE)
        {
            if self.bits & POS_FIN != 0 {
                self.bits |= POS_ZERO;
                self.fin_lo = self.fin_lo.min(0.0);
            }
            if self.bits & NEG_FIN != 0 {
                self.bits |= NEG_ZERO;
                self.fin_hi = self.fin_hi.max(0.0);
            }
        }
        self
    }

    fn clean(bits: u8) -> Self {
        let (lo, hi) = default_bounds_for_bits(bits);
        Self {
            bits,
            fin_lo: lo,
            fin_hi: hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: None,
        }
    }

    fn exact_f32(f: f32) -> Self {
        let b = classify_f64(f64::from(f));
        let (lo, hi) = if f.is_finite() {
            let v = f64::from(f);
            (v, v)
        } else {
            (0.0, 0.0)
        };
        Self {
            bits: b,
            fin_lo: lo,
            fin_hi: hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: None,
        }
    }

    fn with_interval(bits: u8, lo: f64, hi: f64) -> Self {
        let (clo, chi) = if (bits & FINITE_MASK) == 0 {
            (0.0, 0.0)
        } else {
            (lo.max(-F32_MAX_F64), hi.min(F32_MAX_F64))
        };
        Self {
            bits,
            fin_lo: clo,
            fin_hi: chi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: None,
        }
    }

    fn from_domain_with_bounds(
        dom: FloatValueDomain,
        min_abs_bits: Option<u32>,
        max_abs_bits: Option<u32>,
    ) -> Self {
        let cap = match max_abs_bits {
            Some(mb) => f64::from(f32::from_bits(mb)).min(F32_MAX_F64),
            None => F32_MAX_F64,
        };
        let min_pos = match min_abs_bits {
            Some(mb) => f64::from(f32::from_bits(mb)).max(F32_MIN_SUB_F64),
            None => F32_MIN_SUB_F64,
        };
        let mut result = match dom {
            FloatValueDomain::Finite => Self::with_interval(FINITE_MASK, -cap, cap),
            FloatValueDomain::NonNegativeFinite => {
                Self::with_interval(POS_ZERO | POS_FIN, 0.0, cap)
            }
            FloatValueDomain::PositiveFinite => {
                Self::with_interval(POS_FIN, min_pos, cap.max(min_pos))
            }
            FloatValueDomain::LogProb => {
                Self::with_interval(NEG_INF | NEG_FIN | ZERO_MASK, -cap, 0.0)
            }
            FloatValueDomain::MaskedLogit => Self::with_interval(NEG_INF | FINITE_MASK, -cap, cap),
        };
        if min_abs_bits.is_some_and(|bits| f32::from_bits(bits) > 0.0) {
            result.bits &= !ZERO_MASK;
            if result.fin_lo >= 0.0 {
                result.fin_lo = min_pos;
            }
            if result.fin_hi <= 0.0 {
                result.fin_hi = -min_pos;
            }
        }
        result
    }

    fn with_origin(mut self, origin: Option<String>) -> Self {
        self.ssa_origin = origin;
        self
    }

    fn join(&self, other: &Self) -> Self {
        let merged_bits = self.bits | other.bits;
        let has_fin_self = (self.bits & FINITE_MASK) != 0;
        let has_fin_other = (other.bits & FINITE_MASK) != 0;
        let (fin_lo, fin_hi) = match (has_fin_self, has_fin_other) {
            (true, true) => (self.fin_lo.min(other.fin_lo), self.fin_hi.max(other.fin_hi)),
            (true, false) => (self.fin_lo, self.fin_hi),
            (false, true) => (other.fin_lo, other.fin_hi),
            (false, false) => (0.0, 0.0),
        };
        let has_neginf_self = (self.bits & NEG_INF) != 0;
        let has_neginf_other = (other.bits & NEG_INF) != 0;
        let pad_only = match (has_neginf_self, has_neginf_other) {
            (true, true) => self.pad_neginf_only && other.pad_neginf_only,
            (true, false) => self.pad_neginf_only,
            (false, true) => other.pad_neginf_only,
            (false, false) => false,
        };
        let has_zero_self = (self.bits & ZERO_MASK) != 0;
        let has_zero_other = (other.bits & ZERO_MASK) != 0;
        let pad_z_only = match (has_zero_self, has_zero_other) {
            (true, true) => self.pad_zero_only && other.pad_zero_only,
            (true, false) => self.pad_zero_only,
            (false, true) => other.pad_zero_only,
            (false, false) => false,
        };
        let ssa_orig = if self.ssa_origin == other.ssa_origin {
            self.ssa_origin.clone()
        } else {
            None
        };
        let neg_of = if self.negated_of == other.negated_of {
            self.negated_of.clone()
        } else {
            None
        };
        let hz = match (&self.hazard, &other.hazard) {
            (Some(h), _) => Some(h.clone()),
            (None, Some(h)) => Some(h.clone()),
            (None, None) => None,
        };
        Self {
            bits: merged_bits,
            fin_lo,
            fin_hi,
            pad_neginf_only: pad_only,
            pad_zero_only: pad_z_only,
            ssa_origin: ssa_orig,
            negated_of: neg_of,
            hazard: hz,
        }
    }

    fn without_bits(&self, strip: u8) -> Self {
        let nb = self.bits & !strip;
        let mut lo = self.fin_lo;
        let mut hi = self.fin_hi;
        if (nb & FINITE_MASK) == 0 {
            lo = 0.0;
            hi = 0.0;
        } else {
            if (nb & NEG_FIN) == 0 && lo < 0.0 {
                lo = if (nb & ZERO_MASK) != 0 {
                    0.0
                } else {
                    F32_MIN_SUB_F64
                };
            }
            if (nb & POS_FIN) == 0 && hi > 0.0 {
                hi = if (nb & ZERO_MASK) != 0 {
                    0.0
                } else {
                    -F32_MIN_SUB_F64
                };
            }
            if (nb & ZERO_MASK) == 0 {
                if (nb & NEG_FIN) == 0 && lo <= 0.0 {
                    lo = F32_MIN_SUB_F64;
                }
                if (nb & POS_FIN) == 0 && hi >= 0.0 {
                    hi = -F32_MIN_SUB_F64;
                }
            }
        }
        Self {
            bits: nb,
            fin_lo: lo,
            fin_hi: hi,
            pad_neginf_only: if (nb & NEG_INF) == 0 {
                false
            } else {
                self.pad_neginf_only
            },
            pad_zero_only: if (nb & ZERO_MASK) == 0 {
                false
            } else {
                self.pad_zero_only
            },
            ssa_origin: self.ssa_origin.clone(),
            negated_of: self.negated_of.clone(),
            hazard: if (nb & NAN_BIT) == 0 {
                None
            } else {
                self.hazard.clone()
            },
        }
    }
}

fn format_bits(bits: u8) -> String {
    let mut parts = Vec::new();
    if (bits & NEG_INF) != 0 {
        parts.push("-inf");
    }
    if (bits & NEG_FIN) != 0 {
        parts.push("neg");
    }
    if (bits & ZERO_MASK) != 0 {
        parts.push("0");
    }
    if (bits & POS_FIN) != 0 {
        parts.push("pos");
    }
    if (bits & POS_INF) != 0 {
        parts.push("+inf");
    }
    if (bits & NAN_BIT) != 0 {
        parts.push("NaN");
    }
    format!("{{{}}}", parts.join(","))
}

fn classify_f64(v: f64) -> u8 {
    if v.is_nan() {
        NAN_BIT
    } else if v == f64::NEG_INFINITY {
        NEG_INF
    } else if v == f64::INFINITY {
        POS_INF
    } else if v == 0.0 {
        if v.is_sign_negative() {
            NEG_ZERO
        } else {
            POS_ZERO
        }
    } else if v > 0.0 {
        POS_FIN
    } else {
        NEG_FIN
    }
}

pub(crate) fn resolve_scalar_binding<'a>(
    contract: &'a KernelContract,
    pk: &str,
) -> Option<&'a kverify_core::contract::ScalarBinding> {
    let base_pk = match pk.strip_suffix("_byte_0") {
        Some(stripped) => stripped,
        None => pk,
    };
    for cand in [pk, base_pk] {
        if let Some(sb) = contract.scalar_bindings.get(cand) {
            return Some(sb);
        }
        if let Some((_, suffix)) = cand.rsplit_once("_param_") {
            let short_k = format!("param_{}", suffix);
            if let Some(sb) = contract.scalar_bindings.get(&short_k) {
                return Some(sb);
            }
        }
        for (k, sb) in &contract.scalar_bindings {
            if k.ends_with(&format!("_{}", cand)) {
                return Some(sb);
            }
        }
    }
    None
}

pub(crate) fn parse_const_f32(lit: &str) -> Option<f32> {
    let t = lit.trim();
    if t.starts_with("fp_param:") {
        return None;
    }
    if let Some(hex) = t.strip_prefix("0f").or_else(|| t.strip_prefix("0F")) {
        let u = u32::from_str_radix(hex, 16).ok()?;
        return Some(f32::from_bits(u));
    }
    if let Some(hex) = t.strip_prefix("0d").or_else(|| t.strip_prefix("0D")) {
        let u = u64::from_str_radix(hex, 16).ok()?;
        return Some(f64::from_bits(u) as f32);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if hex.len() <= 8 {
            let u = u32::from_str_radix(hex, 16).ok()?;
            return Some(f32::from_bits(u));
        }
        let u = u64::from_str_radix(hex, 16).ok()?;
        return Some(f64::from_bits(u) as f32);
    }
    if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        return Some(f32::NEG_INFINITY);
    }
    if t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("infinity")
    {
        return Some(f32::INFINITY);
    }
    if let Ok(fv) = t.parse::<f32>() {
        return Some(fv);
    }
    None
}

fn parse_float_literal(lit: &str, contract: &KernelContract) -> FpVal {
    let t = lit.trim();
    if let Some(pk) = t.strip_prefix("fp_param:") {
        if let Some(sb) = resolve_scalar_binding(contract, pk) {
            if let Ok(FloatScalarValue::ConstantBits(exact_b)) =
                sb.resolve_f32_value(&contract.dims, pk)
            {
                return FpVal::exact_f32(f32::from_bits(exact_b))
                    .with_origin(Some(format!("fp_param:{}", pk)));
            }
            let dom = match sb.value_domain {
                Some(vd) => vd,
                None => FloatValueDomain::Finite,
            };
            return FpVal::from_domain_with_bounds(dom, sb.min_abs_f32_bits, sb.max_abs_f32_bits)
                .with_origin(Some(format!("fp_param:{}", pk)));
        }
        return FpVal::from_domain_with_bounds(FloatValueDomain::Finite, None, None)
            .with_origin(Some(format!("fp_param:{}", pk)));
    }
    if let Some(f) = parse_const_f32(t) {
        return FpVal::exact_f32(f);
    }
    FpVal::clean(FINITE_MASK)
}

fn fp_neg(a: &FpVal, src_var: Option<String>) -> FpVal {
    let mut r = 0u8;
    if (a.bits & NEG_INF) != 0 {
        r |= POS_INF;
    }
    if (a.bits & NEG_FIN) != 0 {
        r |= POS_FIN;
    }
    if (a.bits & NEG_ZERO) != 0 {
        r |= POS_ZERO;
    }
    if (a.bits & POS_ZERO) != 0 {
        r |= NEG_ZERO;
    }
    if (a.bits & POS_FIN) != 0 {
        r |= NEG_FIN;
    }
    if (a.bits & POS_INF) != 0 {
        r |= NEG_INF;
    }
    if (a.bits & NAN_BIT) != 0 {
        r |= NAN_BIT;
    }
    let (lo, hi) = if (r & FINITE_MASK) != 0 {
        (-a.fin_hi, -a.fin_lo)
    } else {
        (0.0, 0.0)
    };
    FpVal {
        bits: r,
        fin_lo: lo,
        fin_hi: hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: src_var,
        hazard: a.hazard.clone(),
    }
}

fn inherit_or_new(
    a: &FpVal,
    b: Option<&FpVal>,
    new_hz: Option<HazardCause>,
) -> Option<HazardCause> {
    if let Some(h) = &a.hazard {
        return Some(h.clone());
    }
    if let Some(bv) = b {
        if let Some(h) = &bv.hazard {
            return Some(h.clone());
        }
    }
    new_hz
}

fn fp_self_cancel(a: &FpVal, site: &str) -> FpVal {
    let mut r = a.bits & NAN_BIT;
    let inf_hit = (a.bits & INF_MASK) != 0;
    let new_hz = if inf_hit {
        r |= NAN_BIT;
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Indeterminate self-cancellation on infinity-reachable operand {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        None
    };
    if (a.bits & FINITE_MASK) != 0 {
        r |= POS_ZERO;
    }
    FpVal {
        bits: r,
        fin_lo: 0.0,
        fin_hi: 0.0,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, None, new_hz),
    }
}

fn fp_add(a: &FpVal, b: &FpVal, cancel_neg_pair: bool, site: &str) -> FpVal {
    if cancel_neg_pair {
        let mut combined = a.clone();
        if let Some(hz) = inherit_or_new(a, Some(b), None) {
            combined.hazard = Some(hz);
        }
        return fp_self_cancel(&combined, site);
    }

    let inf_clash = ((a.bits & POS_INF) != 0 && (b.bits & NEG_INF) != 0)
        || ((a.bits & NEG_INF) != 0 && (b.bits & POS_INF) != 0);
    let mut r = (a.bits | b.bits) & NAN_BIT;
    let new_hz = if inf_clash {
        r |= NAN_BIT;
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Indeterminate infinity addition/subtraction {} + {} at {}",
                format_bits(a.bits),
                format_bits(b.bits),
                site
            ),
        })
    } else {
        None
    };

    if ((a.bits & POS_INF) != 0 && (b.bits & !NAN_BIT) != 0)
        || ((b.bits & POS_INF) != 0 && (a.bits & !NAN_BIT) != 0)
    {
        if (a.bits & !NEG_INF & !NAN_BIT) != 0 || (b.bits & !NEG_INF & !NAN_BIT) != 0 {
            r |= POS_INF;
        }
    }
    if ((a.bits & NEG_INF) != 0 && (b.bits & !NAN_BIT) != 0)
        || ((b.bits & NEG_INF) != 0 && (a.bits & !NAN_BIT) != 0)
    {
        if (a.bits & !POS_INF & !NAN_BIT) != 0 || (b.bits & !POS_INF & !NAN_BIT) != 0 {
            r |= NEG_INF;
        }
    }

    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & FINITE_MASK) != 0 && (b.bits & FINITE_MASK) != 0 {
        let (lo, ovf_neg) = outward_f32_lo(a.fin_lo + b.fin_lo);
        let (hi, ovf_pos) = outward_f32_hi(a.fin_hi + b.fin_hi);
        if ovf_neg {
            r |= NEG_INF;
        }
        if ovf_pos {
            r |= POS_INF;
        }
        fin_lo = lo;
        fin_hi = hi;
        r |= bits_from_finite_interval(fin_lo, fin_hi);
        if (a.bits & NEG_ZERO) != 0 && (b.bits & NEG_ZERO) != 0 {
            r |= NEG_ZERO;
        }
    }

    let pad_n_only = (r & NEG_INF) != 0
        && ((a.pad_neginf_only && (b.bits & (INF_MASK | NAN_BIT)) == 0 && (r & POS_INF) == 0)
            || (b.pad_neginf_only && (a.bits & (INF_MASK | NAN_BIT)) == 0 && (r & POS_INF) == 0));
    let nonneg_only = (a.bits & (NEG_INF | NEG_FIN | NAN_BIT)) == 0
        && (b.bits & (NEG_INF | NEG_FIN | NAN_BIT)) == 0;
    let pad_z_only = nonneg_only && (r & ZERO_MASK) != 0 && a.pad_zero_only && b.pad_zero_only;
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: pad_n_only,
        pad_zero_only: pad_z_only,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn fp_sub(a: &FpVal, b: &FpVal, same_operand: bool, site: &str) -> FpVal {
    if same_operand {
        return fp_self_cancel(a, site);
    }
    let nb = fp_neg(b, None);
    fp_add(a, &nb, false, site)
}

fn fp_mul(a: &FpVal, b: &FpVal, same_operand: bool, neg_pair: bool, site: &str) -> FpVal {
    if same_operand {
        let mut r = a.bits & NAN_BIT;
        if (a.bits & INF_MASK) != 0 {
            r |= POS_INF;
        }
        let mut fin_hi = 0.0;
        let mut fin_lo = 0.0;
        if (a.bits & FINITE_MASK) != 0 {
            let max_mag = a.fin_lo.abs().max(a.fin_hi.abs());
            let min_mag = if a.fin_lo <= 0.0 && a.fin_hi >= 0.0 {
                0.0
            } else {
                a.fin_lo.abs().min(a.fin_hi.abs())
            };
            let (hi, ovf_pos) = outward_f32_hi(max_mag * max_mag);
            let (lo, _) = outward_f32_lo(min_mag * min_mag);
            if ovf_pos {
                r |= POS_INF;
            }
            fin_hi = hi;
            fin_lo = lo.max(0.0);
            if fin_lo <= 0.0 || (a.bits & ZERO_MASK) != 0 {
                r |= POS_ZERO;
            }
            if fin_hi > 0.0 {
                r |= POS_FIN;
            }
        }
        return FpVal {
            bits: r,
            fin_lo,
            fin_hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: a.hazard.clone(),
        };
    }
    if neg_pair {
        let sq = fp_mul(a, a, true, false, site);
        return fp_neg(&sq, None);
    }

    let zero_inf = ((a.bits & ZERO_MASK) != 0 && (b.bits & INF_MASK) != 0)
        || ((b.bits & ZERO_MASK) != 0 && (a.bits & INF_MASK) != 0);
    let mut r = (a.bits | b.bits) & NAN_BIT;
    let new_hz = if zero_inf {
        r |= NAN_BIT;
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Indeterminate zero-times-infinity product {} * {} at {}",
                format_bits(a.bits),
                format_bits(b.bits),
                site
            ),
        })
    } else {
        None
    };

    let pos_group = POS_ZERO | POS_FIN | POS_INF;
    for i in 0..6 {
        let xa = a.bits & (1 << i);
        if xa == 0 {
            continue;
        }
        for j in 0..6 {
            let yb = b.bits & (1 << j);
            if yb == 0 {
                continue;
            }
            if (xa & FINITE_MASK) != 0 && (yb & FINITE_MASK) != 0 {
                continue;
            }
            let same_sign = ((xa & pos_group) != 0) == ((yb & pos_group) != 0);
            if ((xa & ZERO_MASK) != 0 && (yb & INF_MASK) != 0)
                || ((yb & ZERO_MASK) != 0 && (xa & INF_MASK) != 0)
            {
                r |= NAN_BIT;
            } else if (xa & ZERO_MASK) != 0 || (yb & ZERO_MASK) != 0 {
                r |= if same_sign { POS_ZERO } else { NEG_ZERO };
            } else if (xa & INF_MASK) != 0 || (yb & INF_MASK) != 0 {
                r |= if same_sign { POS_INF } else { NEG_INF };
            }
        }
    }

    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & FINITE_MASK) != 0 && (b.bits & FINITE_MASK) != 0 {
        let p1 = a.fin_lo * b.fin_lo;
        let p2 = a.fin_lo * b.fin_hi;
        let p3 = a.fin_hi * b.fin_lo;
        let p4 = a.fin_hi * b.fin_hi;
        let min_p = p1.min(p2).min(p3).min(p4);
        let max_p = p1.max(p2).max(p3).max(p4);
        let (lo, ovf_neg) = outward_f32_lo(min_p);
        let (hi, ovf_pos) = outward_f32_hi(max_p);
        if ovf_neg {
            r |= NEG_INF;
        }
        if ovf_pos {
            r |= POS_INF;
        }
        fin_lo = lo;
        fin_hi = hi;
        r |= bits_from_finite_interval(fin_lo, fin_hi);
        if (a.bits & ZERO_MASK) != 0 || (b.bits & ZERO_MASK) != 0 {
            if ((a.bits & (NEG_FIN | NEG_ZERO)) != 0 && (b.bits & (POS_FIN | POS_ZERO)) != 0)
                || ((b.bits & (NEG_FIN | NEG_ZERO)) != 0 && (a.bits & (POS_FIN | POS_ZERO)) != 0)
            {
                r |= NEG_ZERO;
            }
            r |= POS_ZERO;
        }
    }

    let pad_n_only = (r & NEG_INF) != 0
        && (r & POS_INF) == 0
        && ((a.pad_neginf_only && b.bits == POS_FIN) || (b.pad_neginf_only && a.bits == POS_FIN));
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: pad_n_only,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn fp_div(a: &FpVal, b: &FpVal, same_operand: bool, site: &str) -> FpVal {
    if same_operand {
        let zero_hit = (a.bits & ZERO_MASK) != 0;
        let inf_hit = (a.bits & INF_MASK) != 0;
        let mut r = a.bits & NAN_BIT;
        let new_hz = if zero_hit || inf_hit {
            r |= NAN_BIT;
            Some(HazardCause {
                rule_id: "IEEE754_INDETERMINATE_NAN",
                detail: format!(
                    "Indeterminate self-division {} / {} at {}",
                    format_bits(a.bits),
                    format_bits(a.bits),
                    site
                ),
            })
        } else {
            None
        };
        let (lo, hi) = if (a.bits & (NEG_FIN | POS_FIN)) != 0 {
            r |= POS_FIN;
            (1.0, 1.0)
        } else {
            (0.0, 0.0)
        };
        return FpVal {
            bits: r,
            fin_lo: lo,
            fin_hi: hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: inherit_or_new(a, None, new_hz),
        };
    }

    let zero_zero = (a.bits & ZERO_MASK) != 0 && (b.bits & ZERO_MASK) != 0;
    let inf_inf = (a.bits & INF_MASK) != 0 && (b.bits & INF_MASK) != 0;
    let div_zero = (b.bits & ZERO_MASK) != 0;
    let mut r = (a.bits | b.bits) & NAN_BIT;
    let new_hz = if zero_zero || inf_inf {
        r |= NAN_BIT;
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Indeterminate division {} / {} at {}",
                format_bits(a.bits),
                format_bits(b.bits),
                site
            ),
        })
    } else if div_zero {
        Some(HazardCause {
            rule_id: "FLOAT_DIVIDE_BY_ZERO",
            detail: format!(
                "Floating-point division by zero-containing divisor {} / {} at {}",
                format_bits(a.bits),
                format_bits(b.bits),
                site
            ),
        })
    } else {
        None
    };

    let pos_group = POS_ZERO | POS_FIN | POS_INF;
    for i in 0..6 {
        let xa = a.bits & (1 << i);
        if xa == 0 {
            continue;
        }
        for j in 0..6 {
            let yb = b.bits & (1 << j);
            if yb == 0 {
                continue;
            }
            let same_sign = ((xa & pos_group) != 0) == ((yb & pos_group) != 0);
            if (yb & ZERO_MASK) != 0 {
                if (xa & ZERO_MASK) != 0 {
                    r |= NAN_BIT;
                } else {
                    r |= if same_sign { POS_INF } else { NEG_INF };
                }
            } else if (xa & INF_MASK) != 0 && (yb & INF_MASK) != 0 {
                r |= NAN_BIT;
            } else if (xa & ZERO_MASK) != 0 || (yb & INF_MASK) != 0 {
                r |= if same_sign { POS_ZERO } else { NEG_ZERO };
            } else if (xa & INF_MASK) != 0 {
                r |= if same_sign { POS_INF } else { NEG_INF };
            }
        }
    }

    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & FINITE_MASK) != 0 && (b.bits & (NEG_FIN | POS_FIN)) != 0 {
        let mut q_min = f64::INFINITY;
        let mut q_max = f64::NEG_INFINITY;
        let mut ovf_pos = false;
        let mut ovf_neg = false;

        if (b.bits & POS_FIN) != 0 && b.fin_hi > 0.0 {
            let blo = b.fin_lo.max(F32_MIN_SUB_F64);
            let bhi = b.fin_hi.max(blo);
            for &num in &[a.fin_lo, a.fin_hi] {
                for &den in &[blo, bhi] {
                    let q = num / den;
                    q_min = q_min.min(q);
                    q_max = q_max.max(q);
                }
            }
        }
        if (b.bits & NEG_FIN) != 0 && b.fin_lo < 0.0 {
            let bhi = b.fin_hi.min(-F32_MIN_SUB_F64);
            let blo = b.fin_lo.min(bhi);
            for &num in &[a.fin_lo, a.fin_hi] {
                for &den in &[blo, bhi] {
                    let q = num / den;
                    q_min = q_min.min(q);
                    q_max = q_max.max(q);
                }
            }
        }
        if q_min <= q_max {
            let (lo, on) = outward_f32_lo(q_min);
            let (hi, op) = outward_f32_hi(q_max);
            ovf_neg = on;
            ovf_pos = op;
            fin_lo = lo;
            fin_hi = hi;
            r |= bits_from_finite_interval(fin_lo, fin_hi);
        }
        if ovf_neg {
            r |= NEG_INF;
        }
        if ovf_pos {
            r |= POS_INF;
        }
    }

    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn narrow_interval(a: &FpVal, op: &str, site: &str) -> FpVal {
    let half = op.starts_with("cvt_f16");
    let (fraction, sub, max) = if half {
        (10, 2f64.powi(-24), 65504.)
    } else {
        (7, 2f64.powi(-133), f64::from(f32::from_bits(0x7f7f0000)))
    };
    let threshold = if op.ends_with("_ftz") {
        sub.max(f64::from(f32::MIN_POSITIVE))
    } else {
        sub
    };
    let ulp = |x: f64| {
        let exponent = ((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023;
        sub.max(2f64.powi(exponent - fraction))
    };
    let mut bits = a.bits;
    let mut lo = (a.fin_lo - ulp(a.fin_lo)).clamp(-max, max);
    let mut hi = (a.fin_hi + ulp(a.fin_hi)).clamp(-max, max);
    if a.bits & POS_FIN != 0 {
        if a.fin_lo <= threshold {
            bits |= POS_ZERO;
            lo = lo.min(0.0)
        }
        if a.fin_hi > max {
            bits |= POS_INF
        }
    }
    if a.bits & NEG_FIN != 0 {
        if a.fin_hi >= -threshold {
            bits |= NEG_ZERO;
            hi = hi.max(0.0)
        }
        if a.fin_lo < -max {
            bits |= NEG_INF
        }
    }
    if bits & NEG_FIN == 0 {
        lo = lo.max(0.)
    }
    if bits & POS_FIN == 0 {
        hi = hi.min(0.)
    }
    if bits & ZERO_MASK != 0 {
        lo = lo.min(0.);
        hi = hi.max(0.)
    }
    let mut result = FpVal::with_interval(bits, lo, hi);
    result.hazard = inherit_or_new(
        a,
        None,
        (a.bits & (INF_MASK | NAN_BIT) != 0).then(|| HazardCause {
            rule_id: "NONFINITE_NARROW_CONVERSION",
            detail: format!("Nonfinite operand of {op} at {site}"),
        }),
    );
    result
}

fn fp_exp(a: &FpVal) -> FpVal {
    let mut r = a.bits & NAN_BIT;
    let mut fin_lo = F32_MAX_F64;
    let mut fin_hi = 0.0f64;
    let mut any_fin = false;
    if (a.bits & NEG_INF) != 0 {
        r |= POS_ZERO;
        fin_lo = 0.0;
        any_fin = true;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
    }
    if (a.bits & FINITE_MASK) != 0 {
        if a.fin_lo <= F32_EXP_LO_ZERO {
            r |= POS_ZERO;
            fin_lo = 0.0;
            any_fin = true;
        } else if a.fin_lo <= F32_EXP_HI_LIMIT {
            let (lo, _) = outward_f32_lo(a.fin_lo.exp());
            fin_lo = fin_lo.min(lo.max(0.0));
            if fin_lo == 0.0 {
                r |= POS_ZERO;
            } else {
                r |= POS_FIN;
            }
            any_fin = true;
        }
        if a.fin_hi > F32_EXP_HI_LIMIT {
            r |= POS_INF;
            if a.fin_lo <= F32_EXP_HI_LIMIT {
                r |= POS_FIN;
                fin_hi = F32_MAX_F64;
                any_fin = true;
            }
        } else {
            let (hi, ovf) = outward_f32_hi(a.fin_hi.exp());
            if ovf {
                r |= POS_INF;
                fin_hi = F32_MAX_F64;
            } else {
                fin_hi = fin_hi.max(hi);
            }
            if fin_hi > 0.0 {
                r |= POS_FIN;
            } else {
                r |= POS_ZERO;
            }
            any_fin = true;
        }
    }
    if !any_fin || fin_lo > fin_hi {
        fin_lo = 0.0;
        fin_hi = 0.0;
    }
    let pad_z = a.pad_neginf_only
        && (a.bits & FINITE_MASK) != 0
        && a.fin_lo > F32_EXP_LO_ZERO
        && (r & ZERO_MASK) != 0;
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: pad_z,
        ssa_origin: None,
        negated_of: None,
        hazard: a.hazard.clone(),
    }
}

fn fp_log(a: &FpVal, site: &str, op: &str) -> FpVal {
    let logarithm = |x: f64| match op {
        "log10" => x.log10(),
        "log2" | "lg2_approx" | "lg2_approx_ftz" => x.log2(),
        _ => x.ln(),
    };
    let has_neg = (a.bits & (NEG_INF | NEG_FIN)) != 0;
    let has_zero = (a.bits & ZERO_MASK) != 0;
    let mut r = a.bits & NAN_BIT;
    if has_neg {
        r |= NAN_BIT;
    }
    if has_zero {
        r |= NEG_INF;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
    }
    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & POS_FIN) != 0 {
        let pos_lo = a.fin_lo.max(F32_MIN_SUB_F64);
        let pos_hi = a.fin_hi.max(pos_lo);
        let (lo, _) = outward_f32_lo(logarithm(pos_lo));
        let (hi, _) = outward_f32_hi(logarithm(pos_hi));
        fin_lo = lo;
        fin_hi = hi;
        r |= bits_from_finite_interval(fin_lo, fin_hi);
    }
    let new_hz = if has_neg {
        Some(HazardCause {
            rule_id: "DOMAIN_VIOLATION_NAN",
            detail: format!(
                "Logarithm applied to negative domain {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else if has_zero {
        Some(HazardCause {
            rule_id: "FLOAT_DIVIDE_BY_ZERO",
            detail: format!(
                "Logarithm applied to zero pole {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        None
    };
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, None, new_hz),
    }
}

fn fp_sqrt(a: &FpVal, site: &str) -> FpVal {
    let has_neg = (a.bits & (NEG_INF | NEG_FIN)) != 0;
    let mut r = a.bits & NAN_BIT;
    if has_neg {
        r |= NAN_BIT;
    }
    if (a.bits & ZERO_MASK) != 0 {
        r |= POS_ZERO;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
    }
    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & (ZERO_MASK | POS_FIN)) != 0 {
        let pos_lo = a.fin_lo.max(0.0);
        let pos_hi = a.fin_hi.max(pos_lo);
        let (lo, _) = outward_f32_lo(pos_lo.sqrt());
        let (hi, _) = outward_f32_hi(pos_hi.sqrt());
        fin_lo = lo.max(0.0);
        fin_hi = hi;
        if (a.bits & POS_FIN) != 0 && fin_hi > 0.0 {
            r |= POS_FIN;
        }
    }
    let new_hz = if has_neg {
        Some(HazardCause {
            rule_id: "DOMAIN_VIOLATION_NAN",
            detail: format!(
                "Square-root applied to negative-reachable domain {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        None
    };
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, None, new_hz),
    }
}

fn fp_rsqrt(a: &FpVal, site: &str) -> FpVal {
    let has_neg = (a.bits & (NEG_INF | NEG_FIN)) != 0;
    let has_zero = (a.bits & ZERO_MASK) != 0;
    let mut r = a.bits & NAN_BIT;
    if has_neg {
        r |= NAN_BIT;
    }
    if has_zero {
        r |= POS_INF;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_ZERO;
    }
    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & POS_FIN) != 0 {
        let pos_lo = a.fin_lo.max(F32_MIN_SUB_F64);
        let pos_hi = a.fin_hi.max(pos_lo);
        let (lo, _) = outward_f32_lo(1.0 / pos_hi.sqrt());
        let (hi, _) = outward_f32_hi(1.0 / pos_lo.sqrt());
        fin_lo = if (r & POS_ZERO) != 0 {
            0.0
        } else {
            lo.max(0.0)
        };
        fin_hi = hi;
        r |= POS_FIN;
    }
    let new_hz = if has_neg {
        Some(HazardCause {
            rule_id: "DOMAIN_VIOLATION_NAN",
            detail: format!(
                "Reciprocal square-root applied to negative-reachable domain {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else if has_zero {
        Some(HazardCause {
            rule_id: "FLOAT_DIVIDE_BY_ZERO",
            detail: format!(
                "Reciprocal square-root applied to zero pole {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        None
    };
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, None, new_hz),
    }
}

fn fp_minmax(a: &FpVal, b: &FpVal, is_max: bool) -> FpVal {
    let order = [NEG_INF, NEG_FIN, NEG_ZERO, POS_ZERO, POS_FIN, POS_INF];
    let mut r = (a.bits | b.bits) & NAN_BIT;
    for (ia, &xa) in order.iter().enumerate() {
        if (a.bits & xa) == 0 {
            continue;
        }
        for (ib, &yb) in order.iter().enumerate() {
            if (b.bits & yb) == 0 {
                continue;
            }
            if is_max {
                r |= if ia >= ib { xa } else { yb };
            } else {
                r |= if ia <= ib { xa } else { yb };
            }
        }
    }
    let a_fin = (a.bits & FINITE_MASK) != 0;
    let b_fin = (b.bits & FINITE_MASK) != 0;
    let (fin_lo, fin_hi) = if (r & FINITE_MASK) == 0 {
        (0.0, 0.0)
    } else {
        match (a_fin, b_fin, is_max) {
            (true, true, true) => {
                let lo = if (a.bits & NEG_INF) != 0 && (b.bits & NEG_INF) != 0 {
                    a.fin_lo.min(b.fin_lo)
                } else if (a.bits & NEG_INF) != 0 {
                    b.fin_lo.min(a.fin_lo)
                } else if (b.bits & NEG_INF) != 0 {
                    a.fin_lo.min(b.fin_lo)
                } else {
                    a.fin_lo.max(b.fin_lo)
                };
                (lo, a.fin_hi.max(b.fin_hi))
            }
            (true, true, false) => {
                let hi = if (a.bits & POS_INF) != 0 || (b.bits & POS_INF) != 0 {
                    a.fin_hi.max(b.fin_hi)
                } else {
                    a.fin_hi.min(b.fin_hi)
                };
                (a.fin_lo.min(b.fin_lo), hi)
            }
            (true, false, _) => (a.fin_lo, a.fin_hi),
            (false, true, _) => (b.fin_lo, b.fin_hi),
            (false, false, _) => (0.0, 0.0),
        }
    };
    let has_neginf = (r & NEG_INF) != 0;
    let pad_only = has_neginf
        && (((a.bits & NEG_INF) == 0 || a.pad_neginf_only)
            && ((b.bits & NEG_INF) == 0 || b.pad_neginf_only));
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: pad_only,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), None),
    }
}

fn fp_vreduce_sum(a: &FpVal, lanes: f64, site: &str) -> FpVal {
    let inf_clash = (a.bits & POS_INF) != 0 && (a.bits & NEG_INF) != 0;
    let mut r = a.bits & (NAN_BIT | INF_MASK);
    let new_hz = if inf_clash {
        r |= NAN_BIT;
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Indeterminate infinity clash inside vector sum reduction {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        None
    };
    let mut fin_lo = 0.0;
    let mut fin_hi = 0.0;
    if (a.bits & FINITE_MASK) != 0 {
        let (lo, ovf_neg) = outward_f32_lo(a.fin_lo * lanes);
        let (hi, ovf_pos) = outward_f32_hi(a.fin_hi * lanes);
        if ovf_neg {
            r |= NEG_INF;
        }
        if ovf_pos {
            r |= POS_INF;
        }
        if ovf_neg && ovf_pos {
            r |= NAN_BIT;
        }
        fin_lo = lo;
        fin_hi = hi;
        r |= bits_from_finite_interval(fin_lo, fin_hi);
    }
    let final_hz = if (r & NAN_BIT) != 0 && new_hz.is_none() && a.hazard.is_none() {
        Some(HazardCause {
            rule_id: "IEEE754_INDETERMINATE_NAN",
            detail: format!(
                "Opposite-sign overflow inside vector sum reduction {} at {}",
                format_bits(a.bits),
                site
            ),
        })
    } else {
        new_hz
    };
    FpVal {
        bits: r,
        fin_lo,
        fin_hi,
        pad_neginf_only: false,
        pad_zero_only: false,
        ssa_origin: None,
        negated_of: None,
        hazard: inherit_or_new(a, None, final_hz),
    }
}

fn sram_key(buffer: &str, off: &SymExpr, epoch: usize) -> String {
    match off {
        SymExpr::Const(c) => format!("{}@{}", buffer, c),
        _ => format!("{}@ep{}", buffer, epoch),
    }
}

struct EvalState<'a> {
    zero_writes: BTreeSet<String>,
    arch: &'a HardwareSpec,
    contract: &'a KernelContract,
    smt_ctx: Option<SmtContext<'a>>,
    sym_defs: BTreeMap<String, SymExpr>,
    val_defs: BTreeMap<String, ValueExpr>,
    phi_regs: BTreeSet<String>,
    reg_env: BTreeMap<String, FpVal>,
    sram_env: BTreeMap<String, FpVal>,
    sram_bool: BTreeMap<String, SramBoolState>,
    reg_warp0_mask: BTreeMap<String, BTreeSet<i64>>,
    nonzero_addresses: BTreeMap<(String, usize), BTreeSet<i64>>,
}

fn resolve_raw_sym<'b>(mut e: &'b SymExpr, sym_defs: &'b BTreeMap<String, SymExpr>) -> &'b SymExpr {
    for _ in 0..16 {
        match e {
            SymExpr::SignExt { expr: inner, .. }
            | SymExpr::ZeroExt { expr: inner, .. }
            | SymExpr::TruncBits { expr: inner, .. } => {
                e = inner;
            }
            SymExpr::Var(vn) => match sym_defs.get(vn) {
                Some(next) if next != e => {
                    e = next;
                }
                _ => break,
            },
            _ => break,
        }
    }
    e
}

impl<'a> EvalState<'a> {
    fn resolve_sym(&self, expr: &SymExpr, depth: usize) -> SymExpr {
        if depth > 16 {
            return expr.clone();
        }
        match expr {
            SymExpr::Var(v) => match self.sym_defs.get(v) {
                Some(inner) if inner != expr => self.resolve_sym(inner, depth + 1),
                _ => expr.clone(),
            },
            SymExpr::Add(l, r) => SymExpr::add(
                self.resolve_sym(l, depth + 1),
                self.resolve_sym(r, depth + 1),
            ),
            SymExpr::Sub(l, r) => SymExpr::sub(
                self.resolve_sym(l, depth + 1),
                self.resolve_sym(r, depth + 1),
            ),
            SymExpr::Mul(l, r) => SymExpr::mul(
                self.resolve_sym(l, depth + 1),
                self.resolve_sym(r, depth + 1),
            ),
            SymExpr::TruncBits { expr: inner, bits } => {
                SymExpr::trunc_bits(self.resolve_sym(inner, depth + 1), *bits)
            }
            SymExpr::ZeroExt { expr: inner, bits } => {
                SymExpr::zero_ext(self.resolve_sym(inner, depth + 1), *bits)
            }
            SymExpr::SignExt { expr: inner, bits } => {
                SymExpr::sign_ext(self.resolve_sym(inner, depth + 1), *bits)
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => SymExpr::Ite {
                cond: cond.clone(),
                then_val: Box::new(self.resolve_sym(then_val, depth + 1)),
                else_val: Box::new(self.resolve_sym(else_val, depth + 1)),
            },
            other => other.clone(),
        }
    }

    fn infer_unbounded_max_floor(expr: &SymExpr) -> Option<i128> {
        match expr {
            SymExpr::Const(c) => Some(i128::from(*c)),
            SymExpr::Add(l, r) => {
                let fl = Self::infer_unbounded_max_floor(l)?;
                let fr = Self::infer_unbounded_max_floor(r)?;
                fl.checked_add(fr)
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => match cond.as_ref() {
                BoolExpr::Cmp { op, lhs, rhs } => {
                    let tv = then_val.as_ref();
                    let ev = else_val.as_ref();
                    let then_floor = if (*op == CmpOp::Ge || *op == CmpOp::Gt) && lhs.as_ref() == tv
                    {
                        let rf = Self::infer_unbounded_max_floor(rhs)?;
                        Some(if *op == CmpOp::Gt { rf + 1 } else { rf })
                    } else if (*op == CmpOp::Le || *op == CmpOp::Lt) && rhs.as_ref() == tv {
                        let lf = Self::infer_unbounded_max_floor(lhs)?;
                        Some(if *op == CmpOp::Lt { lf + 1 } else { lf })
                    } else {
                        Self::infer_unbounded_max_floor(tv)
                    };
                    let else_floor = Self::infer_unbounded_max_floor(ev);
                    match (then_floor, else_floor) {
                        (Some(tf), Some(ef)) => Some(tf.min(ef)),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_from_int(&self, se: &SymExpr) -> FpVal {
        let resolved = self.resolve_sym(se, 0);
        if let Some(ctx) = &self.smt_ctx {
            if let Some((lo, hi)) = ctx.infer_bounds(&resolved) {
                let (flo, ovf_l) = outward_f32_lo(lo as f64);
                let (fhi, ovf_h) = outward_f32_hi(hi as f64);
                let mut b = bits_from_finite_interval(flo, fhi);
                if lo >= 1 {
                    b = POS_FIN;
                } else if lo == 0 && hi == 0 {
                    b = POS_ZERO;
                } else if lo >= 0 {
                    b = POS_ZERO | POS_FIN;
                } else if hi <= -1 {
                    b = NEG_FIN;
                } else if hi <= 0 {
                    b = NEG_FIN | POS_ZERO;
                }
                if ovf_l {
                    b |= NEG_INF;
                }
                if ovf_h {
                    b |= POS_INF;
                }
                return FpVal::with_interval(b, flo, fhi);
            }
        }
        if let Some(floor_lo) = Self::infer_unbounded_max_floor(&resolved) {
            if floor_lo >= 1 {
                return FpVal::with_interval(
                    POS_FIN,
                    (floor_lo as f64).min(F32_MAX_F64),
                    F32_MAX_F64,
                );
            }
            if floor_lo >= 0 {
                return FpVal::with_interval(POS_ZERO | POS_FIN, 0.0, F32_MAX_F64);
            }
        }
        FpVal::clean(FINITE_MASK)
    }

    fn lookup_reg(
        &self,
        name: &str,
        overrides: &BTreeMap<String, FpVal>,
        memo: &mut BTreeMap<String, FpVal>,
        depth: usize,
    ) -> FpVal {
        if let Some(ov) = overrides.get(name) {
            return ov.clone().with_origin(Some(name.to_string()));
        }
        if !overrides.is_empty() && depth < 24 && !self.phi_regs.contains(name) {
            if let Some(cached) = memo.get(name) {
                return cached.clone();
            }
            if let Some(ve) = self.val_defs.get(name) {
                let mut computed = self.eval_val(ve, 0, overrides, memo, name, depth + 1);
                if computed.ssa_origin.is_none() {
                    computed.ssa_origin = Some(name.to_string());
                }
                memo.insert(name.to_string(), computed.clone());
                return computed;
            }
        }
        if let Some(fv) = self.reg_env.get(name) {
            let mut out = fv.clone();
            if out.ssa_origin.is_none() {
                out.ssa_origin = Some(name.to_string());
            }
            return out;
        }
        match self.sym_defs.get(name) {
            Some(SymExpr::Var(alias)) if alias != name && depth < 16 => {
                return self.lookup_reg(alias, overrides, memo, depth + 1);
            }
            _ => {}
        }
        if let Some(db) = self.contract.dims.get(name) {
            if db.min_val >= 1 {
                return FpVal::with_interval(POS_FIN, db.min_val as f64, db.max_val as f64)
                    .with_origin(Some(name.to_string()));
            }
            return FpVal::with_interval(POS_ZERO | POS_FIN, 0.0, db.max_val as f64)
                .with_origin(Some(name.to_string()));
        }
        FpVal::unresolved(name).with_origin(Some(name.to_string()))
    }

    fn eval_val(
        &self,
        ve: &ValueExpr,
        epoch: usize,
        overrides: &BTreeMap<String, FpVal>,
        memo: &mut BTreeMap<String, FpVal>,
        site: &str,
        depth: usize,
    ) -> FpVal {
        if depth > 24 {
            return FpVal::unresolved(site);
        }
        match ve {
            ValueExpr::Bits { ty, value, .. } if ty == "B32" => {
                FpVal::exact_f32(f32::from_bits(*value as u32))
            }
            ValueExpr::Bits { value: 0, .. } if matches!(ve,ValueExpr::Bits{ty,..} if !ty.starts_with('I')) => {
                FpVal::exact_f32(0.0)
            }
            ValueExpr::Bits { ty, value, .. } if ty == "BF16" => {
                FpVal::exact_f32(f32::from_bits((*value as u32) << 16))
            }
            ValueExpr::Bits { ty, value, .. }
                if ty == "F64" && f64::from_bits(*value).is_finite() =>
            {
                FpVal::clean(FINITE_MASK)
            }
            ValueExpr::Bits { ty, value, .. } if ty == "F16" && (value & 0x7c00) != 0x7c00 => {
                FpVal::with_interval(FINITE_MASK, -65504., 65504.)
            }
            ValueExpr::Bits { .. } => FpVal::unresolved(site),
            ValueExpr::F32(lit) => parse_float_literal(lit, self.contract),
            ValueExpr::Var(rn) => self.lookup_reg(rn, overrides, memo, depth + 1),
            ValueExpr::FromInt(se, ..) => self.eval_from_int(se),
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                if let Some(tb) = self.contract.tensors.get(tensor) {
                    let dom = match tb.value_domain {
                        Some(vd) => vd,
                        None => FloatValueDomain::Finite,
                    };
                    return FpVal::from_domain_with_bounds(
                        dom,
                        tb.min_abs_f32_bits,
                        tb.max_abs_f32_bits,
                    );
                }
                let k_exact = sram_key(tensor, byte_offset, epoch);
                if let Some(sv) = self.sram_env.get(&k_exact) {
                    let mut out = sv.clone();
                    out.ssa_origin = None;
                    out.negated_of = None;
                    return out;
                }
                let k_ep = format!("{}@ep{}", tensor, epoch);
                if let Some(sv) = self.sram_env.get(&k_ep) {
                    let mut out = sv.clone();
                    out.ssa_origin = None;
                    out.negated_of = None;
                    return out;
                }
                FpVal::clean(FINITE_MASK)
            }
            ValueExpr::Unary { op, arg } => {
                let av = self.eval_val(arg, epoch, overrides, memo, site, depth + 1);
                let (tag, _) = rounding(op.strip_suffix("_sat").map_or(op.as_str(), |s| s));
                let av = if tag.ends_with("_ftz") {
                    av.flush()
                } else {
                    av
                };
                let tag = if tag.starts_with("cvt_f16") || tag.starts_with("cvt_bf16") {
                    tag
                } else {
                    op.as_str()
                };
                let exact_exp = op == "ex2_approx_ftz" && av.bits & !ZERO_MASK == 0;
                let result = match tag {
                    "copy" | "initial_read" | "vbrc" | "vbroadcast" => av,
                    tag if tag.starts_with("modified_read_")
                        && matches!(arg.as_ref(),ValueExpr::Input{tensor,..} if self.zero_writes.contains(tensor)) =>
                    {
                        av.join(&FpVal::exact_f32(0.))
                    }
                    "ext_bf16" | "ext_f16" => {
                        let mut extended = av;
                        let max = if op == "ext_f16" {
                            65504.0
                        } else {
                            f64::from(f32::from_bits(0x7f7f0000))
                        };
                        extended.fin_lo = extended.fin_lo.max(-max);
                        extended.fin_hi = extended.fin_hi.min(max);
                        extended
                    }
                    "ceil" | "ceil_ftz" => FpVal {
                        fin_lo: av.fin_lo.ceil(),
                        fin_hi: av.fin_hi.ceil(),
                        bits: av.bits | if av.bits & NEG_FIN != 0 { NEG_ZERO } else { 0 },
                        ..av
                    },
                    "neg" | "neg_ftz" => {
                        let src_v = match arg.as_ref() {
                            ValueExpr::Var(rn) => match &av.ssa_origin {
                                Some(orig) => Some(orig.clone()),
                                None => Some(rn.clone()),
                            },
                            _ => av.ssa_origin.clone(),
                        };
                        fp_neg(&av, src_v)
                    }
                    "abs" | "abs_ftz" => {
                        let mut r = av.bits & (POS_ZERO | POS_FIN | POS_INF | NAN_BIT);
                        if (av.bits & NEG_ZERO) != 0 {
                            r |= POS_ZERO;
                        }
                        if (av.bits & NEG_FIN) != 0 {
                            r |= POS_FIN;
                        }
                        if (av.bits & NEG_INF) != 0 {
                            r |= POS_INF;
                        }
                        let (lo, hi) = if (av.bits & FINITE_MASK) != 0 {
                            let min_m = if av.fin_lo <= 0.0 && av.fin_hi >= 0.0 {
                                0.0
                            } else {
                                av.fin_lo.abs().min(av.fin_hi.abs())
                            };
                            let max_m = av.fin_lo.abs().max(av.fin_hi.abs());
                            (min_m, max_m)
                        } else {
                            (0.0, 0.0)
                        };
                        FpVal {
                            bits: r,
                            fin_lo: lo,
                            fin_hi: hi,
                            pad_neginf_only: false,
                            pad_zero_only: false,
                            ssa_origin: None,
                            negated_of: None,
                            hazard: av.hazard,
                        }
                    }
                    "sin_approx" | "sin_approx_ftz" | "cos_approx" | "cos_approx_ftz" => {
                        if av.bits & (NAN_BIT | INF_MASK) != 0
                            || av.fin_lo.abs().max(av.fin_hi.abs()) > 100.0 * std::f64::consts::PI
                        {
                            FpVal::unresolved(site)
                        } else {
                            let bound = 1.0 + 2f64.powi(-14);
                            FpVal {
                                hazard: av.hazard,
                                ..FpVal::with_interval(FINITE_MASK, -bound, bound)
                            }
                        }
                    }
                    "exp" | "vexp" => fp_exp(&av),
                    "exp2" | "exp10" => {
                        let mut scaled = av;
                        let factor = if op == "exp2" {
                            std::f64::consts::LN_2
                        } else {
                            std::f64::consts::LN_10
                        };
                        scaled.fin_lo = outward_f32_lo(scaled.fin_lo * factor).0;
                        scaled.fin_hi = outward_f32_hi(scaled.fin_hi * factor).0;
                        fp_exp(&scaled)
                    }
                    "ex2_approx" | "ex2_approx_ftz" => {
                        let ln2 = std::f64::consts::LN_2;
                        let mut scaled = av;
                        if exact_exp {
                            FpVal {
                                hazard: scaled.hazard,
                                ..FpVal::exact_f32(1.0)
                            }
                        } else {
                            scaled.fin_lo *= ln2;
                            scaled.fin_hi *= ln2;
                            fp_exp(&scaled)
                        }
                    }
                    "ln" | "log2" | "log10" | "vln" | "lg2_approx" | "lg2_approx_ftz" => {
                        let mut arg_in = av.clone();
                        if op.ends_with("_ftz")
                            && (arg_in.bits & POS_FIN) != 0
                            && arg_in.fin_lo < 1.1754943508222875e-38
                        {
                            arg_in.bits |= POS_ZERO;
                        }
                        fp_log(&arg_in, site, op)
                    }
                    "sqrt" | "sqrt_approx" | "sqrt_approx_ftz" | "sqrt_ftz" | "vsqrt" => {
                        fp_sqrt(&av, site)
                    }
                    "rsqrt" | "vrsqrt" | "rsqrt_approx" | "rsqrt_approx_ftz" => {
                        let mut arg_in = av.clone();
                        if op.ends_with("_ftz")
                            && (arg_in.bits & POS_FIN) != 0
                            && arg_in.fin_lo < 1.1754943508222875e-38
                        {
                            arg_in.bits |= POS_ZERO;
                        }
                        fp_rsqrt(&arg_in, site)
                    }
                    "cvt_bf16" | "cvt_f16" | "cvt_bf16_ftz" | "cvt_f16_ftz" => {
                        narrow_interval(&av, tag, site)
                    }
                    "rcp" | "rcp_approx" | "rcp_approx_ftz" | "rcp_ftz" => {
                        let one = FpVal::exact_f32(1.0);
                        fp_div(&one, &av, false, site)
                    }
                    "varange" => FpVal::with_interval(POS_ZERO | POS_FIN, 0.0, F32_MAX_F64),
                    s if s == "vreduce_max"
                        || s == "shfl_reduce"
                        || s.starts_with("shfl_bfly:") =>
                    {
                        let mut cur = av;
                        cur.ssa_origin = None;
                        cur.negated_of = None;
                        if cur.pad_neginf_only && (cur.bits & FINITE_MASK) != 0 {
                            cur = cur.without_bits(NEG_INF);
                        }
                        if cur.pad_zero_only && (cur.bits & POS_FIN) != 0 {
                            cur = cur.without_bits(ZERO_MASK);
                        }
                        cur
                    }
                    "vreduce_sum" => {
                        fp_vreduce_sum(&av, self.arch.vector_repeat_bytes as f64, site)
                    }
                    "trunc_fp8_e4m3" => {
                        if (av.bits & INF_MASK) != 0 {
                            FpVal {
                                bits: (av.bits & !INF_MASK) | NAN_BIT,
                                fin_lo: av.fin_lo,
                                fin_hi: av.fin_hi,
                                pad_neginf_only: false,
                                pad_zero_only: false,
                                ssa_origin: None,
                                negated_of: None,
                                hazard: inherit_or_new(
                                    &av,
                                    None,
                                    Some(HazardCause {
                                        rule_id: "DOMAIN_VIOLATION_NAN",
                                        detail: format!(
                                            "Non-saturating conversion of infinity {} to FP8 E4M3 produces NaN at {}",
                                            format_bits(av.bits),
                                            site
                                        ),
                                    }),
                                ),
                            }
                        } else {
                            let mut out = av;
                            out.ssa_origin = None;
                            out.negated_of = None;
                            out
                        }
                    }
                    s if s.starts_with("atomic_") => av,
                    _ => FpVal::unresolved(op),
                };
                let result = if exact_exp {
                    result
                } else if op.contains("_approx") || op.starts_with("div_full") {
                    result.approximate(op)
                } else {
                    result
                };
                if op.ends_with("_sat") && tag.starts_with("cvt_") {
                    let mut clamped = FpVal::with_interval(POS_ZERO | POS_FIN, 0., 1.);
                    clamped.hazard = result.hazard;
                    clamped
                } else if tag.ends_with("_ftz") {
                    result.flush()
                } else {
                    result
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                if op == "fma" || op == "fma_ftz" {
                    if let ValueExpr::Binary {
                        op: pair_op,
                        lhs: a_e,
                        rhs: b_e,
                        ..
                    } = lhs.as_ref()
                    {
                        if pair_op == "fma_pair" {
                            let av = self.eval_val(a_e, epoch, overrides, memo, site, depth + 1);
                            let bv = self.eval_val(b_e, epoch, overrides, memo, site, depth + 1);
                            let cv = self.eval_val(rhs, epoch, overrides, memo, site, depth + 1);
                            let same_ab = a_e == b_e
                                || (av.ssa_origin.is_some() && av.ssa_origin == bv.ssa_origin);
                            let prod = fp_mul(&av, &bv, same_ab, false, site);
                            return fp_add(&prod, &cv, false, site);
                        }
                    }
                }
                let lv = self.eval_val(lhs, epoch, overrides, memo, site, depth + 1);
                let rv = self.eval_val(rhs, epoch, overrides, memo, site, depth + 1);
                let (lv, rv) = if op.ends_with("_ftz") {
                    (lv.flush(), rv.flush())
                } else {
                    (lv, rv)
                };
                let same_ssa =
                    lhs == rhs || (lv.ssa_origin.is_some() && lv.ssa_origin == rv.ssa_origin);
                let neg_pair = (lv.ssa_origin.is_some() && lv.ssa_origin == rv.negated_of)
                    || (rv.ssa_origin.is_some() && rv.ssa_origin == lv.negated_of);
                let result = match op.as_str() {
                    "pad_merge" => {
                        let mut joined = lv.join(&rv);
                        joined.ssa_origin = None;
                        joined.negated_of = None;
                        if (lv.bits & NEG_INF) == 0
                            && (rv.bits & NEG_INF) != 0
                            && (lv.bits & FINITE_MASK) != 0
                        {
                            joined.pad_neginf_only = true;
                        }
                        joined
                    }
                    "vec_pack" => {
                        let mut joined = lv.join(&rv);
                        joined.ssa_origin = None;
                        joined.negated_of = None;
                        joined
                    }
                    "add" | "add_ftz" | "vadd" | "fadd" | "atomic_add_f32"
                    | "atomic_add_f32_ftz" => {
                        let disjoint_zero = if op == "add" || op == "vadd" {
                            match (lhs.as_ref(), rhs.as_ref()) {
                                (ValueExpr::Var(la), ValueExpr::Var(rb)) => {
                                    match (self.reg_warp0_mask.get(la), self.reg_warp0_mask.get(rb))
                                    {
                                        (Some(ma), Some(mb)) => ma.is_disjoint(mb),
                                        _ => false,
                                    }
                                }
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if disjoint_zero {
                            let mut joined = lv.join(&rv);
                            joined.ssa_origin = None;
                            joined.negated_of = None;
                            joined
                        } else {
                            fp_add(&lv, &rv, neg_pair, site)
                        }
                    }
                    "sub" | "sub_ftz" | "vsub" | "fsub" => fp_sub(&lv, &rv, same_ssa, site),
                    "mul" | "mul_ftz" | "vmul" | "fmul" => {
                        fp_mul(&lv, &rv, same_ssa, neg_pair, site)
                    }
                    "div" | "div_ftz" | "fdiv" | "vdiv" | "div_approx" | "div_approx_ftz"
                    | "div_full" | "div_full_ftz" => {
                        let mut rv_adj = rv.clone();
                        if op.ends_with("_ftz")
                            && (rv_adj.bits & (NEG_FIN | POS_FIN)) != 0
                            && rv_adj.fin_lo.abs().min(rv_adj.fin_hi.abs()) < 1.1754943508222875e-38
                            && (rv_adj.fin_lo <= 0.0 && rv_adj.fin_hi >= 0.0
                                || rv_adj.fin_lo.abs() < 1.1754943508222875e-38
                                || rv_adj.fin_hi.abs() < 1.1754943508222875e-38)
                        {
                            rv_adj.bits |= POS_ZERO;
                        }
                        if op.starts_with("div_approx")
                            && (rv_adj.fin_lo.abs().max(rv_adj.fin_hi.abs()) > 2f64.powi(126)
                                || (rv_adj.bits & (NEG_FIN | POS_FIN) != 0
                                    && rv_adj.fin_lo < 2f64.powi(-126)
                                    && rv_adj.fin_hi > -2f64.powi(-126)))
                        {
                            FpVal::unresolved(site)
                        } else {
                            fp_div(&lv, &rv_adj, same_ssa, site)
                        }
                    }
                    "max" | "max_ftz" | "vmax" => fp_minmax(&lv, &rv, true),
                    "min" | "min_ftz" | "vmin" => fp_minmax(&lv, &rv, false),
                    _ => FpVal::unresolved(op),
                };
                let result = if op.contains("_approx") || op.starts_with("div_full") {
                    result.approximate(op)
                } else {
                    result
                };
                if op.ends_with("_ftz") {
                    result.flush()
                } else {
                    result
                }
            }
            ValueExpr::Select {
                cond,
                cond_bool: _,
                then_val,
                else_val,
            } => {
                if let Some(b_key) = cond.strip_prefix("sram_bool:") {
                    match self.sram_bool.get(b_key).copied() {
                        Some(SramBoolState::ConstTrue) => {
                            return self.eval_val(
                                then_val,
                                epoch,
                                overrides,
                                memo,
                                site,
                                depth + 1,
                            );
                        }
                        Some(SramBoolState::ConstFalse) => {
                            return self.eval_val(
                                else_val,
                                epoch,
                                overrides,
                                memo,
                                site,
                                depth + 1,
                            );
                        }
                        _ => {}
                    }
                }
                if let Some(x_reg) = cond.strip_prefix("eq_neginf:") {
                    let xv = self.lookup_reg(x_reg, overrides, memo, depth + 1);
                    if (xv.bits & NEG_INF) == 0 {
                        return self.eval_val(else_val, epoch, overrides, memo, site, depth + 1);
                    }
                    if xv.bits == NEG_INF {
                        return self.eval_val(then_val, epoch, overrides, memo, site, depth + 1);
                    }
                    let mut ov_then = overrides.clone();
                    ov_then.insert(x_reg.to_string(), FpVal::clean(NEG_INF));
                    let mut m_then = BTreeMap::new();
                    let tv = self.eval_val(then_val, epoch, &ov_then, &mut m_then, site, depth + 1);
                    let mut ov_else = overrides.clone();
                    ov_else.insert(x_reg.to_string(), xv.without_bits(NEG_INF));
                    let mut m_else = BTreeMap::new();
                    let ev = self.eval_val(else_val, epoch, &ov_else, &mut m_else, site, depth + 1);
                    return tv.join(&ev);
                }
                if let Some(x_reg) = cond.strip_prefix("ne_neginf:") {
                    let xv = self.lookup_reg(x_reg, overrides, memo, depth + 1);
                    if (xv.bits & NEG_INF) == 0 {
                        return self.eval_val(then_val, epoch, overrides, memo, site, depth + 1);
                    }
                    if xv.bits == NEG_INF {
                        return self.eval_val(else_val, epoch, overrides, memo, site, depth + 1);
                    }
                    let mut ov_then = overrides.clone();
                    ov_then.insert(x_reg.to_string(), xv.without_bits(NEG_INF));
                    let mut m_then = BTreeMap::new();
                    let tv = self.eval_val(then_val, epoch, &ov_then, &mut m_then, site, depth + 1);
                    let mut ov_else = overrides.clone();
                    ov_else.insert(x_reg.to_string(), FpVal::clean(NEG_INF));
                    let mut m_else = BTreeMap::new();
                    let ev = self.eval_val(else_val, epoch, &ov_else, &mut m_else, site, depth + 1);
                    return tv.join(&ev);
                }
                if let Some(x_reg) = cond.strip_prefix("eq_zero:") {
                    let xv = self.lookup_reg(x_reg, overrides, memo, depth + 1);
                    if (xv.bits & ZERO_MASK) == 0 {
                        return self.eval_val(else_val, epoch, overrides, memo, site, depth + 1);
                    }
                    if (xv.bits & !ZERO_MASK) == 0 {
                        return self.eval_val(then_val, epoch, overrides, memo, site, depth + 1);
                    }
                    let mut ov_then = overrides.clone();
                    ov_then.insert(x_reg.to_string(), FpVal::clean(xv.bits & ZERO_MASK));
                    let mut m_then = BTreeMap::new();
                    let tv = self.eval_val(then_val, epoch, &ov_then, &mut m_then, site, depth + 1);
                    let mut ov_else = overrides.clone();
                    ov_else.insert(x_reg.to_string(), xv.without_bits(ZERO_MASK));
                    let mut m_else = BTreeMap::new();
                    let ev = self.eval_val(else_val, epoch, &ov_else, &mut m_else, site, depth + 1);
                    return tv.join(&ev);
                }
                if let Some(x_reg) = cond.strip_prefix("ne_zero:") {
                    let xv = self.lookup_reg(x_reg, overrides, memo, depth + 1);
                    if (xv.bits & ZERO_MASK) == 0 {
                        return self.eval_val(then_val, epoch, overrides, memo, site, depth + 1);
                    }
                    if (xv.bits & !ZERO_MASK) == 0 {
                        return self.eval_val(else_val, epoch, overrides, memo, site, depth + 1);
                    }
                    let mut ov_then = overrides.clone();
                    ov_then.insert(x_reg.to_string(), xv.without_bits(ZERO_MASK));
                    let mut m_then = BTreeMap::new();
                    let tv = self.eval_val(then_val, epoch, &ov_then, &mut m_then, site, depth + 1);
                    let mut ov_else = overrides.clone();
                    ov_else.insert(x_reg.to_string(), FpVal::clean(xv.bits & ZERO_MASK));
                    let mut m_else = BTreeMap::new();
                    let ev = self.eval_val(else_val, epoch, &ov_else, &mut m_else, site, depth + 1);
                    return tv.join(&ev);
                }
                let tv = self.eval_val(then_val, epoch, overrides, memo, site, depth + 1);
                let ev = self.eval_val(else_val, epoch, overrides, memo, site, depth + 1);
                tv.join(&ev)
            }
            ValueExpr::Reduce {
                op,
                elem_count,
                topology,
                arg,
            } => {
                let av = self.eval_val(arg, epoch, overrides, memo, site, depth + 1);
                match op.as_str() {
                    "max" => {
                        let mut cur = av;
                        cur.ssa_origin = None;
                        cur.negated_of = None;
                        if cur.pad_neginf_only && (cur.bits & FINITE_MASK) != 0 {
                            cur = cur.without_bits(NEG_INF);
                        }
                        cur
                    }
                    "min" => {
                        let mut cur = av;
                        cur.ssa_origin = None;
                        cur.negated_of = None;
                        cur
                    }
                    "sum" | "add" => fp_reduce_tree_sum(&av, *elem_count, *topology, site),
                    _ => av,
                }
            }
        }
    }
}

fn fp32_worst_tree_bound(max_mag: f32, count: usize) -> f32 {
    if count <= 1 || !max_mag.is_finite() {
        return max_mag;
    }
    if count > 512 {
        if max_mag == 0.0 {
            return 0.0;
        }
        let rounding = count as f64 * f64::from(f32::EPSILON);
        if rounding >= 1.0 {
            return f32::INFINITY;
        }
        return step_f32_up((f64::from(max_mag) * count as f64 / (1.0 - rounding)) as f32);
    }
    let mut dp = vec![0.0f32; count + 1];
    dp[1] = max_mag;
    for n in 2..=count {
        let mut worst = 0.0f32;
        for k in 1..=(n / 2) {
            let sum_f = dp[k] + dp[n - k];
            if !sum_f.is_finite() {
                return f32::INFINITY;
            }
            if sum_f > worst {
                worst = sum_f;
            }
        }
        dp[n] = worst;
    }
    dp[count]
}

fn fp_reduce_tree_sum(a: &FpVal, elem_count: i64, topology: ReduceTopology, site: &str) -> FpVal {
    let n = elem_count.max(1) as usize;
    let inf_clash = n >= 2 && (a.bits & POS_INF) != 0 && (a.bits & NEG_INF) != 0;
    if inf_clash {
        return FpVal {
            bits: a.bits | NAN_BIT,
            fin_lo: a.fin_lo,
            fin_hi: a.fin_hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: inherit_or_new(
                a,
                None,
                Some(HazardCause {
                    rule_id: "IEEE754_INDETERMINATE_NAN",
                    detail: format!(
                        "Opposite-sign infinity inputs in reduction {} at {}",
                        format_bits(a.bits),
                        site
                    ),
                }),
            ),
        };
    }
    if (a.bits & FINITE_MASK) == 0 {
        return a.clone();
    }
    let max_mag = (a.fin_lo.abs().max(a.fin_hi.abs())) as f32;
    let worst = fp32_worst_tree_bound(max_mag, n);
    if worst.is_finite() {
        let w64 = f64::from(worst);
        let lo = if (a.bits & NEG_FIN) != 0 { -w64 } else { 0.0 };
        let hi = if (a.bits & POS_FIN) != 0 { w64 } else { 0.0 };
        let mut rb = (a.bits & (NAN_BIT | INF_MASK)) | bits_from_finite_interval(lo, hi);
        if (a.bits & ZERO_MASK) != 0 {
            rb |= a.bits & ZERO_MASK;
        }
        return FpVal {
            bits: rb,
            fin_lo: lo,
            fin_hi: hi,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: a.hazard.clone(),
        };
    }
    let both_signs = (a.bits & NEG_FIN) != 0 && (a.bits & POS_FIN) != 0;
    if topology == ReduceTopology::FixedUnknownImplTree && both_signs {
        return FpVal {
            bits: FINITE_MASK | INF_MASK | NAN_BIT,
            fin_lo: -F32_MAX_F64,
            fin_hi: F32_MAX_F64,
            pad_neginf_only: false,
            pad_zero_only: false,
            ssa_origin: None,
            negated_of: None,
            hazard: inherit_or_new(
                a,
                None,
                Some(HazardCause {
                    rule_id: "TOPOLOGY_INCONCLUSIVE_REDUCTION",
                    detail: format!(
                        "Reduction tree association unknown on overflow-capable mixed-sign domain at {}",
                        site
                    ),
                }),
            ),
        };
    }
    fp_vreduce_sum(a, n as f64, site)
}

pub(crate) fn rounding(op: &str) -> (&str, &str) {
    match op.rsplit_once('_') {
        Some((base, mode @ ("RTZ" | "RTN" | "RTP" | "RNE"))) => (base, mode),
        _ => (op, "RNE"),
    }
}

pub(crate) fn unsaturated(expr: &ValueExpr) -> Option<ValueExpr> {
    match expr {
        ValueExpr::Unary { op, arg } => Some(ValueExpr::Unary {
            op: op.strip_suffix("_sat")?.into(),
            arg: arg.clone(),
        }),
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => Some(ValueExpr::Binary {
            op: op.strip_suffix("_sat")?.into(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            commutative: *commutative,
        }),
        _ => None,
    }
}

pub(crate) fn saturate(term: &str) -> String {
    let one = f32_bits_to_smt2(1f32.to_bits());
    format!("(ite (or (fp.isNaN {term}) (fp.leq {term} (_ +zero 8 24))) (_ +zero 8 24) (ite (fp.gt {term} {one}) {one} {term}))")
}

pub(crate) fn narrow_float_smt(op: &str, term: &str, mode: &str) -> Option<String> {
    let format = match op {
        "cvt_bf16" => "8 8",
        "cvt_f16" => "5 11",
        _ => return None,
    };
    Some(format!(
        "((_ to_fp 8 24) RNE ((_ to_fp {format}) {mode} {term}))"
    ))
}

pub(crate) fn int_to_fp_smt(e: &SymExpr, bits: u32, signed: bool) -> Option<String> {
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let n = i128::from(e.eval_const_i64()?).rem_euclid(1i128 << bits);
    let op = if signed { "to_fp" } else { "to_fp_unsigned" };
    Some(format!("((_ {op} 8 24) RNE (_ bv{n} {bits}))"))
}

pub(crate) fn build_storage_input_witnesses(
    tensor_leaves: &[(String, String, Option<SymExpr>)],
    source_formats: &BTreeMap<String, String>,
    contract: &KernelContract,
    witness: &BTreeMap<String, i64>,
) -> Vec<kverify_core::report::StorageInputWitness> {
    let mut out = Vec::new();
    for (sym, tensor, off_opt) in tensor_leaves {
        let Some(&eval_i64) = witness.get(&format!("bits({sym})")) else {
            continue;
        };
        let eval_u32 = eval_i64 as u32;
        let byte_offset = match witness.get(&format!("offset({tensor},{sym})")) {
            Some(&ov) => ov,
            None => match off_opt.as_ref().and_then(SymExpr::eval_const_i64) {
                Some(cv) => cv,
                None => 0,
            },
        };
        let elem_bytes = match contract.tensors.get(tensor) {
            Some(tb) => tb.elem_bytes,
            None => 4,
        };
        let fmt_tag = source_formats.get(sym).map(String::as_str);
        let (storage_format, storage_bit_width, storage_bits_hex, le_hex) =
            match (elem_bytes, fmt_tag) {
                (2, Some("ext_bf16")) => {
                    let raw16 = match witness.get(&format!("storage_bits({sym})")) {
                        Some(&sv) => sv as u16,
                        None => (eval_u32 >> 16) as u16,
                    };
                    let b = raw16.to_le_bytes();
                    (
                        "bf16".to_string(),
                        16u32,
                        format!("0x{:04x}", raw16),
                        format!("{:02x} {:02x}", b[0], b[1]),
                    )
                }
                (2, Some("ext_f16")) => {
                    let raw16 = match witness.get(&format!("storage_bits({sym})")) {
                        Some(&sv) => sv as u16,
                        None => 0u16,
                    };
                    let b = raw16.to_le_bytes();
                    (
                        "f16".to_string(),
                        16u32,
                        format!("0x{:04x}", raw16),
                        format!("{:02x} {:02x}", b[0], b[1]),
                    )
                }
                _ => {
                    let b = eval_u32.to_le_bytes();
                    (
                        "f32".to_string(),
                        32u32,
                        format!("0x{:08x}", eval_u32),
                        format!("{:02x} {:02x} {:02x} {:02x}", b[0], b[1], b[2], b[3]),
                    )
                }
            };
        out.push(kverify_core::report::StorageInputWitness {
            symbol: sym.clone(),
            tensor: tensor.clone(),
            byte_offset,
            storage_format,
            storage_bit_width,
            storage_bits_hex,
            little_endian_bytes_hex: le_hex,
            eval_f32_bits_hex: format!("0x{:08x}", eval_u32),
        });
    }
    out
}

pub(crate) fn declare_input(
    sym: &str,
    bytes: i64,
    narrow: Option<&str>,
    out: &mut String,
) -> Option<()> {
    out.push_str(&format!("(declare-const {sym} (_ FloatingPoint 8 24))\n"));
    match (bytes, narrow) {
        (4, None) => (),
        (2, Some(tag)) => {
            let format = match tag {
                "ext_f16" => "5 11",
                "ext_bf16" => "8 8",
                _ => return None,
            };
            out.push_str(&format!("(declare-const {sym}_source (_ FloatingPoint {format}))\n(assert (= {sym} ((_ to_fp 8 24) RNE {sym}_source)))\n"));
        }
        _ => return None,
    }
    Some(())
}

pub(crate) fn emit_num_domain_smt2(
    sym: &str,
    dom: FloatValueDomain,
    min_abs_bits: Option<u32>,
    max_abs_bits: Option<u32>,
    out: &mut String,
) {
    if let Some(min_b) = min_abs_bits {
        let min_lit = f32_bits_to_smt2(min_b);
        out.push_str(&format!(
            "(assert (fp.geq (fp.abs {s}) {b}))\n",
            s = sym,
            b = min_lit
        ));
    }
    match dom {
        FloatValueDomain::Finite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s}))))\n",
                s = sym
            ));
        }
        FloatValueDomain::NonNegativeFinite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s})) (fp.geq {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::PositiveFinite => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (fp.isInfinite {s})) (fp.gt {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::LogProb => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (and (fp.isInfinite {s}) (fp.isPositive {s}))) (fp.leq {s} (_ +zero 8 24))))\n",
                s = sym
            ));
        }
        FloatValueDomain::MaskedLogit => {
            out.push_str(&format!(
                "(assert (and (not (fp.isNaN {s})) (not (and (fp.isInfinite {s}) (fp.isPositive {s})))))\n",
                s = sym
            ));
        }
    }
    if let Some(mbits) = max_abs_bits {
        let bound_lit = f32_bits_to_smt2(mbits);
        out.push_str(&format!(
            "(assert (or (fp.isInfinite {s}) (fp.leq (fp.abs {s}) {b})))\n",
            s = sym,
            b = bound_lit
        ));
    }
}

struct QfFpNumBuilder<'a> {
    state: &'a EvalState<'a>,
    warp_threads: i64,
    reg_cache: BTreeMap<(String, i64), String>,
    visiting: BTreeSet<(String, i64)>,
    leaf_indices: BTreeMap<(String, SymExpr), usize>,
    leaves: Vec<(String, SymExpr)>,
    source_formats: BTreeMap<String, String>,
    scalar_params: BTreeSet<String>,
    int_bool_bindings: Vec<(String, BoolExpr)>,
    let_counter: usize,
    defs: String,
    indet_conds: Vec<String>,
    domain_conds: Vec<String>,
    divzero_conds: Vec<String>,
    narrow_nonfinite_conds: Vec<String>,
}

impl<'a> QfFpNumBuilder<'a> {
    fn new(state: &'a EvalState<'a>, warp_threads: i64) -> Self {
        Self {
            state,
            warp_threads: warp_threads.max(1),
            reg_cache: BTreeMap::new(),
            visiting: BTreeSet::new(),
            leaf_indices: BTreeMap::new(),
            leaves: Vec::new(),
            source_formats: BTreeMap::new(),
            scalar_params: BTreeSet::new(),
            int_bool_bindings: Vec::new(),
            let_counter: 0,
            defs: String::new(),
            indet_conds: Vec::new(),
            domain_conds: Vec::new(),
            divzero_conds: Vec::new(),
            narrow_nonfinite_conds: Vec::new(),
        }
    }

    fn subst_lane_xor_sym(&self, e: &SymExpr, lane_xor: i64) -> SymExpr {
        if lane_xor == 0 {
            return e.clone();
        }
        let w = self.warp_threads;
        let tid_v = SymExpr::Var("tid".to_string());
        let lane_e = SymExpr::BitXor(
            Box::new(SymExpr::Mod(Box::new(tid_v.clone()), w)),
            Box::new(SymExpr::Const(lane_xor)),
        );
        let target_tid = SymExpr::add(
            SymExpr::mul(SymExpr::FloorDiv(Box::new(tid_v), w), SymExpr::Const(w)),
            lane_e,
        );
        subst_sym(e, "tid", &target_tid)
    }

    fn subst_lane_xor_bool(&self, b: &BoolExpr, lane_xor: i64) -> BoolExpr {
        if lane_xor == 0 {
            return b.clone();
        }
        let w = self.warp_threads;
        let tid_v = SymExpr::Var("tid".to_string());
        let lane_e = SymExpr::BitXor(
            Box::new(SymExpr::Mod(Box::new(tid_v.clone()), w)),
            Box::new(SymExpr::Const(lane_xor)),
        );
        let target_tid = SymExpr::add(
            SymExpr::mul(SymExpr::FloorDiv(Box::new(tid_v), w), SymExpr::Const(w)),
            lane_e,
        );
        subst_bool(b, "tid", &target_tid)
    }

    fn lower_cond_bool(&mut self, bexpr: &BoolExpr, lane_xor: i64, depth: usize) -> Option<String> {
        if depth > 28 {
            return None;
        }
        match bexpr {
            BoolExpr::Lit(true) => Some("true".to_string()),
            BoolExpr::Lit(false) => Some("false".to_string()),
            BoolExpr::Not(inner) => {
                let s = self.lower_cond_bool(inner, lane_xor, depth + 1)?;
                Some(format!("(not {})", s))
            }
            BoolExpr::And(l, r) => {
                let ls = self.lower_cond_bool(l, lane_xor, depth + 1)?;
                let rs = self.lower_cond_bool(r, lane_xor, depth + 1)?;
                Some(format!("(and {} {})", ls, rs))
            }
            BoolExpr::Or(l, r) => {
                let ls = self.lower_cond_bool(l, lane_xor, depth + 1)?;
                let rs = self.lower_cond_bool(r, lane_xor, depth + 1)?;
                Some(format!("(or {} {})", ls, rs))
            }
            BoolExpr::Xor(l, r) => {
                let ls = self.lower_cond_bool(l, lane_xor, depth + 1)?;
                let rs = self.lower_cond_bool(r, lane_xor, depth + 1)?;
                Some(format!("(xor {} {})", ls, rs))
            }
            BoolExpr::FpCmp {
                op,
                unordered_true,
                lhs,
                rhs,
            } => {
                let lf = self.lower_at(lhs, lane_xor, depth + 1)?;
                let rf = self.lower_at(rhs, lane_xor, depth + 1)?;
                let ord = match op {
                    CmpOp::Eq => format!("(fp.eq {} {})", lf, rf),
                    CmpOp::Ne => format!("(not (fp.eq {} {}))", lf, rf),
                    CmpOp::Lt => format!("(fp.lt {} {})", lf, rf),
                    CmpOp::Le => format!("(fp.leq {} {})", lf, rf),
                    CmpOp::Gt => format!("(fp.gt {} {})", lf, rf),
                    CmpOp::Ge => format!("(fp.geq {} {})", lf, rf),
                };
                if *unordered_true {
                    Some(format!("(or (fp.isNaN {}) (fp.isNaN {}) {})", lf, rf, ord))
                } else {
                    Some(format!(
                        "(and (not (fp.isNaN {})) (not (fp.isNaN {})) {})",
                        lf, rf, ord
                    ))
                }
            }
            BoolExpr::Cmp { .. } => {
                let b_sub = self.subst_lane_xor_bool(bexpr, lane_xor);
                let bname = format!("__fp_icb_{}", self.int_bool_bindings.len());
                self.int_bool_bindings.push((bname.clone(), b_sub));
                Some(bname)
            }
            BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => None,
        }
    }

    fn bind_let(&mut self, rhs: &str) -> Option<String> {
        if self.let_counter > 512 {
            return None;
        }
        let idx = self.let_counter;
        self.let_counter += 1;
        let name = format!("__fp_n_{}", idx);
        self.defs.push_str(&format!(
            "(define-fun {} () (_ FloatingPoint 8 24) {})\n",
            name, rhs
        ));
        Some(name)
    }

    fn flush_subnormal(&mut self, term: &str) -> Option<String> {
        let min_norm = f32_bits_to_smt2(0x0080_0000);
        self.bind_let(&format!(
            "(ite (and (not (fp.isZero {x})) (fp.lt (fp.abs {x}) {mn})) (ite (fp.isNegative {x}) (_ -zero 8 24) (_ +zero 8 24)) {x})",
            x = term,
            mn = min_norm
        ))
    }

    fn lower(&mut self, ve: &ValueExpr, depth: usize) -> Option<String> {
        self.lower_at(ve, 0, depth)
    }

    fn lower_at(&mut self, ve: &ValueExpr, lane_xor: i64, depth: usize) -> Option<String> {
        if depth > 40 {
            return None;
        }
        if let Some(inner) = unsaturated(ve) {
            let n = self.indet_conds.len();
            let v = self.lower_at(&inner, lane_xor, depth + 1)?;
            self.indet_conds.truncate(n);
            return self.bind_let(&saturate(&v));
        }
        match ve {
            ValueExpr::Bits { ty, value, .. } if ty == "B32" => {
                Some(f32_bits_to_smt2(*value as u32))
            }
            ValueExpr::Bits { .. } => None,
            ValueExpr::F32(lit) => {
                let t = lit.trim();
                if let Some(pk) = t.strip_prefix("fp_param:") {
                    if let Some(sb) = resolve_scalar_binding(self.state.contract, pk) {
                        if let Ok(FloatScalarValue::ConstantBits(exact_b)) =
                            sb.resolve_f32_value(&self.state.contract.dims, pk)
                        {
                            return Some(f32_bits_to_smt2(exact_b));
                        }
                    }
                    let clean: String = pk
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                        .collect();
                    let sym = format!("__fp_param_{}", clean);
                    self.scalar_params.insert(pk.to_string());
                    return Some(sym);
                }
                let f = parse_const_f32(t)?;
                Some(f32_bits_to_smt2(f.to_bits()))
            }
            ValueExpr::Var(rn) => {
                if self.state.phi_regs.contains(rn) {
                    return None;
                }
                let key = (rn.clone(), lane_xor);
                if let Some(cached) = self.reg_cache.get(&key) {
                    return Some(cached.clone());
                }
                if self.visiting.contains(&key) {
                    return None;
                }
                if let Some(def_ve) = self.state.val_defs.get(rn) {
                    self.visiting.insert(key.clone());
                    let res = self.lower_at(def_ve, lane_xor, depth + 1);
                    self.visiting.remove(&key);
                    let sym = res?;
                    self.reg_cache.insert(key, sym.clone());
                    return Some(sym);
                }
                None
            }
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                if !self.state.contract.tensors.contains_key(tensor) {
                    return None;
                }
                let raw_off = self.state.resolve_sym(byte_offset, 0);
                let resolved_off = self.subst_lane_xor_sym(&raw_off, lane_xor);
                let key = (tensor.clone(), resolved_off);
                let idx = match self.leaf_indices.get(&key) {
                    Some(&i) => i,
                    None => {
                        let i = self.leaves.len();
                        self.leaves.push(key.clone());
                        self.leaf_indices.insert(key, i);
                        i
                    }
                };
                Some(format!("__fp_in_{}", idx))
            }
            ValueExpr::FromInt(e, bits, signed) => int_to_fp_smt(e, *bits, *signed),
            ValueExpr::Unary { op, arg } => {
                if let Some(mask_str) = op.strip_prefix("shfl_bfly:") {
                    let mask_v = mask_str.parse::<i64>().ok()?;
                    return self.lower_at(arg, lane_xor ^ mask_v, depth + 1);
                }
                let a = self.lower_at(arg, lane_xor, depth + 1)?;
                let (op, mode) = rounding(op);
                match op {
                    "copy" | "initial_read" => Some(a),
                    "ext_f16" | "ext_bf16" => {
                        if a.starts_with("__fp_in_")
                            && self
                                .source_formats
                                .insert(a.clone(), op.into())
                                .is_none_or(|old| old == op)
                        {
                            Some(a)
                        } else {
                            None
                        }
                    }
                    "abs_ftz" | "neg_ftz" => {
                        let f = self.flush_subnormal(&a)?;
                        self.bind_let(&format!("(fp.{} {f})", op.trim_end_matches("_ftz")))
                    }
                    "neg" => self.bind_let(&format!("(fp.neg {})", a)),
                    "abs" => self.bind_let(&format!("(fp.abs {})", a)),
                    "ceil" => self.bind_let(&format!("(fp.roundToIntegral RTP {})", a)),
                    "ceil_ftz" => {
                        let fa = self.flush_subnormal(&a)?;
                        let raw = self.bind_let(&format!("(fp.roundToIntegral RTP {})", fa))?;
                        self.flush_subnormal(&raw)
                    }
                    "sqrt" | "vsqrt" | "sqrt_ftz" => {
                        let a = if op.ends_with("_ftz") {
                            self.flush_subnormal(&a)?
                        } else {
                            a
                        };
                        self.domain_conds
                            .push(format!("(fp.lt {} (_ -zero 8 24))", a));
                        self.bind_let(&format!("(fp.sqrt {mode} {})", a))
                    }
                    "rcp" | "rcp_ftz" => {
                        let a = if op.ends_with("_ftz") {
                            self.flush_subnormal(&a)?
                        } else {
                            a
                        };
                        self.divzero_conds.push(format!("(fp.isZero {})", a));
                        let one = f32_bits_to_smt2(1.0f32.to_bits());
                        let v = self.bind_let(&format!("(fp.div {mode} {} {})", one, a))?;
                        if op.ends_with("_ftz") {
                            self.flush_subnormal(&v)
                        } else {
                            Some(v)
                        }
                    }
                    "trunc_fp8_e4m3" => {
                        self.domain_conds.push(format!("(fp.isInfinite {})", a));
                        Some(a)
                    }
                    "cvt_bf16" | "cvt_f16" => {
                        self.narrow_nonfinite_conds
                            .push(format!("(or (fp.isInfinite {}) (fp.isNaN {}))", a, a));
                        self.bind_let(&narrow_float_smt(op, &a, mode)?)
                    }
                    _ => None,
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let (op, mode) = rounding(op);
                if op == "vec_pack" {
                    return None;
                }
                if op == "fma" || op == "fma_ftz" {
                    if let ValueExpr::Binary {
                        op: pair_op,
                        lhs: a_e,
                        rhs: b_e,
                        ..
                    } = lhs.as_ref()
                    {
                        if pair_op == "fma_pair" {
                            let mut a = self.lower_at(a_e, lane_xor, depth + 1)?;
                            let mut b = self.lower_at(b_e, lane_xor, depth + 1)?;
                            let mut c = self.lower_at(rhs, lane_xor, depth + 1)?;
                            if op == "fma_ftz" {
                                a = self.flush_subnormal(&a)?;
                                b = self.flush_subnormal(&b)?;
                                c = self.flush_subnormal(&c)?;
                            }
                            self.indet_conds.push(format!(
                                "(or (and (fp.isZero {a}) (fp.isInfinite {b})) (and (fp.isInfinite {a}) (fp.isZero {b})))"
                            ));
                            let res =
                                self.bind_let(&format!("(fp.fma {mode} {} {} {})", a, b, c))?;
                            if op == "fma_ftz" {
                                return self.flush_subnormal(&res);
                            }
                            return Some(res);
                        }
                    }
                }
                let mut l = self.lower_at(lhs, lane_xor, depth + 1)?;
                let mut r = self.lower_at(rhs, lane_xor, depth + 1)?;
                let is_ftz = op.ends_with("_ftz");
                if is_ftz && !op.starts_with("div_") {
                    l = self.flush_subnormal(&l)?;
                    r = self.flush_subnormal(&r)?;
                }
                let res = match op {
                    "add" | "add_ftz" | "vadd" | "atomic_add_f32" | "atomic_add_f32_ftz" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (not (= (fp.isPositive {l}) (fp.isPositive {r}))))"
                        ));
                        self.bind_let(&format!("(fp.add {mode} {} {})", l, r))?
                    }
                    "sub" | "sub_ftz" | "vsub" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (= (fp.isPositive {l}) (fp.isPositive {r})))"
                        ));
                        self.bind_let(&format!("(fp.sub {mode} {} {})", l, r))?
                    }
                    "mul" | "mul_ftz" | "vmul" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isInfinite {r})) (and (fp.isInfinite {l}) (fp.isZero {r})))"
                        ));
                        self.bind_let(&format!("(fp.mul {mode} {} {})", l, r))?
                    }
                    "div" | "vdiv" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isZero {r})) (and (fp.isInfinite {l}) (fp.isInfinite {r})))"
                        ));
                        self.divzero_conds
                            .push(format!("(and (not (fp.isZero {l})) (fp.isZero {r}))"));
                        self.bind_let(&format!("(fp.div {mode} {} {})", l, r))?
                    }
                    "div_ftz" => {
                        let l_ftz = self.flush_subnormal(&l)?;
                        let r_ftz = self.flush_subnormal(&r)?;
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {lf}) (fp.isZero {rf})) (and (fp.isInfinite {lf}) (fp.isInfinite {rf})))",
                            lf = l_ftz,
                            rf = r_ftz
                        ));
                        self.divzero_conds.push(format!(
                            "(and (not (fp.isZero {lf})) (fp.isZero {rf}))",
                            lf = l_ftz,
                            rf = r_ftz
                        ));
                        let raw_div =
                            self.bind_let(&format!("(fp.div {mode} {} {})", l_ftz, r_ftz))?;
                        return self.flush_subnormal(&raw_div);
                    }
                    "max" | "max_ftz" | "vmax" => {
                        self.bind_let(&format!("(fp.max {} {})", l, r))?
                    }
                    "min" | "min_ftz" | "vmin" => {
                        self.bind_let(&format!("(fp.min {} {})", l, r))?
                    }
                    _ => return None,
                };
                if is_ftz {
                    self.flush_subnormal(&res)
                } else {
                    Some(res)
                }
            }
            ValueExpr::Select {
                cond_bool: Some(cb),
                then_val,
                else_val,
                ..
            } => {
                let cs = self.lower_cond_bool(cb, lane_xor, depth + 1)?;
                let tv = self.lower_at(then_val, lane_xor, depth + 1)?;
                let ev = self.lower_at(else_val, lane_xor, depth + 1)?;
                self.bind_let(&format!("(ite {} {} {})", cs, tv, ev))
            }
            ValueExpr::Select { .. } | ValueExpr::Reduce { .. } => None,
        }
    }
}

fn flatten_store_lanes<'a>(ve: &'a ValueExpr, out: &mut Vec<&'a ValueExpr>) {
    match ve {
        ValueExpr::Binary { op, lhs, rhs, .. } if op == "vec_pack" => {
            flatten_store_lanes(lhs, out);
            flatten_store_lanes(rhs, out);
        }
        other => out.push(other),
    }
}

fn f32_to_smt2_exact_real(f: f32) -> Option<String> {
    if !f.is_finite() {
        return None;
    }
    if f == 0.0 {
        return Some("0.0".to_string());
    }
    let bits = f.to_bits();
    let neg = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xff) as i32;
    let sig = bits & 0x007f_ffff;
    let (mant, shift) = if exp == 0 {
        (u128::from(sig), -149i32)
    } else {
        (u128::from(sig | 0x0080_0000), exp - 150)
    };
    let mag = if shift >= 0 {
        let val = mant.checked_shl(shift as u32)?;
        format!("{val}.0")
    } else {
        let down = (-shift) as u32;
        if down <= 126 {
            let den = 1u128 << down;
            format!("(/ {mant}.0 {den}.0)")
        } else {
            let den_a = 1u128 << 100;
            let den_b = 1u128 << (down - 100);
            format!("(/ {mant}.0 (* {den_a}.0 {den_b}.0))")
        }
    };
    if neg {
        Some(format!("(- {mag})"))
    } else {
        Some(mag)
    }
}

fn fpval_to_real_smt2_expr(sym: &str, fv: &FpVal, allow_ftz_zero: bool) -> Option<String> {
    if fv.bits == 0 || (fv.bits & !FINITE_MASK) != 0 || fv.hazard.is_some() {
        return None;
    }
    let min_sub = f32::from_bits(1);
    let min_norm = f32::from_bits(0x0080_0000);
    let lo_f32 = (outward_f32_lo(fv.fin_lo).0) as f32;
    let hi_f32 = (outward_f32_hi(fv.fin_hi).0) as f32;
    if !lo_f32.is_finite() || !hi_f32.is_finite() || lo_f32 > hi_f32 {
        return None;
    }
    let mut disj = Vec::new();
    let mut can_be_zero = (fv.bits & ZERO_MASK) != 0;
    if allow_ftz_zero {
        if ((fv.bits & NEG_FIN) != 0 && hi_f32.min(-min_sub) > -min_norm && lo_f32 < min_norm)
            || ((fv.bits & POS_FIN) != 0 && lo_f32.max(min_sub) < min_norm)
        {
            can_be_zero = true;
        }
    }
    if can_be_zero {
        disj.push(format!("(= {sym} 0.0)"));
    }
    if (fv.bits & NEG_FIN) != 0 {
        let neg_hi = hi_f32.min(-min_sub);
        if lo_f32 <= neg_hi {
            let l_r = f32_to_smt2_exact_real(lo_f32)?;
            let h_r = f32_to_smt2_exact_real(neg_hi)?;
            disj.push(format!("(and (>= {sym} {l_r}) (<= {sym} {h_r}))"));
        }
    }
    if (fv.bits & POS_FIN) != 0 {
        let pos_lo = lo_f32.max(min_sub);
        if pos_lo <= hi_f32 {
            let l_r = f32_to_smt2_exact_real(pos_lo)?;
            let h_r = f32_to_smt2_exact_real(hi_f32)?;
            disj.push(format!("(and (>= {sym} {l_r}) (<= {sym} {h_r}))"));
        }
    }
    if disj.is_empty() {
        Some("false".to_string())
    } else if disj.len() == 1 {
        disj.into_iter().next()
    } else {
        Some(format!("(or {})", disj.join(" ")))
    }
}

fn verify_finite_nonlinear_step_nra(
    state: &EvalState<'_>,
    epoch: usize,
    dst: &str,
    val: &ValueExpr,
    dst_fv: &FpVal,
    z3: &mut Z3Process,
) -> Option<bool> {
    if (dst_fv.bits & !FINITE_MASK) != 0 {
        return None;
    }
    let dst_lo_f32 = (outward_f32_lo(dst_fv.fin_lo).0) as f32;
    let dst_hi_f32 = (outward_f32_hi(dst_fv.fin_hi).0) as f32;
    let dst_lo_r = f32_to_smt2_exact_real(dst_lo_f32)?;
    let dst_hi_r = f32_to_smt2_exact_real(dst_hi_f32)?;

    let mut smt = String::new();
    let mut origin_map: BTreeMap<(String, u8, u64, u64), String> = BTreeMap::new();
    let mut vcnt = 0usize;

    let mut bind_op = |sub_ve: &ValueExpr, is_ftz: bool| -> Option<String> {
        if let ValueExpr::F32(lit) = sub_ve {
            if let Some(f) = parse_const_f32(lit.trim()) {
                let fv = if is_ftz && f.abs() < f32::from_bits(0x0080_0000) {
                    0.0
                } else {
                    f
                };
                return f32_to_smt2_exact_real(fv);
            }
        }
        if let ValueExpr::Bits { ty, value, .. } = sub_ve {
            if ty == "B32" {
                let f = f32::from_bits(*value as u32);
                let fv = if is_ftz && f.abs() < f32::from_bits(0x0080_0000) {
                    0.0
                } else {
                    f
                };
                return f32_to_smt2_exact_real(fv);
            }
        }
        let fv = match sub_ve {
            ValueExpr::Var(rn) => state.lookup_reg(rn, &BTreeMap::new(), &mut BTreeMap::new(), 0),
            other => state.eval_val(other, epoch, &BTreeMap::new(), &mut BTreeMap::new(), dst, 0),
        };
        if (fv.bits & !FINITE_MASK) != 0 || fv.bits == 0 || fv.hazard.is_some() {
            return None;
        }
        if let Some(ref neg_orig) = fv.negated_of {
            let pos_fv = fp_neg(&fv, None);
            let okey = (
                neg_orig.clone(),
                pos_fv.bits,
                pos_fv.fin_lo.to_bits(),
                pos_fv.fin_hi.to_bits(),
            );
            if let Some(base_s) = origin_map.get(&okey) {
                return Some(format!("(- {base_s})"));
            }
        }
        if let Some(ref orig) = fv.ssa_origin {
            let okey = (
                orig.clone(),
                fv.bits,
                fv.fin_lo.to_bits(),
                fv.fin_hi.to_bits(),
            );
            if let Some(ex) = origin_map.get(&okey) {
                return Some(ex.clone());
            }
            vcnt += 1;
            let sym = format!("__nra_v_{vcnt}");
            let dom_r = fpval_to_real_smt2_expr(&sym, &fv, is_ftz)?;
            smt.push_str(&format!("(declare-const {sym} Real)\n(assert {dom_r})\n"));
            origin_map.insert(okey, sym.clone());
            return Some(sym);
        }
        vcnt += 1;
        let sym = format!("__nra_v_{vcnt}");
        let dom_r = fpval_to_real_smt2_expr(&sym, &fv, is_ftz)?;
        smt.push_str(&format!("(declare-const {sym} Real)\n(assert {dom_r})\n"));
        Some(sym)
    };

    let (real_expr, is_ftz) = match val {
        ValueExpr::Unary { op, arg } => {
            let (clean, _) = rounding(op);
            match clean {
                "rcp" | "rcp_ftz" => {
                    let ftz = clean.ends_with("_ftz");
                    let a = bind_op(arg, ftz)?;
                    smt.push_str(&format!("(assert (not (= {a} 0.0)))\n"));
                    (format!("(/ 1.0 {a})"), ftz)
                }
                _ => return None,
            }
        }
        ValueExpr::Binary { op, lhs, rhs, .. } => {
            let (clean, _) = rounding(op);
            let ftz = clean.ends_with("_ftz");
            if clean == "fma" || clean == "fma_ftz" {
                let ValueExpr::Binary {
                    op: p_op,
                    lhs: ae,
                    rhs: be,
                    ..
                } = lhs.as_ref()
                else {
                    return None;
                };
                if p_op != "fma_pair" {
                    return None;
                }
                let a = bind_op(ae, ftz)?;
                let b = bind_op(be, ftz)?;
                let c = bind_op(rhs, ftz)?;
                (format!("(+ (* {a} {b}) {c})"), ftz)
            } else {
                match clean {
                    "mul" | "mul_ftz" | "vmul" => {
                        let a = bind_op(lhs, ftz)?;
                        let b = bind_op(rhs, ftz)?;
                        (format!("(* {a} {b})"), ftz)
                    }
                    "div" | "vdiv" | "div_ftz" => {
                        let a = bind_op(lhs, ftz)?;
                        let b = bind_op(rhs, ftz)?;
                        smt.push_str(&format!("(assert (not (= {b} 0.0)))\n"));
                        (format!("(/ {a} {b})"), ftz)
                    }
                    _ => return None,
                }
            }
        }
        _ => return None,
    };

    smt.push_str(&format!("(define-fun __nra_out () Real {real_expr})\n"));
    let mut bad = vec![
        format!("(< __nra_out {dst_lo_r})"),
        format!("(> __nra_out {dst_hi_r})"),
    ];
    let half_min_sub = "(/ 1.0 (* 1267650600228229401496703205376.0 1125899906842624.0))";
    let min_norm_r = f32_to_smt2_exact_real(f32::from_bits(0x0080_0000))?;
    let zero_thresh = if is_ftz {
        min_norm_r.as_str()
    } else {
        half_min_sub
    };
    if (dst_fv.bits & NEG_FIN) == 0 {
        bad.push(format!("(< __nra_out (- {zero_thresh}))"));
    }
    if (dst_fv.bits & POS_FIN) == 0 {
        bad.push(format!("(> __nra_out {zero_thresh})"));
    }
    if (dst_fv.bits & ZERO_MASK) == 0 {
        bad.push(format!(
            "(and (>= __nra_out (- {zero_thresh})) (<= __nra_out {zero_thresh}))"
        ));
    }
    smt.push_str(&format!("(assert (or {}))\n", bad.join(" ")));
    Some(crate::smt::verify_raw_smt2_unsat(z3, &smt, 600, false))
}

fn fpval_to_smt2_expr(sym: &str, fv: &FpVal) -> String {
    if fv.bits == 0 {
        return "false".to_string();
    }
    let mut disj = Vec::new();
    if (fv.bits & NAN_BIT) != 0 {
        disj.push(format!("(fp.isNaN {sym})"));
    }
    if (fv.bits & NEG_INF) != 0 {
        disj.push(format!("(= {sym} (_ -oo 8 24))"));
    }
    if (fv.bits & POS_INF) != 0 {
        disj.push(format!("(= {sym} (_ +oo 8 24))"));
    }
    if (fv.bits & NEG_ZERO) != 0 {
        disj.push(format!("(= {sym} (_ -zero 8 24))"));
    }
    if (fv.bits & POS_ZERO) != 0 {
        disj.push(format!("(= {sym} (_ +zero 8 24))"));
    }
    let min_sub = f32::from_bits(1);
    let lo_f32 = (outward_f32_lo(fv.fin_lo).0) as f32;
    let hi_f32 = (outward_f32_hi(fv.fin_hi).0) as f32;
    if (fv.bits & NEG_FIN) != 0 && lo_f32.is_finite() && hi_f32.is_finite() {
        let neg_hi = hi_f32.min(-min_sub);
        if lo_f32 <= neg_hi {
            let lo_lit = f32_bits_to_smt2(lo_f32.to_bits());
            let hi_lit = f32_bits_to_smt2(neg_hi.to_bits());
            disj.push(format!(
                "(and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym})) (not (fp.isZero {sym})) (fp.isNegative {sym}) (fp.geq {sym} {lo_lit}) (fp.leq {sym} {hi_lit}))"
            ));
        }
    }
    if (fv.bits & POS_FIN) != 0 && lo_f32.is_finite() && hi_f32.is_finite() {
        let pos_lo = lo_f32.max(min_sub);
        if pos_lo <= hi_f32 {
            let lo_lit = f32_bits_to_smt2(pos_lo.to_bits());
            let hi_lit = f32_bits_to_smt2(hi_f32.to_bits());
            disj.push(format!(
                "(and (not (fp.isNaN {sym})) (not (fp.isInfinite {sym})) (not (fp.isZero {sym})) (fp.isPositive {sym}) (fp.geq {sym} {lo_lit}) (fp.leq {sym} {hi_lit}))"
            ));
        }
    }
    if disj.is_empty() {
        "false".to_string()
    } else if disj.len() == 1 {
        disj.into_iter()
            .next()
            .map_or_else(|| "false".to_string(), |s| s)
    } else {
        format!("(or {})", disj.join(" "))
    }
}

struct QfFpAbstractSiteBuilder<'a> {
    state: &'a EvalState<'a>,
    epoch: usize,
    site_label: &'a str,
    cut_counter: usize,
    let_counter: usize,
    origin_syms: BTreeMap<(String, u8, u64, u64), String>,
    decls_and_bounds: String,
    defs: String,
    indet_conds: Vec<String>,
    domain_conds: Vec<String>,
    divzero_conds: Vec<String>,
    narrow_nonfinite_conds: Vec<String>,
}

impl<'a> QfFpAbstractSiteBuilder<'a> {
    fn new(state: &'a EvalState<'a>, epoch: usize, site_label: &'a str) -> Self {
        Self {
            state,
            epoch,
            site_label,
            cut_counter: 0,
            let_counter: 0,
            origin_syms: BTreeMap::new(),
            decls_and_bounds: String::new(),
            defs: String::new(),
            indet_conds: Vec::new(),
            domain_conds: Vec::new(),
            divzero_conds: Vec::new(),
            narrow_nonfinite_conds: Vec::new(),
        }
    }

    fn bind_let(&mut self, rhs: &str) -> Option<String> {
        if self.let_counter > 256 {
            return None;
        }
        let idx = self.let_counter;
        self.let_counter += 1;
        let name = format!("__abs_n_{idx}");
        self.defs.push_str(&format!(
            "(define-fun {name} () (_ FloatingPoint 8 24) {rhs})\n"
        ));
        Some(name)
    }

    fn flush_subnormal(&mut self, term: &str) -> Option<String> {
        let min_norm = f32_bits_to_smt2(0x0080_0000);
        self.bind_let(&format!(
            "(ite (and (not (fp.isZero {x})) (fp.lt (fp.abs {x}) {mn})) (ite (fp.isNegative {x}) (_ -zero 8 24) (_ +zero 8 24)) {x})",
            x = term,
            mn = min_norm
        ))
    }

    fn bind_cut_fv(&mut self, fv: &FpVal) -> Option<String> {
        if fv.bits == 0 || (fv.bits & NAN_BIT) != 0 || fv.hazard.is_some() {
            return None;
        }
        if !fv.fin_lo.is_finite() || !fv.fin_hi.is_finite() || fv.fin_lo > fv.fin_hi {
            return None;
        }
        if let Some(ref neg_orig) = fv.negated_of {
            let pos_fv = fp_neg(fv, None);
            let okey = (
                neg_orig.clone(),
                pos_fv.bits,
                pos_fv.fin_lo.to_bits(),
                pos_fv.fin_hi.to_bits(),
            );
            if let Some(base_sym) = self.origin_syms.get(&okey).cloned() {
                return self.bind_let(&format!("(fp.neg {base_sym})"));
            }
        }
        if let Some(ref orig) = fv.ssa_origin {
            let okey = (
                orig.clone(),
                fv.bits,
                fv.fin_lo.to_bits(),
                fv.fin_hi.to_bits(),
            );
            if let Some(existing) = self.origin_syms.get(&okey) {
                return Some(existing.clone());
            }
            let sym = format!("__abs_v_{}", self.cut_counter);
            self.cut_counter += 1;
            let dom_e = fpval_to_smt2_expr(&sym, fv);
            self.decls_and_bounds.push_str(&format!(
                "(declare-const {sym} (_ FloatingPoint 8 24))\n(assert {dom_e})\n"
            ));
            self.origin_syms.insert(okey, sym.clone());
            return Some(sym);
        }
        let sym = format!("__abs_v_{}", self.cut_counter);
        self.cut_counter += 1;
        let dom_e = fpval_to_smt2_expr(&sym, fv);
        self.decls_and_bounds.push_str(&format!(
            "(declare-const {sym} (_ FloatingPoint 8 24))\n(assert {dom_e})\n"
        ));
        Some(sym)
    }

    fn cut_expr(&mut self, ve: &ValueExpr) -> Option<String> {
        let fv = self.state.eval_val(
            ve,
            self.epoch,
            &BTreeMap::new(),
            &mut BTreeMap::new(),
            self.site_label,
            0,
        );
        self.bind_cut_fv(&fv)
    }

    fn lower(&mut self, ve: &ValueExpr, depth: usize) -> Option<String> {
        if depth > 12 {
            return self.cut_expr(ve);
        }
        if let Some(inner) = unsaturated(ve) {
            let n = self.indet_conds.len();
            let v = self.lower(&inner, depth + 1)?;
            self.indet_conds.truncate(n);
            return self.bind_let(&saturate(&v));
        }
        match ve {
            ValueExpr::Bits { ty, value, .. } if ty == "B32" => {
                Some(f32_bits_to_smt2(*value as u32))
            }
            ValueExpr::F32(lit) => match parse_const_f32(lit.trim()) {
                Some(f) => Some(f32_bits_to_smt2(f.to_bits())),
                None => self.cut_expr(ve),
            },
            ValueExpr::Var(rn) => {
                if depth == 0 && !self.state.phi_regs.contains(rn) {
                    if let Some(def_ve) = self.state.val_defs.get(rn) {
                        return self.lower(def_ve, depth + 1);
                    }
                }
                let fv = self
                    .state
                    .lookup_reg(rn, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                self.bind_cut_fv(&fv)
            }
            ValueExpr::Input { tensor, .. } => {
                if let Some(tb) = self.state.contract.tensors.get(tensor) {
                    let sym = format!("__abs_in_{}", self.cut_counter);
                    self.cut_counter += 1;
                    let mut decl = String::new();
                    if declare_input(&sym, tb.elem_bytes, None, &mut decl).is_some() {
                        let dom = tb.value_domain.map_or(FloatValueDomain::Finite, |vd| vd);
                        emit_num_domain_smt2(
                            &sym,
                            dom,
                            tb.min_abs_f32_bits,
                            tb.max_abs_f32_bits,
                            &mut decl,
                        );
                        self.decls_and_bounds.push_str(&decl);
                        return Some(sym);
                    }
                }
                self.cut_expr(ve)
            }
            ValueExpr::Unary { op, arg } => {
                let (clean_op, mode) = rounding(op);
                match clean_op {
                    "copy" | "initial_read" => self.lower(arg, depth + 1),
                    "ext_f16" | "ext_bf16" => {
                        if let ValueExpr::Input { tensor, .. } = arg.as_ref() {
                            if let Some(tb) = self.state.contract.tensors.get(tensor) {
                                if tb.elem_bytes == 2 {
                                    let sym = format!("__abs_in16_{}", self.cut_counter);
                                    self.cut_counter += 1;
                                    let mut decl = String::new();
                                    if declare_input(&sym, 2, Some(clean_op), &mut decl).is_some() {
                                        let dom = tb
                                            .value_domain
                                            .map_or(FloatValueDomain::Finite, |vd| vd);
                                        emit_num_domain_smt2(
                                            &sym,
                                            dom,
                                            tb.min_abs_f32_bits,
                                            tb.max_abs_f32_bits,
                                            &mut decl,
                                        );
                                        self.decls_and_bounds.push_str(&decl);
                                        return Some(sym);
                                    }
                                }
                            }
                        }
                        self.cut_expr(ve)
                    }
                    "ex2_approx" | "ex2_approx_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        let out_s = format!("__abs_ex2_{}", self.cut_counter);
                        self.cut_counter += 1;
                        let hi_lim = f32_bits_to_smt2((F32_EXP_HI_LIMIT as f32).to_bits());
                        self.decls_and_bounds.push_str(&format!(
                            "(declare-const {out_s} (_ FloatingPoint 8 24))\n(assert (=> (fp.isNaN {a}) (fp.isNaN {out_s})))\n(assert (=> (and (not (fp.isNaN {a})) (fp.gt {a} {hi_lim})) (= {out_s} (_ +oo 8 24))))\n(assert (=> (and (not (fp.isNaN {a})) (fp.leq {a} {hi_lim})) (and (not (fp.isNaN {out_s})) (not (fp.isInfinite {out_s})) (fp.geq {out_s} (_ +zero 8 24)))))\n"
                        ));
                        Some(out_s)
                    }
                    "neg" | "neg_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        self.bind_let(&format!("(fp.neg {a})"))
                    }
                    "abs" | "abs_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        self.bind_let(&format!("(fp.abs {a})"))
                    }
                    "ceil" | "ceil_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        let r = self.bind_let(&format!("(fp.roundToIntegral RTP {a})"))?;
                        if clean_op.ends_with("_ftz") {
                            self.flush_subnormal(&r)
                        } else {
                            Some(r)
                        }
                    }
                    "sqrt" | "vsqrt" | "sqrt_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        self.domain_conds
                            .push(format!("(fp.lt {a} (_ -zero 8 24))"));
                        self.bind_let(&format!("(fp.sqrt {mode} {a})"))
                    }
                    "rcp" | "rcp_ftz" => {
                        let mut a = self.lower(arg, depth + 1)?;
                        if clean_op.ends_with("_ftz") {
                            a = self.flush_subnormal(&a)?;
                        }
                        self.divzero_conds.push(format!("(fp.isZero {a})"));
                        let one = f32_bits_to_smt2(1.0f32.to_bits());
                        let r = self.bind_let(&format!("(fp.div {mode} {one} {a})"))?;
                        if clean_op.ends_with("_ftz") {
                            self.flush_subnormal(&r)
                        } else {
                            Some(r)
                        }
                    }
                    "trunc_fp8_e4m3" => {
                        let a = self.lower(arg, depth + 1)?;
                        self.domain_conds.push(format!("(fp.isInfinite {a})"));
                        Some(a)
                    }
                    "cvt_bf16" | "cvt_f16" => {
                        let a = self.lower(arg, depth + 1)?;
                        self.narrow_nonfinite_conds
                            .push(format!("(or (fp.isInfinite {a}) (fp.isNaN {a}))"));
                        self.bind_let(&narrow_float_smt(clean_op, &a, mode)?)
                    }
                    _ => self.cut_expr(ve),
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let (clean_op, mode) = rounding(op);
                if clean_op == "fma" || clean_op == "fma_ftz" {
                    if let ValueExpr::Binary {
                        op: pair_op,
                        lhs: a_e,
                        rhs: b_e,
                        ..
                    } = lhs.as_ref()
                    {
                        if pair_op == "fma_pair" {
                            let mut a = self.lower(a_e, depth + 1)?;
                            let mut b = self.lower(b_e, depth + 1)?;
                            let mut c = self.lower(rhs, depth + 1)?;
                            if clean_op == "fma_ftz" {
                                a = self.flush_subnormal(&a)?;
                                b = self.flush_subnormal(&b)?;
                                c = self.flush_subnormal(&c)?;
                            }
                            self.indet_conds.push(format!(
                                "(or (and (fp.isZero {a}) (fp.isInfinite {b})) (and (fp.isInfinite {a}) (fp.isZero {b})))"
                            ));
                            let res = self.bind_let(&format!("(fp.fma {mode} {a} {b} {c})"))?;
                            return if clean_op == "fma_ftz" {
                                self.flush_subnormal(&res)
                            } else {
                                Some(res)
                            };
                        }
                    }
                }
                if !matches!(
                    clean_op,
                    "add"
                        | "add_ftz"
                        | "vadd"
                        | "atomic_add_f32"
                        | "atomic_add_f32_ftz"
                        | "sub"
                        | "sub_ftz"
                        | "vsub"
                        | "mul"
                        | "mul_ftz"
                        | "vmul"
                        | "div"
                        | "vdiv"
                        | "div_ftz"
                        | "max"
                        | "max_ftz"
                        | "vmax"
                        | "min"
                        | "min_ftz"
                        | "vmin"
                ) {
                    return self.cut_expr(ve);
                }
                let mut l = self.lower(lhs, depth + 1)?;
                let mut r = self.lower(rhs, depth + 1)?;
                let is_ftz = clean_op.ends_with("_ftz");
                if is_ftz && clean_op != "div_ftz" {
                    l = self.flush_subnormal(&l)?;
                    r = self.flush_subnormal(&r)?;
                }
                let res = match clean_op {
                    "add" | "add_ftz" | "vadd" | "atomic_add_f32" | "atomic_add_f32_ftz" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (not (= (fp.isPositive {l}) (fp.isPositive {r}))))"
                        ));
                        self.bind_let(&format!("(fp.add {mode} {l} {r})"))?
                    }
                    "sub" | "sub_ftz" | "vsub" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (= (fp.isPositive {l}) (fp.isPositive {r})))"
                        ));
                        self.bind_let(&format!("(fp.sub {mode} {l} {r})"))?
                    }
                    "mul" | "mul_ftz" | "vmul" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isInfinite {r})) (and (fp.isInfinite {l}) (fp.isZero {r})))"
                        ));
                        self.bind_let(&format!("(fp.mul {mode} {l} {r})"))?
                    }
                    "div" | "vdiv" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isZero {r})) (and (fp.isInfinite {l}) (fp.isInfinite {r})))"
                        ));
                        self.divzero_conds
                            .push(format!("(and (not (fp.isZero {l})) (fp.isZero {r}))"));
                        self.bind_let(&format!("(fp.div {mode} {l} {r})"))?
                    }
                    "div_ftz" => {
                        let lf = self.flush_subnormal(&l)?;
                        let rf = self.flush_subnormal(&r)?;
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {lf}) (fp.isZero {rf})) (and (fp.isInfinite {lf}) (fp.isInfinite {rf})))"
                        ));
                        self.divzero_conds
                            .push(format!("(and (not (fp.isZero {lf})) (fp.isZero {rf}))"));
                        let raw_d = self.bind_let(&format!("(fp.div {mode} {lf} {rf})"))?;
                        return self.flush_subnormal(&raw_d);
                    }
                    "max" | "max_ftz" | "vmax" => self.bind_let(&format!("(fp.max {l} {r})"))?,
                    "min" | "min_ftz" | "vmin" => self.bind_let(&format!("(fp.min {l} {r})"))?,
                    _ => return None,
                };
                if is_ftz {
                    self.flush_subnormal(&res)
                } else {
                    Some(res)
                }
            }
            _ => self.cut_expr(ve),
        }
    }
}

fn verify_abstract_site_qf_fp(
    state: &EvalState<'_>,
    lane_ve: &ValueExpr,
    epoch: usize,
    site_label: &str,
    z3: &mut Z3Process,
) -> bool {
    let mut builder = QfFpAbstractSiteBuilder::new(state, epoch, site_label);
    let Some(out_fp) = builder.lower(lane_ve, 0) else {
        return false;
    };
    let mut smt = String::new();
    smt.push_str(&builder.decls_and_bounds);
    smt.push_str(&builder.defs);
    let mut disj = vec![format!("(fp.isNaN {out_fp})")];
    for c in builder
        .narrow_nonfinite_conds
        .iter()
        .chain(&builder.domain_conds)
        .chain(&builder.divzero_conds)
        .chain(&builder.indet_conds)
    {
        disj.push(c.clone());
    }
    smt.push_str(&format!("(assert (or {}))\n", disj.join(" ")));
    crate::smt::verify_raw_smt2_unsat(z3, &smt, 600, true)
}

fn certify_closed_fp_domain(
    raw_cfg: &CfgProgram,
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    rpo: &[usize],
    rpo_pos: &[usize],
    n_bbs: usize,
    reachable_bbs: &BTreeSet<usize>,
    reachable_edges: &BTreeSet<(usize, usize)>,
    header_trips: &BTreeMap<usize, Option<f64>>,
    has_back_edge_bbs: &BTreeSet<usize>,
    reg_epochs: &BTreeMap<String, usize>,
    state: &EvalState<'_>,
    z3: &mut Z3Process,
) -> bool {
    let mut smt = String::new();
    let mut bad_disj = Vec::new();
    let mut sym_id = 0usize;

    for (t_name, tb) in &contract.tensors {
        if !matches!(tb.elem_bytes, 2 | 4) {
            continue;
        }
        let dom = tb.value_domain.map_or(FloatValueDomain::Finite, |vd| vd);
        let init_fv = FpVal::from_domain_with_bounds(dom, tb.min_abs_f32_bits, tb.max_abs_f32_bits);
        if init_fv.bits == 0 || (init_fv.bits & NAN_BIT) != 0 || init_fv.hazard.is_some() {
            continue;
        }
        sym_id += 1;
        let sym = format!(
            "__dom_init_{sym_id}_{}",
            t_name.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
        );
        smt.push_str(&format!("(declare-const {sym} (_ FloatingPoint 8 24))\n"));
        emit_num_domain_smt2(
            &sym,
            dom,
            tb.min_abs_f32_bits,
            tb.max_abs_f32_bits,
            &mut smt,
        );
        let target_e = fpval_to_smt2_expr(&sym, &init_fv);
        bad_disj.push(format!("(not {target_e})"));
    }

    for &bb in rpo {
        if !reachable_bbs.contains(&bb) {
            continue;
        }
        let is_loop_hdr = header_trips.contains_key(&bb) || has_back_edge_bbs.contains(&bb);
        let max_trips_opt = header_trips.get(&bb).copied().flatten();
        let single_trip_hdr = is_loop_hdr && max_trips_opt.is_some_and(|t| t <= 1.0);
        if single_trip_hdr {
            if let Ok(mut c) = SmtContext::new(contract) {
                let all_loops: Vec<usize> = (0..kernel.loops.len()).collect();
                if c.bind_exec_domain(state.arch, kernel, &all_loops).is_ok() {
                    for lp in &kernel.loops {
                        if lp.header == bb {
                            let gt1 =
                                BoolExpr::cmp(CmpOp::Gt, lp.trip_count.clone(), SymExpr::Const(1));
                            if !matches!(
                                c.check_single(z3, &BoolExpr::Lit(true), &gt1, &[]),
                                Ok(SatOutcome::Unsat)
                            ) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        let bb_rpo = rpo_pos[bb];
        for phi in &raw_cfg.blocks[bb].phis {
            let Some(dst_fv) = state.reg_env.get(&phi.dst) else {
                continue;
            };
            if dst_fv.bits == 0
                || (dst_fv.bits & NAN_BIT) != 0
                || dst_fv.hazard.is_some()
                || !dst_fv.fin_lo.is_finite()
                || !dst_fv.fin_hi.is_finite()
                || dst_fv.fin_lo > dst_fv.fin_hi
            {
                continue;
            }
            if is_loop_hdr && !single_trip_hdr {
                if let Some(sum_fv) = sum_recurrence(state, phi, bb_rpo, rpo_pos, max_trips_opt) {
                    if let Some(n_f) = max_trips_opt {
                        let n_i64 = n_f as i64;
                        if let Ok(mut c) = SmtContext::new(contract) {
                            let all_loops: Vec<usize> = (0..kernel.loops.len()).collect();
                            if c.bind_exec_domain(state.arch, kernel, &all_loops).is_ok() {
                                for lp in &kernel.loops {
                                    if lp.header == bb {
                                        let gtn = BoolExpr::cmp(
                                            CmpOp::Gt,
                                            lp.trip_count.clone(),
                                            SymExpr::Const(n_i64),
                                        );
                                        if !matches!(
                                            c.check_single(z3, &BoolExpr::Lit(true), &gtn, &[]),
                                            Ok(SatOutcome::Unsat)
                                        ) {
                                            return false;
                                        }
                                    }
                                }
                            } else {
                                return false;
                            }
                        } else {
                            return false;
                        }
                        if let (Some((_, init_r)), Some((_, back_r))) = (
                            phi.incoming.iter().find(|(b, _)| rpo_pos[*b] < bb_rpo),
                            phi.incoming.iter().find(|(b, _)| rpo_pos[*b] >= bb_rpo),
                        ) {
                            if let Some(ValueExpr::Binary { op, rhs, .. }) =
                                state.val_defs.get(back_r)
                            {
                                if let ValueExpr::Var(delta_r) = rhs.as_ref() {
                                    if let Some(step_fv) = state.reg_env.get(delta_r) {
                                        let start_fv = state.lookup_reg(
                                            init_r,
                                            &BTreeMap::new(),
                                            &mut BTreeMap::new(),
                                            0,
                                        );
                                        let (dl, dh) = if op == "sub" {
                                            (-step_fv.fin_hi, -step_fv.fin_lo)
                                        } else {
                                            (step_fv.fin_lo, step_fv.fin_hi)
                                        };
                                        let dl_neg =
                                            ((outward_f32_lo(dl.min(0.0)).0) as f32).to_bits();
                                        let dh_pos =
                                            ((outward_f32_hi(dh.max(0.0)).0) as f32).to_bits();
                                        let mut cur_lo = start_fv.fin_lo;
                                        let mut cur_hi = start_fv.fin_hi;
                                        let dl_lit = f32_bits_to_smt2(dl_neg);
                                        let dh_lit = f32_bits_to_smt2(dh_pos);
                                        for _ in 1..(n_f as usize) {
                                            let prev_lo_lit = f32_bits_to_smt2(
                                                ((outward_f32_lo(cur_lo).0) as f32).to_bits(),
                                            );
                                            let prev_hi_lit = f32_bits_to_smt2(
                                                ((outward_f32_hi(cur_hi).0) as f32).to_bits(),
                                            );
                                            let (next_lo, _) = outward_f32_lo(cur_lo + dl.min(0.0));
                                            let (next_hi, _) = outward_f32_hi(cur_hi + dh.max(0.0));
                                            let next_lo_lit =
                                                f32_bits_to_smt2((next_lo as f32).to_bits());
                                            let next_hi_lit =
                                                f32_bits_to_smt2((next_hi as f32).to_bits());
                                            bad_disj.push(format!(
                                                "(fp.lt (fp.add RNE {prev_lo_lit} {dl_lit}) {next_lo_lit})"
                                            ));
                                            bad_disj.push(format!(
                                                "(fp.gt (fp.add RNE {prev_hi_lit} {dh_lit}) {next_hi_lit})"
                                            ));
                                            cur_lo = next_lo;
                                            cur_hi = next_hi;
                                        }
                                        sym_id += 1;
                                        let ssum = format!("__dom_sum_{sym_id}");
                                        let sum_e = fpval_to_smt2_expr(&ssum, &sum_fv);
                                        let dst_e = fpval_to_smt2_expr(&ssum, dst_fv);
                                        smt.push_str(&format!(
                                            "(declare-const {ssum} (_ FloatingPoint 8 24))\n(assert {sum_e})\n"
                                        ));
                                        bad_disj.push(format!("(not {dst_e})"));
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (p_bb, inc_r) in &phi.incoming {
                let is_back_edge = *p_bb < n_bbs && rpo_pos[*p_bb] >= bb_rpo;
                if single_trip_hdr && is_back_edge {
                    continue;
                }
                if !reachable_edges.contains(&(*p_bb, bb)) {
                    continue;
                }
                let inc_fv = state.lookup_reg(inc_r, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                if inc_fv.bits == 0 || (inc_fv.bits & NAN_BIT) != 0 || inc_fv.hazard.is_some() {
                    continue;
                }
                sym_id += 1;
                let sphi = format!("__dom_phi_{sym_id}");
                let inc_e = fpval_to_smt2_expr(&sphi, &inc_fv);
                let dst_e = fpval_to_smt2_expr(&sphi, dst_fv);
                smt.push_str(&format!(
                    "(declare-const {sphi} (_ FloatingPoint 8 24))\n(assert {inc_e})\n"
                ));
                bad_disj.push(format!("(not {dst_e})"));
            }
        }

        for inst in &raw_cfg.blocks[bb].insts {
            if let CfgInst::AssignVal { dst, val, .. } = inst {
                if state.phi_regs.contains(dst) || state.reg_warp0_mask.contains_key(dst) {
                    continue;
                }
                let is_exact_ieee_step = match val {
                    ValueExpr::F32(lit) => parse_const_f32(lit.trim()).is_some(),
                    ValueExpr::Bits { ty, .. } => ty == "B32",
                    ValueExpr::Unary { op, .. } => {
                        let (clean, _) = rounding(op);
                        matches!(
                            clean,
                            "copy"
                                | "initial_read"
                                | "neg"
                                | "neg_ftz"
                                | "abs"
                                | "abs_ftz"
                                | "ceil"
                                | "ceil_ftz"
                                | "sqrt"
                                | "vsqrt"
                                | "sqrt_ftz"
                                | "rcp"
                                | "rcp_ftz"
                                | "cvt_bf16"
                                | "cvt_f16"
                        )
                    }
                    ValueExpr::Binary { op, .. } => {
                        let (clean, _) = rounding(op);
                        matches!(
                            clean,
                            "add"
                                | "add_ftz"
                                | "vadd"
                                | "sub"
                                | "sub_ftz"
                                | "vsub"
                                | "mul"
                                | "mul_ftz"
                                | "vmul"
                                | "div"
                                | "vdiv"
                                | "div_ftz"
                                | "fma"
                                | "fma_ftz"
                                | "max"
                                | "max_ftz"
                                | "vmax"
                                | "min"
                                | "min_ftz"
                                | "vmin"
                        )
                    }
                    _ => false,
                };
                if !is_exact_ieee_step {
                    continue;
                }
                let Some(dst_fv) = state.reg_env.get(dst) else {
                    continue;
                };
                if dst_fv.bits == 0
                    || (dst_fv.bits & NAN_BIT) != 0
                    || dst_fv.hazard.is_some()
                    || !dst_fv.fin_lo.is_finite()
                    || !dst_fv.fin_hi.is_finite()
                    || dst_fv.fin_lo > dst_fv.fin_hi
                {
                    continue;
                }
                let Some(&ep) = reg_epochs.get(dst) else {
                    return false;
                };
                if let Some(nra_ok) =
                    verify_finite_nonlinear_step_nra(state, ep, dst, val, dst_fv, z3)
                {
                    if !nra_ok {
                        return false;
                    }
                    continue;
                }
                let mut sb = QfFpAbstractSiteBuilder::new(state, ep, dst);
                let Some(out_term) = sb.lower(val, 1) else {
                    return false;
                };
                let dst_pred = fpval_to_smt2_expr(&out_term, dst_fv);
                let mut step_smt = String::new();
                step_smt.push_str(&sb.decls_and_bounds);
                step_smt.push_str(&sb.defs);
                step_smt.push_str(&format!("(assert (not {dst_pred}))\n"));
                if !crate::smt::verify_raw_smt2_unsat(z3, &step_smt, 600, true) {
                    return false;
                }
            }
        }
    }

    if bad_disj.is_empty() {
        return true;
    }
    smt.push_str(&format!("(assert (or {}))\n", bad_disj.join(" ")));
    crate::smt::verify_raw_smt2_unsat(z3, &smt, 1200, true)
}

fn eval_branch_statically(
    bexpr: &BoolExpr,
    bool_defs: &BTreeMap<String, BoolExpr>,
    state: &EvalState<'_>,
) -> Option<bool> {
    let resolved = match bexpr {
        BoolExpr::Var(v) => match bool_defs.get(v) {
            Some(b) => b,
            None => bexpr,
        },
        BoolExpr::Not(inner) => {
            return eval_branch_statically(inner, bool_defs, state).map(|b| !b);
        }
        other => other,
    };
    if let BoolExpr::Cmp { op, lhs, rhs } = resolved {
        if *op == CmpOp::Lt {
            if let (SymExpr::Var(x_reg), SymExpr::Const(2139095040)) = (lhs.as_ref(), rhs.as_ref())
            {
                let xv = state.lookup_reg(x_reg, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                if xv.bits != 0 && (xv.bits & !(POS_ZERO | POS_FIN)) == 0 {
                    return Some(true);
                }
            }
        }
    }
    None
}

fn compute_header_trip_bounds(
    kernel: &AnalyzedKernel,
    smt_ctx: Option<&SmtContext<'_>>,
) -> BTreeMap<usize, Option<f64>> {
    let mut out: BTreeMap<usize, Option<f64>> = BTreeMap::new();
    for (lp_idx, lp) in kernel.loops.iter().enumerate() {
        let mut cur = Some(lp_idx);
        let mut total: Option<f64> = Some(1.0);
        while let Some(idx) = cur {
            let Some(item) = kernel.loops.get(idx) else {
                total = None;
                break;
            };
            let single_hi = match smt_ctx.and_then(|c| c.infer_bounds(&item.trip_count)) {
                Some((_, hi)) if hi >= 0 && hi <= 1_000_000_000 => Some((hi as f64).max(1.0)),
                _ => None,
            };
            total = match (total, single_hi) {
                (Some(acc), Some(h)) => Some(acc * h),
                _ => None,
            };
            cur = item.parent_loop;
        }
        let merged = match out.get(&lp.header).copied() {
            None => total,
            Some(Some(prev)) => match total {
                Some(t) => Some(prev.max(t)),
                None => None,
            },
            Some(None) => None,
        };
        out.insert(lp.header, merged);
    }
    out
}

fn sum_recurrence(
    state: &EvalState<'_>,
    phi: &kverify_ir::cfg::PhiNode,
    header: usize,
    rpo: &[usize],
    trips: Option<f64>,
) -> Option<FpVal> {
    let n = trips?;
    if n > 1_000_000.0 || phi.incoming.len() != 2 {
        return None;
    }
    let (_, init) = phi.incoming.iter().find(|(b, _)| rpo[*b] < header)?;
    let (_, back) = phi.incoming.iter().find(|(b, _)| rpo[*b] >= header)?;
    let ValueExpr::Binary { op, lhs, rhs, .. } = state.val_defs.get(back)? else {
        return None;
    };
    if !matches!(op.as_str(), "add" | "sub")
        || !matches!(lhs.as_ref(),ValueExpr::Var(x) if x==&phi.dst)
    {
        return None;
    }
    let ValueExpr::Var(delta) = rhs.as_ref() else {
        return None;
    };
    let step = state.reg_env.get(delta)?;
    let start = state.lookup_reg(init, &BTreeMap::new(), &mut BTreeMap::new(), 0);
    if [step, &start]
        .iter()
        .any(|v| v.bits & !FINITE_MASK != 0 || v.hazard.is_some())
    {
        return None;
    }
    let mut lo = start.fin_lo;
    let mut hi = start.fin_hi;
    let (dl, dh) = if op == "sub" {
        (-step.fin_hi, -step.fin_lo)
    } else {
        (step.fin_lo, step.fin_hi)
    };
    for _ in 1..n as usize {
        let (l, lu) = outward_f32_lo(lo + dl.min(0.0));
        let (h, hu) = outward_f32_hi(hi + dh.max(0.0));
        if lu || hu {
            return None;
        }
        lo = l;
        hi = h;
    }
    Some(FpVal::with_interval(
        bits_from_finite_interval(lo, hi) | start.bits,
        lo,
        hi,
    ))
}

fn widen_loop_phi(prev: &FpVal, cur: FpVal, max_trips: Option<f64>) -> FpVal {
    let mut out = prev.join(&cur);
    if (prev.bits & FINITE_MASK) != 0 && (cur.bits & FINITE_MASK) != 0 {
        if cur.fin_hi > prev.fin_hi {
            let delta = cur.fin_hi - prev.fin_hi;
            match max_trips {
                Some(t) if prev.fin_hi + delta * t <= F32_MAX_F64 => {
                    let (hi, ovf) = outward_f32_hi(prev.fin_hi + delta * t);
                    out.fin_hi = hi;
                    if ovf {
                        out.bits |= POS_INF;
                    }
                    out.bits |= bits_from_finite_interval(out.fin_lo, out.fin_hi);
                }
                _ => {
                    out.fin_hi = F32_MAX_F64;
                    out.bits |= POS_FIN | POS_INF;
                }
            }
        }
        if cur.fin_lo < prev.fin_lo {
            let delta = prev.fin_lo - cur.fin_lo;
            match max_trips {
                Some(t) if prev.fin_lo - delta * t >= -F32_MAX_F64 => {
                    let (lo, ovf) = outward_f32_lo(prev.fin_lo - delta * t);
                    out.fin_lo = lo;
                    if ovf {
                        out.bits |= NEG_INF;
                    }
                    out.bits |= bits_from_finite_interval(out.fin_lo, out.fin_hi);
                }
                _ => {
                    out.fin_lo = -F32_MAX_F64;
                    out.bits |= NEG_FIN | NEG_INF;
                }
            }
        }
    }
    out
}

fn conversion_bounds(state: &EvalState<'_>) -> BTreeMap<String, (i128, i128)> {
    let mut bounds = BTreeMap::new();
    for expr in state.sym_defs.values() {
        let SymExpr::Var(name) = expr else {
            continue;
        };
        let mut parts = name.split(':');
        let (Some(tag), Some(source), Some(_)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (min, max) = if tag.starts_with("__f2i_u32_") {
            (0.0, 4_294_967_040.0)
        } else if tag.starts_with("__f2i_s32_") {
            (-2_147_483_648.0, 2_147_483_520.0)
        } else if tag.starts_with("__f2i_s64_") {
            (-9_223_372_036_854_775_808.0, 9_223_371_487_098_961_920.0)
        } else if tag.starts_with("__f2i_u64_") {
            (0.0, 18_446_742_974_197_923_840.0)
        } else {
            continue;
        };
        let Some(fp) = state.reg_env.get(source) else {
            continue;
        };
        if fp.bits & !FINITE_MASK != 0 || fp.hazard.is_some() || state.phi_regs.contains(source) {
            continue;
        }
        let round = |v: f64| {
            if tag.ends_with("_true") && v.abs() < f64::from(f32::MIN_POSITIVE) {
                0.0
            } else if tag.contains("_rzi_") {
                v.trunc()
            } else if tag.contains("_rpi_") {
                v.ceil()
            } else if tag.contains("_rmi_") {
                v.floor()
            } else {
                v.round_ties_even()
            }
        };
        let lo = round(fp.fin_lo);
        let hi = round(fp.fin_hi);
        if lo >= min && hi <= max && lo <= hi {
            bounds.insert(name.clone(), (lo as i128, hi as i128));
        }
    }
    bounds
}

fn instantiate_sym_for_f2i_instance(
    expr: &SymExpr,
    inst_tag: Option<&str>,
    has_nd_grid: bool,
    all_ob_vars: &BTreeSet<String>,
) -> SymExpr {
    let Some(tag) = inst_tag else {
        return expr.clone();
    };
    if let Some(idx_s) = tag.strip_prefix("blk_") {
        let mut out =
            kverify_ir::expr::subst_sym(expr, "tid", &SymExpr::Var(format!("__kv_tid{idx_s}")));
        out = kverify_ir::expr::subst_sym(
            &out,
            "sub_block_idx",
            &SymExpr::Var(format!("__kv_sb{idx_s}")),
        );
        out = kverify_ir::expr::subst_sym(
            &out,
            "__dma_row",
            &SymExpr::Var(format!("__dma_row_{idx_s}")),
        );
        if has_nd_grid {
            out = kverify_ir::expr::subst_sym(&out, "block_idx", &SymExpr::Const(0));
            out = kverify_ir::expr::subst_sym(
                &out,
                "ctaid_x",
                &SymExpr::Var(format!("__kv_ctaid_x_{idx_s}")),
            );
            out = kverify_ir::expr::subst_sym(
                &out,
                "ctaid_y",
                &SymExpr::Var(format!("__kv_ctaid_y_{idx_s}")),
            );
            out = kverify_ir::expr::subst_sym(
                &out,
                "ctaid_z",
                &SymExpr::Var(format!("__kv_ctaid_z_{idx_s}")),
            );
        } else {
            out = kverify_ir::expr::subst_sym(
                &out,
                "block_idx",
                &SymExpr::Var(format!("__kv_b{idx_s}")),
            );
        }
        let iv_pref = format!("__kv_iv{idx_s}_");
        for v in all_ob_vars {
            if let Some(orig_iv) = v.strip_prefix(&iv_pref) {
                out = kverify_ir::expr::subst_sym(&out, orig_iv, &SymExpr::Var(v.clone()));
            }
        }
        return crate::smt::suffix_opaque_vars_sym(&out, &format!("@{tag}"));
    }
    if let Some(side) = tag.strip_prefix("thr_") {
        let mut out =
            kverify_ir::expr::subst_sym(expr, "tid", &SymExpr::Var(format!("__kv_tid_{side}")));
        let iv_pref = format!("__kv_iv_{side}_");
        for v in all_ob_vars {
            if let Some(orig_iv) = v.strip_prefix(&iv_pref) {
                out = kverify_ir::expr::subst_sym(&out, orig_iv, &SymExpr::Var(v.clone()));
            }
        }
        return crate::smt::suffix_opaque_vars_sym(&out, &format!("@{tag}"));
    }
    expr.clone()
}

fn instantiate_bool_for_f2i_instance(
    bexpr: &BoolExpr,
    inst_tag: Option<&str>,
    has_nd_grid: bool,
    all_ob_vars: &BTreeSet<String>,
) -> BoolExpr {
    let Some(tag) = inst_tag else {
        return bexpr.clone();
    };
    if let Some(idx_s) = tag.strip_prefix("blk_") {
        let mut out =
            kverify_ir::expr::subst_bool(bexpr, "tid", &SymExpr::Var(format!("__kv_tid{idx_s}")));
        out = kverify_ir::expr::subst_bool(
            &out,
            "sub_block_idx",
            &SymExpr::Var(format!("__kv_sb{idx_s}")),
        );
        out = kverify_ir::expr::subst_bool(
            &out,
            "__dma_row",
            &SymExpr::Var(format!("__dma_row_{idx_s}")),
        );
        if has_nd_grid {
            out = kverify_ir::expr::subst_bool(&out, "block_idx", &SymExpr::Const(0));
            out = kverify_ir::expr::subst_bool(
                &out,
                "ctaid_x",
                &SymExpr::Var(format!("__kv_ctaid_x_{idx_s}")),
            );
            out = kverify_ir::expr::subst_bool(
                &out,
                "ctaid_y",
                &SymExpr::Var(format!("__kv_ctaid_y_{idx_s}")),
            );
            out = kverify_ir::expr::subst_bool(
                &out,
                "ctaid_z",
                &SymExpr::Var(format!("__kv_ctaid_z_{idx_s}")),
            );
        } else {
            out = kverify_ir::expr::subst_bool(
                &out,
                "block_idx",
                &SymExpr::Var(format!("__kv_b{idx_s}")),
            );
        }
        let iv_pref = format!("__kv_iv{idx_s}_");
        for v in all_ob_vars {
            if let Some(orig_iv) = v.strip_prefix(&iv_pref) {
                out = kverify_ir::expr::subst_bool(&out, orig_iv, &SymExpr::Var(v.clone()));
            }
        }
        return crate::smt::suffix_opaque_vars_bool(&out, &format!("@{tag}"));
    }
    if let Some(side) = tag.strip_prefix("thr_") {
        let mut out =
            kverify_ir::expr::subst_bool(bexpr, "tid", &SymExpr::Var(format!("__kv_tid_{side}")));
        let iv_pref = format!("__kv_iv_{side}_");
        for v in all_ob_vars {
            if let Some(orig_iv) = v.strip_prefix(&iv_pref) {
                out = kverify_ir::expr::subst_bool(&out, orig_iv, &SymExpr::Var(v.clone()));
            }
        }
        return crate::smt::suffix_opaque_vars_bool(&out, &format!("@{tag}"));
    }
    bexpr.clone()
}

fn instantiate_val_for_f2i_instance(
    ve: &ValueExpr,
    inst_tag: Option<&str>,
    has_nd_grid: bool,
    all_ob_vars: &BTreeSet<String>,
) -> ValueExpr {
    match ve {
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => ValueExpr::Input {
            tensor: tensor.clone(),
            byte_offset: instantiate_sym_for_f2i_instance(
                byte_offset,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            ),
        },
        ValueExpr::FromInt(se, bits, signed) => ValueExpr::FromInt(
            instantiate_sym_for_f2i_instance(se, inst_tag, has_nd_grid, all_ob_vars),
            *bits,
            *signed,
        ),
        ValueExpr::Unary { op, arg } => ValueExpr::Unary {
            op: op.clone(),
            arg: Box::new(instantiate_val_for_f2i_instance(
                arg,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
        },
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => ValueExpr::Binary {
            op: op.clone(),
            lhs: Box::new(instantiate_val_for_f2i_instance(
                lhs,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
            rhs: Box::new(instantiate_val_for_f2i_instance(
                rhs,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
            commutative: *commutative,
        },
        ValueExpr::Select {
            cond,
            cond_bool,
            then_val,
            else_val,
        } => ValueExpr::Select {
            cond: cond.clone(),
            cond_bool: cond_bool.as_ref().map(|cb| {
                Box::new(instantiate_bool_for_f2i_instance(
                    cb,
                    inst_tag,
                    has_nd_grid,
                    all_ob_vars,
                ))
            }),
            then_val: Box::new(instantiate_val_for_f2i_instance(
                then_val,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
            else_val: Box::new(instantiate_val_for_f2i_instance(
                else_val,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
        },
        ValueExpr::Reduce {
            op,
            elem_count,
            topology,
            arg,
        } => ValueExpr::Reduce {
            op: op.clone(),
            elem_count: *elem_count,
            topology: *topology,
            arg: Box::new(instantiate_val_for_f2i_instance(
                arg,
                inst_tag,
                has_nd_grid,
                all_ob_vars,
            )),
        },
        other => other.clone(),
    }
}

struct F2iFpCompiler<'a> {
    contract: &'a KernelContract,
    decls: String,
    defs: String,
    tensor_leaves: Vec<(String, String, Option<SymExpr>)>,
    int_bool_bindings: Vec<(String, BoolExpr)>,
    source_formats: BTreeMap<String, String>,
    temp_counter: usize,
}

impl<'a> F2iFpCompiler<'a> {
    fn emit_tensor_domain(&mut self, sym: &str, tensor: &str) {
        let Some(tb) = self.contract.tensors.get(tensor) else {
            return;
        };
        if let Some(dom) = tb.value_domain {
            emit_num_domain_smt2(
                sym,
                dom,
                tb.min_abs_f32_bits,
                tb.max_abs_f32_bits,
                &mut self.decls,
            );
        } else {
            if let Some(min_b) = tb.min_abs_f32_bits {
                self.decls.push_str(&format!(
                    "(assert (fp.geq (fp.abs {sym}) {}))\n",
                    f32_bits_to_smt2(min_b)
                ));
            }
            if let Some(max_b) = tb.max_abs_f32_bits {
                self.decls.push_str(&format!(
                    "(assert (or (fp.isInfinite {sym}) (fp.leq (fp.abs {sym}) {})))\n",
                    f32_bits_to_smt2(max_b)
                ));
            }
        }
    }

    fn bind_temp(&mut self, expr_smt: String) -> String {
        let idx = self.temp_counter;
        self.temp_counter += 1;
        let name = format!("__f2i_fp_t_{idx}");
        self.defs.push_str(&format!(
            "(define-fun {name} () (_ FloatingPoint 8 24) {expr_smt})\n"
        ));
        name
    }

    fn compile(&mut self, ve: &ValueExpr) -> Option<String> {
        match ve {
            ValueExpr::F32(s) => {
                let f = parse_const_f32(s.trim())?;
                Some(f32_bits_to_smt2(f.to_bits()))
            }
            ValueExpr::Bits {
                width: 32, value, ..
            } => {
                let b = u32::try_from(*value).ok()?;
                Some(f32_bits_to_smt2(b))
            }
            ValueExpr::FromInt(se, bits, signed) => int_to_fp_smt(se, *bits, *signed),
            ValueExpr::Unary { op, arg }
                if (op == "ext_bf16" || op == "ext_f16")
                    && matches!(arg.as_ref(), ValueExpr::Input { .. }) =>
            {
                let ValueExpr::Input {
                    tensor,
                    byte_offset,
                } = arg.as_ref()
                else {
                    return None;
                };
                let tb = self.contract.tensors.get(tensor)?;
                if tb.elem_bytes != 2 {
                    return None;
                }
                let idx = self.tensor_leaves.len();
                let sym = format!("__fp_f2i_in_{idx}");
                let fmt = if op == "ext_bf16" { "8 8" } else { "5 11" };
                self.decls.push_str(&format!(
                    "(declare-const {sym}_source (_ FloatingPoint {fmt}))\n(declare-const {sym} (_ FloatingPoint 8 24))\n(assert (= {sym} ((_ to_fp 8 24) RNE {sym}_source)))\n"
                ));
                self.emit_tensor_domain(&sym, tensor);
                self.source_formats.insert(sym.clone(), op.clone());
                self.tensor_leaves
                    .push((sym.clone(), tensor.clone(), Some(byte_offset.clone())));
                Some(sym)
            }
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                let tb = self.contract.tensors.get(tensor)?;
                if tb.elem_bytes != 4 {
                    return None;
                }
                let idx = self.tensor_leaves.len();
                let sym = format!("__fp_f2i_in_{idx}");
                self.decls
                    .push_str(&format!("(declare-const {sym} (_ FloatingPoint 8 24))\n"));
                self.emit_tensor_domain(&sym, tensor);
                self.tensor_leaves
                    .push((sym.clone(), tensor.clone(), Some(byte_offset.clone())));
                Some(sym)
            }
            ValueExpr::Var(pk) => {
                let sb = self.contract.scalar_bindings.get(pk)?;
                if let Some(rb) = sb.raw_bits {
                    let b = u32::try_from(rb).ok()?;
                    return Some(f32_bits_to_smt2(b));
                }
                if sb.value_domain.is_none()
                    && sb.min_abs_f32_bits.is_none()
                    && sb.max_abs_f32_bits.is_none()
                {
                    let f = sb.expr.trim().parse::<f32>().ok()?;
                    if !f.is_finite() {
                        return None;
                    }
                    return Some(f32_bits_to_smt2(f.to_bits()));
                }
                let clean: String = pk
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                let sym = format!("__fp_f2i_param_{}_{}", clean, self.temp_counter);
                self.temp_counter += 1;
                self.decls
                    .push_str(&format!("(declare-const {sym} (_ FloatingPoint 8 24))\n"));
                emit_num_domain_smt2(
                    &sym,
                    sb.value_domain.map_or(FloatValueDomain::Finite, |d| d),
                    sb.min_abs_f32_bits,
                    sb.max_abs_f32_bits,
                    &mut self.decls,
                );
                Some(sym)
            }
            ValueExpr::Unary { op, arg } => {
                let a = self.compile(arg)?;
                let expr = match op.as_str() {
                    "neg" | "vneg" => format!("(fp.neg {a})"),
                    "abs" | "vabs" => format!("(fp.abs {a})"),
                    "sqrt" | "vsqrt" => format!("(fp.sqrt RNE {a})"),
                    "saturate" => saturate(&a),
                    "cvt_bf16" | "cvt_f16" => narrow_float_smt(op, &a, "RNE")?,
                    _ => return None,
                };
                Some(self.bind_temp(expr))
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let a = self.compile(lhs)?;
                let b = self.compile(rhs)?;
                let expr = match op.as_str() {
                    "add" | "vadd" => format!("(fp.add RNE {a} {b})"),
                    "sub" | "vsub" => format!("(fp.sub RNE {a} {b})"),
                    "mul" | "vmul" => format!("(fp.mul RNE {a} {b})"),
                    "div" | "vdiv" => format!("(fp.div RNE {a} {b})"),
                    "max" | "vmax" => format!("(fp.max {a} {b})"),
                    "min" | "vmin" => format!("(fp.min {a} {b})"),
                    _ => return None,
                };
                Some(self.bind_temp(expr))
            }
            ValueExpr::Select {
                cond_bool: Some(cb),
                then_val,
                else_val,
                ..
            } => {
                let t = self.compile(then_val)?;
                let e = self.compile(else_val)?;
                let b_idx = self.int_bool_bindings.len();
                let bname = format!("__f2i_sel_cond_{b_idx}");
                self.int_bool_bindings.push((bname.clone(), (**cb).clone()));
                Some(self.bind_temp(format!("(ite {bname} {t} {e})")))
            }
            _ => None,
        }
    }
}

pub(crate) struct F2iJointPreimageQuery {
    pub script: String,
    pub tensor_leaves: Vec<(String, String, Option<SymExpr>)>,
    pub int_bool_bindings: Vec<(String, BoolExpr)>,
    pub source_formats: BTreeMap<String, String>,
}

pub(crate) fn build_f2i_joint_preimage_query(
    targets: &[(String, i64)],
    f2i_sources: &BTreeMap<String, ValueExpr>,
    contract: &KernelContract,
    all_ob_vars: &BTreeSet<String>,
) -> Option<F2iJointPreimageQuery> {
    let mut comp = F2iFpCompiler {
        contract,
        decls: String::new(),
        defs: String::new(),
        tensor_leaves: Vec::new(),
        int_bool_bindings: Vec::new(),
        source_formats: BTreeMap::new(),
        temp_counter: 0,
    };
    let mut assertions = String::new();
    let has_nd_grid = contract.has_nd_grid();

    for (fv, raw_k) in targets {
        let (base_fv, inst_opt) = match fv.split_once('@') {
            Some((b, inst)) => (b, Some(inst)),
            None => (fv.as_str(), None),
        };
        let base_ve = f2i_sources.get(base_fv)?;
        let inst_ve = instantiate_val_for_f2i_instance(base_ve, inst_opt, has_nd_grid, all_ob_vars);
        let tag = base_fv.split(':').next()?;
        if let Some(pred) = tag.strip_prefix("__f2i_cmpf_") {
            let ValueExpr::Binary { lhs, rhs, .. } = &inst_ve else {
                return None;
            };
            let fa = comp.compile(lhs)?;
            let fb = comp.compile(rhs)?;
            let cmp_smt = match pred {
                "false" => "false".to_string(),
                "true" => "true".to_string(),
                "oeq" => format!("(fp.eq {fa} {fb})"),
                "ogt" => format!("(fp.gt {fa} {fb})"),
                "oge" => format!("(fp.geq {fa} {fb})"),
                "olt" => format!("(fp.lt {fa} {fb})"),
                "ole" => format!("(fp.leq {fa} {fb})"),
                "one" => format!(
                    "(and (not (fp.isNaN {fa})) (not (fp.isNaN {fb})) (not (fp.eq {fa} {fb})))"
                ),
                "ord" => format!("(and (not (fp.isNaN {fa})) (not (fp.isNaN {fb})))"),
                "ueq" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (fp.eq {fa} {fb}))"),
                "ugt" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (fp.gt {fa} {fb}))"),
                "uge" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (fp.geq {fa} {fb}))"),
                "ult" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (fp.lt {fa} {fb}))"),
                "ule" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (fp.leq {fa} {fb}))"),
                "une" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}) (not (fp.eq {fa} {fb})))"),
                "uno" => format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}))"),
                _ => return None,
            };
            if *raw_k == 1 {
                assertions.push_str(&format!("(assert {cmp_smt})\n"));
            } else if *raw_k == 0 {
                assertions.push_str(&format!("(assert (not {cmp_smt}))\n"));
            } else {
                return None;
            }
            continue;
        }
        let term = comp.compile(&inst_ve)?;
        let rm = if tag.contains("_rzi_") {
            "RTZ"
        } else if tag.contains("_rpi_") {
            "RTP"
        } else if tag.contains("_rmi_") {
            "RTN"
        } else {
            "RNE"
        };
        let st = if tag.ends_with("_true") {
            comp.bind_temp(format!(
                "(ite (fp.isSubnormal {term}) (_ +zero 8 24) {term})"
            ))
        } else {
            term
        };
        if tag.starts_with("__f2i_s32_") {
            let sv = i32::try_from(*raw_k).ok()?;
            assertions.push_str(&format!(
                "(assert (and (not (fp.isNaN {st})) (not (fp.isInfinite {st})) (fp.geq {st} ((_ to_fp 8 24) #xcf000000)) (fp.lt {st} ((_ to_fp 8 24) #x4f000000)) (= ((_ fp.to_sbv 32) {rm} {st}) #x{:08x})))\n",
                sv as u32
            ));
        } else if tag.starts_with("__f2i_u32_") {
            let uv = u32::try_from(*raw_k).ok()?;
            assertions.push_str(&format!(
                "(assert (and (not (fp.isNaN {st})) (not (fp.isInfinite {st})) (fp.gt {st} ((_ to_fp 8 24) #xbf800000)) (fp.lt {st} ((_ to_fp 8 24) #x4f800000)) (= ((_ fp.to_ubv 32) {rm} {st}) #x{:08x})))\n",
                uv
            ));
        } else if tag.starts_with("__f2i_s64_") {
            assertions.push_str(&format!(
                "(assert (and (not (fp.isNaN {st})) (not (fp.isInfinite {st})) (fp.geq {st} ((_ to_fp 8 24) #xdf000000)) (fp.lt {st} ((_ to_fp 8 24) #x5f000000)) (= ((_ fp.to_sbv 64) {rm} {st}) #x{:016x})))\n",
                *raw_k as u64
            ));
        } else if tag.starts_with("__f2i_u64_") {
            assertions.push_str(&format!(
                "(assert (and (not (fp.isNaN {st})) (not (fp.isInfinite {st})) (fp.gt {st} ((_ to_fp 8 24) #xbf800000)) (fp.lt {st} ((_ to_fp 8 24) #x5f800000)) (= ((_ fp.to_ubv 64) {rm} {st}) #x{:016x})))\n",
                *raw_k as u64
            ));
        } else {
            return None;
        }
    }

    Some(F2iJointPreimageQuery {
        script: format!("{}{}{}", comp.decls, comp.defs, assertions),
        tensor_leaves: comp.tensor_leaves,
        int_bool_bindings: comp.int_bool_bindings,
        source_formats: comp.source_formats,
    })
}

pub fn verify_numerical_domain(
    raw_cfg: &CfgProgram,
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>, BTreeMap<String, (i128, i128)>) {
    let n_bbs = raw_cfg.blocks.len();
    if n_bbs == 0 {
        return (
            Vec::new(),
            vec!["Missing numeric control flow".into()],
            BTreeMap::new(),
        );
    }
    let mut succs = vec![Vec::new(); n_bbs];
    let mut preds = vec![Vec::new(); n_bbs];
    for b in &raw_cfg.blocks {
        for dst in b.term.successors() {
            if dst < n_bbs {
                succs[b.id].push(dst);
                if !preds[dst].contains(&b.id) {
                    preds[dst].push(b.id);
                }
            }
        }
    }
    let dom = compute_dominators_from_adj(n_bbs, raw_cfg.entry, &succs, &preds);

    let mut smt_ctx = SmtContext::new(contract).ok();
    if let Some(ctx) = &mut smt_ctx {
        let all_loops: Vec<usize> = (0..kernel.loops.len()).collect();
        let _ = ctx.bind_exec_domain(arch, kernel, &all_loops);
    }

    let header_trips = compute_header_trip_bounds(kernel, smt_ctx.as_ref());
    let mut rpo_pos = vec![usize::MAX; n_bbs];
    for (idx, &b_id) in dom.rpo.iter().enumerate() {
        if b_id < n_bbs {
            rpo_pos[b_id] = idx;
        }
    }
    let mut has_back_edge_bbs: BTreeSet<usize> = BTreeSet::new();
    for (rpo_i, &bb) in dom.rpo.iter().enumerate() {
        for &p in &preds[bb] {
            if p < n_bbs && rpo_pos[p] >= rpo_i {
                has_back_edge_bbs.insert(bb);
            }
        }
    }

    let mut sym_defs: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut val_defs: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut bool_defs: BTreeMap<String, BoolExpr> = BTreeMap::new();
    let mut def_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut phi_regs: BTreeSet<String> = BTreeSet::new();

    for &bb in &dom.rpo {
        for phi in &raw_cfg.blocks[bb].phis {
            phi_regs.insert(phi.dst.clone());
        }
        for inst in &raw_cfg.blocks[bb].insts {
            match inst {
                CfgInst::AssignSym { dst, expr, .. } => {
                    sym_defs.insert(dst.clone(), expr.clone());
                }
                CfgInst::AssignVal { dst, val, .. } => {
                    let cnt = def_counts.entry(dst.clone()).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        phi_regs.insert(dst.clone());
                    }
                    val_defs.insert(dst.clone(), val.clone());
                }
                CfgInst::AssignBool { dst, expr, .. } => {
                    bool_defs.insert(dst.clone(), expr.clone());
                }
                _ => {}
            }
        }
    }

    let mut int_regs: BTreeSet<_> = sym_defs.keys().cloned().collect();
    for &bb in &dom.rpo {
        for phi in &raw_cfg.blocks[bb].phis {
            if !phi.incoming.is_empty()
                && phi.incoming.iter().all(|(_, n)| {
                    int_regs.contains(n)
                        && matches!(val_defs.get(n), None | Some(ValueExpr::Bits { .. }))
                })
            {
                int_regs.insert(phi.dst.clone());
            }
        }
    }
    let mut zero_writes = BTreeSet::new();
    for (name, tensor) in &contract.tensors {
        if tensor.access != "read_write" || kernel.lifecycle_ops.iter().any(|e| e.target == *name) {
            continue;
        }
        let mut stores = kernel
            .mem_ops
            .iter()
            .filter(|m| m.space == "gm" && m.buffer == *name && m.kind != MemKind::Read)
            .peekable();
        if stores.peek().is_some() && stores.all(|m|{
            m.kind==MemKind::Write && m.alignment_req>=tensor.elem_bytes && m.alignment_req%tensor.elem_bytes==0
            && kverify_ir::expr::cancel_affine_difference(&m.logical_hi,&m.logical_lo)==SymExpr::Const(tensor.elem_bytes)
            && matches!(&m.value_expr,Some(ValueExpr::Bits{width,value:0,..}) if i64::from(*width)==tensor.elem_bytes*8)
        }){
            zero_writes.insert(name.clone());
            z3.record(&format!("memory_join tensor={name} initial_or_zero width={}",tensor.elem_bytes));
        }
    }
    let mut state = EvalState {
        zero_writes,
        arch,
        contract,
        smt_ctx,
        sym_defs,
        val_defs,
        phi_regs,
        reg_env: BTreeMap::new(),
        sram_env: BTreeMap::new(),
        sram_bool: BTreeMap::new(),
        reg_warp0_mask: BTreeMap::new(),
        nonzero_addresses: BTreeMap::new(),
    };

    let mut reachable_bbs = BTreeSet::new();
    let mut reachable_edges = BTreeSet::new();
    let mut store_epochs: BTreeMap<usize, usize> = BTreeMap::new();
    let mut reg_epochs: BTreeMap<String, usize> = BTreeMap::new();

    let mut closed = false;
    for pass_idx in 0..=8 {
        let prev_bool = state.sram_bool.clone();
        let prev_edges = reachable_edges.clone();
        let prev_reg = state.reg_env.clone();
        let prev_sram = state.sram_env.clone();

        reachable_bbs.clear();
        reachable_edges.clear();
        reachable_bbs.insert(raw_cfg.entry);
        let mut cur_epoch = 0usize;
        let mut saw_barrier_since_write = false;

        for &bb in &dom.rpo {
            if bb != raw_cfg.entry {
                let has_in = preds[bb]
                    .iter()
                    .any(|&p| reachable_edges.contains(&(p, bb)));
                if !has_in {
                    continue;
                }
                reachable_bbs.insert(bb);
            }

            let is_loop_hdr = header_trips.contains_key(&bb) || has_back_edge_bbs.contains(&bb);
            let max_trips_opt = match header_trips.get(&bb) {
                Some(&t) => t,
                None => None,
            };

            for phi in &raw_cfg.blocks[bb].phis {
                let single_trip_hdr = is_loop_hdr && max_trips_opt.is_some_and(|t| t <= 1.0);
                let bb_rpo = rpo_pos[bb];
                let mut acc: Option<FpVal> = None;
                for (p_bb, inc_r) in &phi.incoming {
                    let is_back_edge = *p_bb < n_bbs && rpo_pos[*p_bb] >= bb_rpo;
                    if single_trip_hdr && is_back_edge {
                        continue;
                    }
                    if !reachable_edges.contains(&(*p_bb, bb)) && is_back_edge {
                        if let Some(existing) = state.reg_env.get(inc_r).cloned() {
                            acc = Some(match acc {
                                None => existing,
                                Some(cur) => cur.join(&existing),
                            });
                        }
                        continue;
                    }
                    if reachable_edges.contains(&(*p_bb, bb)) {
                        let iv = state.lookup_reg(inc_r, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                        acc = Some(match acc {
                            None => iv,
                            Some(cur) => cur.join(&iv),
                        });
                    }
                }
                if let Some(mut joined) = acc {
                    if is_loop_hdr && !single_trip_hdr && pass_idx > 0 {
                        if let Some(summary) =
                            sum_recurrence(&state, phi, bb_rpo, &rpo_pos, max_trips_opt)
                        {
                            joined = summary;
                        } else if pass_idx < 8 {
                            if let Some(prev_v) = prev_reg.get(&phi.dst) {
                                joined = widen_loop_phi(
                                    prev_v,
                                    joined,
                                    if pass_idx >= 5 { None } else { max_trips_opt },
                                );
                            }
                        }
                    }
                    joined.ssa_origin = Some(phi.dst.clone());
                    state.reg_env.insert(phi.dst.clone(), joined);
                }
                if !is_loop_hdr && phi.incoming.len() == 2 {
                    let (p0, r0) = &phi.incoming[0];
                    let (p1, r1) = &phi.incoming[1];
                    let v0 = state.lookup_reg(r0, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                    let v1 = state.lookup_reg(r1, &BTreeMap::new(), &mut BTreeMap::new(), 0);
                    let z0 = v0.bits != 0 && (v0.bits & !ZERO_MASK) == 0 && v0.hazard.is_none();
                    let z1 = v1.bits != 0 && (v1.bits & !ZERO_MASK) == 0 && v1.hazard.is_none();
                    let pair_opt = if z0 && !z1 {
                        Some((*p0, r1.as_str()))
                    } else if z1 && !z0 {
                        Some((*p1, r0.as_str()))
                    } else {
                        None
                    };
                    if let Some((p_zero, nz_reg)) = pair_opt {
                        if let Some(existing_m) = state.reg_warp0_mask.get(nz_reg) {
                            state
                                .reg_warp0_mask
                                .insert(phi.dst.clone(), existing_m.clone());
                        } else if let Terminator::Branch {
                            cond_expr,
                            then_bb,
                            else_bb,
                            ..
                        } = &raw_cfg.blocks[p_zero].term
                        {
                            let (mut inv, mut cur_c) = (false, cond_expr);
                            while let BoolExpr::Not(inner) = cur_c {
                                inv = !inv;
                                cur_c = inner;
                            }
                            let resolved_c = match cur_c {
                                BoolExpr::Var(vn) => bool_defs
                                    .get(vn)
                                    .cloned()
                                    .map_or_else(|| cur_c.clone(), |b| b),
                                _ => cur_c.clone(),
                            };
                            let (mut inv2, mut inner_c) = (inv, &resolved_c);
                            while let BoolExpr::Not(inner) = inner_c {
                                inv2 = !inv2;
                                inner_c = inner;
                            }
                            let zero_when_true = if inv2 {
                                *else_bb == bb && *then_bb != bb
                            } else {
                                *then_bb == bb && *else_bb != bb
                            };
                            let zero_when_false = if inv2 {
                                *then_bb == bb && *else_bb != bb
                            } else {
                                *else_bb == bb && *then_bb != bb
                            };
                            let active_lanes_opt =
                                if let (Some(ctx), BoolExpr::Cmp { op, lhs, rhs }) =
                                    (state.smt_ctx.as_ref(), inner_c)
                                {
                                    let l_res = resolve_raw_sym(lhs, &state.sym_defs);
                                    let r_res = resolve_raw_sym(rhs, &state.sym_defs);
                                    let l_is_tid = matches!(l_res, SymExpr::Var(v) if v == "tid");
                                    let r_is_tid = matches!(r_res, SymExpr::Var(v) if v == "tid");
                                    if zero_when_true {
                                        match (*op, l_is_tid, r_is_tid) {
                                            (CmpOp::Ge, true, false) => {
                                                ctx.infer_bounds(r_res).map(|(_, hi)| hi)
                                            }
                                            (CmpOp::Gt, true, false) => {
                                                ctx.infer_bounds(r_res).map(|(_, hi)| hi + 1)
                                            }
                                            (CmpOp::Le, false, true) => {
                                                ctx.infer_bounds(l_res).map(|(_, hi)| hi)
                                            }
                                            (CmpOp::Lt, false, true) => {
                                                ctx.infer_bounds(l_res).map(|(_, hi)| hi + 1)
                                            }
                                            _ => None,
                                        }
                                    } else if zero_when_false {
                                        match (*op, l_is_tid, r_is_tid) {
                                            (CmpOp::Lt, true, false) => {
                                                ctx.infer_bounds(r_res).map(|(_, hi)| hi)
                                            }
                                            (CmpOp::Le, true, false) => {
                                                ctx.infer_bounds(r_res).map(|(_, hi)| hi + 1)
                                            }
                                            (CmpOp::Gt, false, true) => {
                                                ctx.infer_bounds(l_res).map(|(_, hi)| hi)
                                            }
                                            (CmpOp::Ge, false, true) => {
                                                ctx.infer_bounds(l_res).map(|(_, hi)| hi + 1)
                                            }
                                            _ => None,
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                            if let Some(hi) = active_lanes_opt {
                                if (1..=i128::from(arch.warp_threads)).contains(&hi) {
                                    let m = (0..hi as i64).collect();
                                    state.reg_warp0_mask.insert(phi.dst.clone(), m);
                                }
                            }
                        }
                    } else if let (Some(m0), Some(m1)) =
                        (state.reg_warp0_mask.get(r0), state.reg_warp0_mask.get(r1))
                    {
                        state
                            .reg_warp0_mask
                            .insert(phi.dst.clone(), m0.union(m1).copied().collect());
                    }
                }
            }

            for inst in &raw_cfg.blocks[bb].insts {
                match inst {
                    CfgInst::GlobalBarrier => {
                        saw_barrier_since_write = true;
                    }
                    CfgInst::SyncEvent { kind, .. } => {
                        if *kind == SyncKind::Barrier {
                            saw_barrier_since_write = true;
                        }
                    }
                    CfgInst::AssignVal { dst, val, .. } => {
                        reg_epochs.insert(dst.clone(), cur_epoch);
                        match val {
                            ValueExpr::Unary { op, arg } if op.starts_with("shfl_bfly:") => {
                                if let (Ok(k), ValueExpr::Var(src)) =
                                    (op["shfl_bfly:".len()..].parse::<u32>(), arg.as_ref())
                                {
                                    if i64::from(k) < arch.warp_threads
                                        && (arch.warp_threads as u64).is_power_of_two()
                                    {
                                        if let Some(m) = state.reg_warp0_mask.get(src) {
                                            let pm =
                                                m.iter().map(|lane| lane ^ i64::from(k)).collect();
                                            state.reg_warp0_mask.insert(dst.clone(), pm);
                                        }
                                    }
                                }
                            }
                            ValueExpr::Unary { op, arg } if op == "copy" => {
                                if let ValueExpr::Var(src) = arg.as_ref() {
                                    if let Some(m) = state.reg_warp0_mask.get(src) {
                                        state.reg_warp0_mask.insert(dst.clone(), m.clone());
                                    }
                                }
                            }
                            ValueExpr::Binary { op, lhs, rhs, .. }
                                if op == "add" || op == "vadd" =>
                            {
                                if let (ValueExpr::Var(la), ValueExpr::Var(rb)) =
                                    (lhs.as_ref(), rhs.as_ref())
                                {
                                    if let (Some(ma), Some(mb)) =
                                        (state.reg_warp0_mask.get(la), state.reg_warp0_mask.get(rb))
                                    {
                                        state
                                            .reg_warp0_mask
                                            .insert(dst.clone(), ma.union(mb).copied().collect());
                                    }
                                }
                            }
                            ValueExpr::Input { tensor, .. } => {
                                if let Some(addrs) =
                                    state.nonzero_addresses.get(&(tensor.clone(), cur_epoch))
                                {
                                    if let Some(ValueExpr::Input { byte_offset, .. }) = kernel
                                        .val_ops
                                        .iter()
                                        .find(|v| v.dst == *dst)
                                        .map(|v| &v.value_expr)
                                    {
                                        let mut lanes = BTreeSet::new();
                                        for tid in 0..contract.threads_per_block {
                                            if subst_sym(byte_offset, "tid", &SymExpr::Const(tid))
                                                .eval_const_i64()
                                                .is_none_or(|a| addrs.contains(&a))
                                            {
                                                lanes.insert(tid % arch.warp_threads);
                                            }
                                        }
                                        state.reg_warp0_mask.insert(dst.clone(), lanes);
                                    }
                                }
                            }
                            _ => {}
                        }
                        let mut fv = state.eval_val(
                            val,
                            cur_epoch,
                            &BTreeMap::new(),
                            &mut BTreeMap::new(),
                            dst,
                            0,
                        );
                        if fv.ssa_origin.is_none() {
                            fv.ssa_origin = Some(dst.clone());
                        }
                        state.reg_env.insert(dst.clone(), fv);
                    }
                    CfgInst::MemAccess {
                        op_id,
                        kind,
                        space,
                        buffer,
                        logical_lo,
                        value_expr,
                        ..
                    } => {
                        if (*kind == MemKind::Write || *kind == MemKind::AtomicRmw) && space != "gm"
                        {
                            if saw_barrier_since_write && !matches!(logical_lo, SymExpr::Const(_)) {
                                cur_epoch += 1;
                                saw_barrier_since_write = false;
                            }
                            let b_slot = format!("{}@{:?}", buffer, logical_lo);
                            if let Some(ve) = value_expr {
                                match ve {
                                    ValueExpr::Binary { op, lhs, rhs, .. }
                                        if op == "vcmp" && lhs == rhs =>
                                    {
                                        let lv = state.eval_val(
                                            lhs,
                                            cur_epoch,
                                            &BTreeMap::new(),
                                            &mut BTreeMap::new(),
                                            &b_slot,
                                            0,
                                        );
                                        let bst = if (lv.bits & NAN_BIT) == 0 {
                                            SramBoolState::ConstTrue
                                        } else {
                                            SramBoolState::Unknown
                                        };
                                        state.sram_bool.insert(b_slot, bst);
                                    }
                                    ValueExpr::Unary { op, arg } if op == "vnot" => {
                                        if let ValueExpr::Input {
                                            tensor,
                                            byte_offset,
                                        } = arg.as_ref()
                                        {
                                            let in_slot = format!("{}@{:?}", tensor, byte_offset);
                                            let flipped =
                                                match state.sram_bool.get(&in_slot).copied() {
                                                    Some(SramBoolState::ConstTrue) => {
                                                        SramBoolState::ConstFalse
                                                    }
                                                    Some(SramBoolState::ConstFalse) => {
                                                        SramBoolState::ConstTrue
                                                    }
                                                    _ => SramBoolState::Unknown,
                                                };
                                            state.sram_bool.insert(b_slot, flipped);
                                        }
                                    }
                                    _ => {
                                        let fv = state.eval_val(
                                            ve,
                                            cur_epoch,
                                            &BTreeMap::new(),
                                            &mut BTreeMap::new(),
                                            &format!("sram_write_{}", op_id),
                                            0,
                                        );
                                        let k = sram_key(buffer, logical_lo, cur_epoch);
                                        let merged = if matches!(logical_lo, SymExpr::Const(_))
                                            && !is_loop_hdr
                                        {
                                            fv
                                        } else {
                                            match state.sram_env.get(&k) {
                                                Some(old) => old.join(&fv),
                                                None => fv,
                                            }
                                        };
                                        state.sram_env.insert(k, merged);
                                        if let ValueExpr::Var(src) = ve {
                                            let mut stores = kernel.mem_ops.iter().filter(|m| {
                                                m.space == *space
                                                    && m.buffer == *buffer
                                                    && m.kind != MemKind::Read
                                            });
                                            if let (Some(mask), Some(store), None) = (
                                                state.reg_warp0_mask.get(src),
                                                stores.next(),
                                                stores.next(),
                                            ) {
                                                if store.active_loops.is_empty()
                                                    && store.op_id == *op_id
                                                    && store.alignment_req
                                                        == std::mem::size_of::<f32>() as i64
                                                    && kernel
                                                        .mem_ops
                                                        .iter()
                                                        .filter(|m| m.buffer == *buffer)
                                                        .all(|m| {
                                                            m.alignment_req == store.alignment_req
                                                        })
                                                {
                                                    let addresses = mask
                                                        .iter()
                                                        .map(|&t| {
                                                            subst_sym(
                                                                &store.logical_lo,
                                                                "tid",
                                                                &SymExpr::Const(t),
                                                            )
                                                            .eval_const_i64()
                                                        })
                                                        .collect::<Option<BTreeSet<_>>>();
                                                    if let Some(a) = addresses {
                                                        state
                                                            .nonzero_addresses
                                                            .insert((buffer.clone(), cur_epoch), a);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (*kind == MemKind::Write || *kind == MemKind::AtomicRmw)
                            && space == "gm"
                        {
                            store_epochs.insert(*op_id, cur_epoch);
                        }
                    }
                    _ => {}
                }
            }

            match &raw_cfg.blocks[bb].term {
                Terminator::Jump(t) => {
                    reachable_edges.insert((bb, *t));
                }
                Terminator::Return => {}
                Terminator::Branch {
                    cond_expr,
                    then_bb,
                    else_bb,
                    ..
                } => match eval_branch_statically(cond_expr, &bool_defs, &state) {
                    Some(true) => {
                        reachable_edges.insert((bb, *then_bb));
                    }
                    Some(false) => {
                        reachable_edges.insert((bb, *else_bb));
                    }
                    None => {
                        reachable_edges.insert((bb, *then_bb));
                        reachable_edges.insert((bb, *else_bb));
                    }
                },
            }
        }

        let contained = |cur: &BTreeMap<String, FpVal>, prev: &BTreeMap<String, FpVal>| {
            cur.iter().all(|(k, v)| {
                prev.get(k).is_some_and(|p| {
                    v.bits & !p.bits == 0
                        && (v.bits & FINITE_MASK == 0
                            || (p.fin_lo <= v.fin_lo && v.fin_hi <= p.fin_hi))
                        && (v.hazard.is_none() || p.hazard == v.hazard)
                })
            })
        };
        if prev_edges == reachable_edges
            && prev_bool == state.sram_bool
            && ((state.reg_env == prev_reg && state.sram_env == prev_sram)
                || (pass_idx == 8
                    && contained(&state.reg_env, &prev_reg)
                    && contained(&state.sram_env, &prev_sram)))
        {
            closed = true;
            state.reg_env = prev_reg;
            state.sram_env = prev_sram;
            break;
        }
    }

    let mut findings = Vec::new();
    let mut unknowns = Vec::new();
    if !closed && !has_back_edge_bbs.is_empty() {
        unknowns.push("Floating loop transfer exceeds the candidate invariant".into());
    }
    if closed && z3.record_transcript {
        z3.record(&format!(
            "induction inputs={:?} registers={:?} memory={:?} reachable={reachable_edges:?}",
            contract.tensors, state.reg_env, state.sram_env
        ));
        for bb in &raw_cfg.blocks {
            if reachable_bbs.contains(&bb.id) {
                z3.record(&format!(
                    "transfer block={} phis={:?} operations={:?}",
                    bb.id, bb.phis, bb.insts
                ));
            }
        }
    }
    let mut attempted = BTreeSet::new();
    let mut reported_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut checked_qf_fp_sigs: BTreeSet<String> = BTreeSet::new();
    let max_tid = (contract.threads_per_block - 1).max(0);

    struct NumCheckSite<'a> {
        buffer: String,
        site_label: String,
        op_id: Option<usize>,
        val_reg: Option<&'a str>,
        raw_reg: Option<&'a str>,
        ve: &'a ValueExpr,
        qf_ve: &'a ValueExpr,
        epoch: usize,
        active_loops: &'a [usize],
        guard: BoolExpr,
        seq_order: usize,
        pre_peer_wait_guard: BoolExpr,
    }

    let mut check_sites: Vec<NumCheckSite<'_>> = Vec::new();
    for vop in &kernel.val_ops {
        let triggers_direct_check = matches!(
            &vop.value_expr,
            ValueExpr::Unary { op, .. } if op.starts_with("cvt_bf16") || op.starts_with("cvt_f16")
        ) || matches!(
            &vop.value_expr,
            ValueExpr::Binary { op, .. } if op == "mul" || op == "vmul"
        );
        if triggers_direct_check {
            let Some(&vep) = reg_epochs.get(&vop.dst) else {
                unknowns.push(format!("Missing register epoch for {}", vop.dst));
                continue;
            };
            let raw_r = if state.reg_env.contains_key(&vop.dst) {
                Some(vop.dst.as_str())
            } else {
                None
            };
            check_sites.push(NumCheckSite {
                buffer: vop.dst.clone(),
                site_label: format!("val_op:{}", vop.dst),
                op_id: None,
                val_reg: Some(vop.dst.as_str()),
                raw_reg: raw_r,
                ve: &vop.value_expr,
                qf_ve: &vop.value_expr,
                epoch: vep,
                active_loops: &vop.active_loops,
                guard: vop.guard.clone(),
                seq_order: vop.seq_order,
                pre_peer_wait_guard: vop.pre_peer_wait_guard.clone(),
            });
        }
    }

    for &bb in &dom.rpo {
        if !reachable_bbs.contains(&bb) {
            continue;
        }
        for inst in &raw_cfg.blocks[bb].insts {
            if let CfgInst::MemAccess {
                op_id,
                kind,
                space,
                buffer,
                value_expr: Some(ve),
                ..
            } = inst
            {
                if (*kind == MemKind::Write || *kind == MemKind::AtomicRmw) && space == "gm" {
                    let ep = match store_epochs.get(op_id) {
                        Some(e) => *e,
                        None => 0,
                    };
                    let mop_opt = kernel.mem_ops.iter().find(|m| m.op_id == *op_id);
                    let active_l: &[usize] = match mop_opt {
                        Some(m) => m.active_loops.as_slice(),
                        None => &[],
                    };
                    let g_expr = match mop_opt {
                        Some(m) => m.guard.clone(),
                        None => BoolExpr::Lit(true),
                    };
                    let seq_ord = mop_opt.map_or(usize::MAX, |m| m.seq_order);
                    let pre_pw =
                        mop_opt.map_or(BoolExpr::Lit(true), |m| m.pre_peer_wait_guard.clone());
                    let qf_ve = mop_opt
                        .and_then(|m| m.value_expr.as_ref())
                        .map_or(ve, |mve| mve);
                    check_sites.push(NumCheckSite {
                        buffer: buffer.clone(),
                        site_label: format!("gm_store:{}:op{}", buffer, op_id),
                        op_id: Some(*op_id),
                        val_reg: None,
                        raw_reg: None,
                        ve,
                        qf_ve,
                        epoch: ep,
                        active_loops: active_l,
                        guard: g_expr,
                        seq_order: seq_ord,
                        pre_peer_wait_guard: pre_pw,
                    });
                }
            }
        }
    }

    let mut used_abstract_domain = false;
    for site_item in check_sites {
        {
            {
                if kernel.has_unresolved_peer_sync
                    && site_item.pre_peer_wait_guard == BoolExpr::Lit(false)
                {
                    continue;
                }
                let buffer = &site_item.buffer;
                let site_label = site_item.site_label;
                let ve = site_item.ve;
                let ep = site_item.epoch;
                if matches!(ve,ValueExpr::Bits{ty,..} if ty.starts_with("I"))
                    || matches!(ve,ValueExpr::Unary{op,..} if matches!(op.as_str(),"atomic_add_i32"|"atomic_add_i64"))
                {
                    z3.record(&format!(
                        "integer_operation site={site_label} expression={ve:?}"
                    ));
                    continue;
                }
                let active_l = site_item.active_loops;
                if let ValueExpr::Var(reg) = ve {
                    if site_item.raw_reg.is_none()
                        && !state.val_defs.contains_key(reg)
                        && int_regs.contains(reg)
                    {
                        continue;
                    }
                }
                let fv = match site_item.raw_reg.and_then(|rn| state.reg_env.get(rn)) {
                    Some(reg_fv) => reg_fv.clone(),
                    None => state.eval_val(
                        ve,
                        ep,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                        &site_label,
                        0,
                    ),
                };
                if let Some(ref hz) = fv.hazard {
                    if hz.rule_id == "TOPOLOGY_INCONCLUSIVE_REDUCTION" {
                        unknowns.push(hz.detail.clone());
                        continue;
                    }
                }
                let abstract_safe = closed
                    && fv.bits != 0
                    && (fv.bits & NAN_BIT) == 0
                    && fv.hazard.is_none()
                    && fv.fin_lo <= fv.fin_hi
                    && fv.fin_lo.is_finite()
                    && fv.fin_hi.is_finite();
                if abstract_safe && (site_item.raw_reg.is_some() || !active_l.is_empty()) {
                    let mut fast_lanes = Vec::new();
                    flatten_store_lanes(site_item.qf_ve, &mut fast_lanes);
                    let exact_candidate = active_l.is_empty()
                        && fast_lanes.iter().all(|lve| {
                            let mut probe_b = QfFpNumBuilder::new(&state, arch.warp_threads);
                            probe_b.lower(lve, 0).is_some()
                                && probe_b.leaves.len() <= 6
                                && probe_b.let_counter <= 32
                        });
                    if !exact_candidate {
                        let raw_root = site_item
                            .raw_reg
                            .and_then(|rn| state.val_defs.get(rn))
                            .map_or(ve, |rv| rv);
                        let mut raw_lanes = Vec::new();
                        flatten_store_lanes(raw_root, &mut raw_lanes);
                        let abs_ok = raw_lanes.iter().all(|rve| {
                            verify_abstract_site_qf_fp(&state, rve, ep, &site_label, z3)
                        });
                        if abs_ok {
                            used_abstract_domain = true;
                            z3.record(&format!(
                                "interval_bound op_{} site={site_label:?} expression={ve:?} epoch={ep} result={fv:?}",
                                site_item.seq_order
                            ));
                        } else {
                            unknowns.push(format!(
                                "Unproved abstract floating interval obligation at {site_label}"
                            ));
                        }
                        continue;
                    }
                }
                let g_expr = match SmtContext::new(contract) {
                    Ok(mut c) => {
                        if let Err(e) = c.bind_exec_domain(arch, kernel, active_l) {
                            unknowns.push(e);
                            continue;
                        }
                        let pfg = build_causal_prefix_guard(
                            kernel,
                            contract,
                            &c,
                            site_item.seq_order,
                            active_l,
                        );
                        BoolExpr::and(
                            if kernel.has_unresolved_peer_sync {
                                BoolExpr::and(
                                    site_item.guard.clone(),
                                    site_item.pre_peer_wait_guard.clone(),
                                )
                            } else {
                                site_item.guard.clone()
                            },
                            pfg,
                        )
                    }
                    Err(e) => {
                        unknowns.push(e);
                        continue;
                    }
                };

                let mut lanes = Vec::new();
                flatten_store_lanes(site_item.qf_ve, &mut lanes);
                let mut all_lanes_qf_fp_handled = true;

                for lane_ve in &lanes {
                    let mut builder = QfFpNumBuilder::new(&state, arch.warp_threads);
                    let Some(out_fp) = builder.lower(lane_ve, 0) else {
                        all_lanes_qf_fp_handled = false;
                        break;
                    };
                    let hazards = [
                        (
                            "NONFINITE_NARROW_CONVERSION",
                            &builder.narrow_nonfinite_conds,
                        ),
                        ("DOMAIN_VIOLATION_NAN", &builder.domain_conds),
                        ("FLOAT_DIVIDE_BY_ZERO", &builder.divzero_conds),
                        ("IEEE754_INDETERMINATE_NAN", &builder.indet_conds),
                    ];
                    let mut prep_ctx = match SmtContext::new(contract) {
                        Ok(c) => c,
                        Err(_) => {
                            all_lanes_qf_fp_handled = false;
                            break;
                        }
                    };
                    if prep_ctx.bind_exec_domain(arch, kernel, active_l).is_err() {
                        all_lanes_qf_fp_handled = false;
                        break;
                    }
                    prep_ctx.declare_bounded_var("tid", 0, max_tid);

                    let mut script = String::new();
                    let mut tensor_leaves: Vec<(String, String, Option<SymExpr>)> =
                        Vec::with_capacity(builder.leaves.len());
                    let mut all_offsets_exact = true;
                    for (li, (t_name, off_e)) in builder.leaves.iter().enumerate() {
                        let is_exact = prep_ctx.can_compile_sym(off_e);
                        if !is_exact {
                            all_offsets_exact = false;
                        }
                        let fp_sym = format!("__fp_in_{}", li);
                        tensor_leaves.push((
                            fp_sym.clone(),
                            t_name.clone(),
                            if is_exact { Some(off_e.clone()) } else { None },
                        ));
                        if !contract.tensors.get(t_name).is_some_and(|tb| {
                            declare_input(
                                &fp_sym,
                                tb.elem_bytes,
                                builder.source_formats.get(&fp_sym).map(String::as_str),
                                &mut script,
                            )
                            .is_some()
                        }) {
                            all_lanes_qf_fp_handled = false;
                            break;
                        }
                        let (dom, min_bits, max_bits) = match contract.tensors.get(t_name) {
                            Some(tb) => (
                                match tb.value_domain {
                                    Some(vd) => vd,
                                    None => FloatValueDomain::Finite,
                                },
                                tb.min_abs_f32_bits,
                                tb.max_abs_f32_bits,
                            ),
                            None => (FloatValueDomain::Finite, None, None),
                        };
                        emit_num_domain_smt2(&fp_sym, dom, min_bits, max_bits, &mut script);
                    }
                    if !all_lanes_qf_fp_handled {
                        break;
                    }
                    for pk in &builder.scalar_params {
                        let clean: String = pk
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                            .collect();
                        let sym = format!("__fp_param_{}", clean);
                        script
                            .push_str(&format!("(declare-const {} (_ FloatingPoint 8 24))\n", sym));
                        let (dom, min_bits, max_bits) = match resolve_scalar_binding(contract, pk) {
                            Some(sb) => (
                                match sb.value_domain {
                                    Some(vd) => vd,
                                    None => FloatValueDomain::Finite,
                                },
                                sb.min_abs_f32_bits,
                                sb.max_abs_f32_bits,
                            ),
                            None => (FloatValueDomain::Finite, None, None),
                        };
                        emit_num_domain_smt2(&sym, dom, min_bits, max_bits, &mut script);
                    }
                    script.push_str(&builder.defs);
                    let mut disjunction = format!("(fp.isNaN {out_fp})");
                    for (rule, conditions) in hazards {
                        if !conditions.is_empty() {
                            let name = format!("__hazard_{rule}");
                            script.push_str(&format!(
                                "(declare-const {name} Bool)\n(assert (= {name} (or {})))\n",
                                conditions.join(" ")
                            ));
                            disjunction.push_str(&format!(" {name}"));
                        }
                    }
                    script.push_str(&format!("(assert (or {disjunction}))\n"));

                    let trips = active_l
                        .iter()
                        .map(|&id| &kernel.loops[id].trip_count)
                        .collect::<Vec<_>>();
                    let qf_dedup_sig = format!("{buffer}:{g_expr:?}:{script}:{tensor_leaves:?}:{:?}:{active_l:?}:{trips:?}",builder.int_bool_bindings);
                    if tensor_leaves.len() <= 1 && checked_qf_fp_sigs.contains(&qf_dedup_sig) {
                        continue;
                    }

                    let fp_budget_units = if all_offsets_exact { 2500 } else { 400 };
                    let qf_res =
                        if !builder.int_bool_bindings.is_empty() || tensor_leaves.len() >= 2 {
                            prep_ctx.check_combined_int_fp(
                                z3,
                                &g_expr,
                                &tensor_leaves,
                                &builder.int_bool_bindings,
                                &script,
                                &["block_idx", "tid", "step"],
                                fp_budget_units,
                            )
                        } else {
                            prep_ctx.check_qf_fp_with_offsets(
                                z3,
                                &g_expr,
                                &tensor_leaves,
                                &script,
                                &["block_idx", "tid", "step"],
                                fp_budget_units,
                            )
                        };

                    match qf_res {
                        Ok(SatOutcome::Unsat) => {
                            if tensor_leaves.len() <= 1 {
                                checked_qf_fp_sigs.insert(qf_dedup_sig);
                            }
                        }
                        Ok(SatOutcome::Unknown(r)) => {
                            all_lanes_qf_fp_handled = false;
                            if !abstract_safe {
                                unknowns.push(format!(
                                    "Inconclusive QF_FP numerical check on '{}': {}",
                                    buffer, r
                                ));
                            }
                        }
                        Err(e) => {
                            unknowns.push(e);
                        }
                        Ok(SatOutcome::Sat(witness)) => {
                            if !all_offsets_exact
                                || tensor_leaves.iter().any(|(name, tensor, _)| {
                                    !witness.contains_key(&format!("offset({tensor},{name})"))
                                })
                            {
                                unknowns.push(format!(
                                    "Missing concrete floating input address for {site_label}"
                                ));
                                continue;
                            }
                            let rule_id = hazards
                                .iter()
                                .find_map(|(rule, _)| {
                                    witness
                                        .contains_key(&format!("__hazard_{rule}"))
                                        .then_some(*rule)
                                })
                                .map_or("IEEE754_INDETERMINATE_NAN", |r| r);
                            let detail =
                                format!("Confirmed by floating input bits at {site_label}");
                            let dedup_k = (rule_id.to_string(), buffer.clone());
                            if !reported_keys.contains(&dedup_k) {
                                reported_keys.insert(dedup_k);
                                let mut locs = Vec::new();
                                if let Some(oid) = site_item.op_id {
                                    if let Some(sr) = kernel.locations.op_sites.get(&oid) {
                                        locs.push(sr.into_location("primary"));
                                    }
                                } else if let Some(vr) = site_item.val_reg {
                                    if let Some(sr) = kernel.locations.val_sites.get(vr) {
                                        locs.push(sr.into_location("primary"));
                                    }
                                }
                                let storage_inputs = build_storage_input_witnesses(
                                    &tensor_leaves,
                                    &builder.source_formats,
                                    contract,
                                    &witness,
                                );
                                let mut cfields = Vec::new();
                                for (_, t_n, _) in &tensor_leaves {
                                    let fld = format!("tensors.{t_n}.value_domain");
                                    if !cfields.contains(&fld) {
                                        cfields.push(fld);
                                    }
                                }
                                findings.push(
                                    Finding::violation(
                                        "numerical",
                                        rule_id,
                                        format!(
                                            "Global output '{}' admits IEEE-754 numerical violation {}: {}",
                                            buffer,
                                            format_bits(fv.bits | NAN_BIT),
                                            detail
                                        ),
                                        witness,
                                    )
                                    .with_locations(locs)
                                    .with_contract_fields(cfields)
                                    .with_storage_inputs(storage_inputs),
                                );
                            }
                        }
                    }
                }

                if all_lanes_qf_fp_handled {
                    continue;
                }
                if abstract_safe {
                    let raw_root = site_item
                        .raw_reg
                        .and_then(|rn| state.val_defs.get(rn))
                        .map_or(ve, |rv| rv);
                    let mut raw_lanes = Vec::new();
                    flatten_store_lanes(raw_root, &mut raw_lanes);
                    let abs_ok = raw_lanes
                        .iter()
                        .all(|rve| verify_abstract_site_qf_fp(&state, rve, ep, &site_label, z3));
                    if abs_ok {
                        used_abstract_domain = true;
                        z3.record(&format!(
                            "interval_bound op_{} site={site_label:?} expression={ve:?} epoch={ep} result={fv:?}",
                            site_item.seq_order
                        ));
                    } else {
                        unknowns.push(format!(
                            "Unproved abstract floating interval obligation at {site_label}"
                        ));
                    }
                    continue;
                }

                if let Some(hz) = &fv.hazard {
                    if attempted.insert(hz.rule_id) {
                        if let Some(finding) =
                            witness::find(&state, kernel, raw_cfg, arch, z3, hz.rule_id)
                        {
                            findings.push(finding);
                        }
                    }
                    if findings.iter().any(|f| f.rule_id == hz.rule_id) {
                        continue;
                    }
                }
                unknowns.push(format!(
                    "Unconfirmed numerical hazard at {site_label}: {:?}",
                    fv.hazard
                ));
            }
        }
    }

    if used_abstract_domain
        && !certify_closed_fp_domain(
            raw_cfg,
            kernel,
            contract,
            &dom.rpo,
            &rpo_pos,
            n_bbs,
            &reachable_bbs,
            &reachable_edges,
            &header_trips,
            &has_back_edge_bbs,
            &reg_epochs,
            &state,
            z3,
        )
    {
        unknowns.push("Unproved floating abstract domain closure obligation".to_string());
    }

    let bounds = if has_back_edge_bbs.is_empty() {
        conversion_bounds(&state)
    } else {
        BTreeMap::new()
    };
    (findings, unknowns, bounds)
}
