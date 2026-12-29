use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{FloatValueDomain, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{CfgInst, CfgProgram, MemKind, SyncKind, Terminator};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};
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

    fn from_domain_with_bound(dom: FloatValueDomain, max_abs_bits: Option<u32>) -> Self {
        let cap = match max_abs_bits {
            Some(mb) => f64::from(f32::from_bits(mb)).min(F32_MAX_F64),
            None => F32_MAX_F64,
        };
        match dom {
            FloatValueDomain::Finite => Self::with_interval(FINITE_MASK, -cap, cap),
            FloatValueDomain::NonNegativeFinite => {
                Self::with_interval(POS_ZERO | POS_FIN, 0.0, cap)
            }
            FloatValueDomain::PositiveFinite => {
                Self::with_interval(POS_FIN, F32_MIN_SUB_F64, cap.max(F32_MIN_SUB_F64))
            }
            FloatValueDomain::LogProb => {
                Self::with_interval(NEG_INF | NEG_FIN | ZERO_MASK, -cap, 0.0)
            }
            FloatValueDomain::MaskedLogit => Self::with_interval(NEG_INF | FINITE_MASK, -cap, cap),
        }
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

fn resolve_scalar_binding<'a>(
    contract: &'a KernelContract,
    pk: &str,
) -> Option<&'a kverify_core::contract::ScalarBinding> {
    let base_pk = match pk.strip_suffix("+0") {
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

fn parse_const_f32(lit: &str) -> Option<f32> {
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
    if let Ok(iv) = t.parse::<i64>() {
        let u = (iv as i32) as u32;
        return Some(f32::from_bits(u));
    }
    if let Ok(fv) = t.parse::<f64>() {
        return Some(fv as f32);
    }
    None
}

fn parse_float_literal(lit: &str, contract: &KernelContract) -> FpVal {
    let t = lit.trim();
    if let Some(pk) = t.strip_prefix("fp_param:") {
        if let Some(sb) = resolve_scalar_binding(contract, pk) {
            let dom = match sb.value_domain {
                Some(vd) => vd,
                None => FloatValueDomain::Finite,
            };
            return FpVal::from_domain_with_bound(dom, sb.max_abs_f32_bits)
                .with_origin(Some(format!("fp_param:{}", pk)));
        }
        return FpVal::from_domain_with_bound(FloatValueDomain::Finite, None)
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

fn fp_ln(a: &FpVal, site: &str) -> FpVal {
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
        let (lo, _) = outward_f32_lo(pos_lo.ln());
        let (hi, _) = outward_f32_hi(pos_hi.ln());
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
    contract: &'a KernelContract,
    smt_ctx: Option<SmtContext<'a>>,
    sym_defs: BTreeMap<String, SymExpr>,
    val_defs: BTreeMap<String, ValueExpr>,
    phi_regs: BTreeSet<String>,
    reg_env: BTreeMap<String, FpVal>,
    sram_env: BTreeMap<String, FpVal>,
    sram_bool: BTreeMap<String, SramBoolState>,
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
            SymExpr::NarrowCast { expr: inner, .. } => self.resolve_sym(inner, depth + 1),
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
        match expr.strip_narrow() {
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
                    let tv = then_val.strip_narrow();
                    let ev = else_val.strip_narrow();
                    let then_floor = if (*op == CmpOp::Ge || *op == CmpOp::Gt)
                        && lhs.strip_narrow() == tv
                    {
                        let rf = Self::infer_unbounded_max_floor(rhs)?;
                        Some(if *op == CmpOp::Gt { rf + 1 } else { rf })
                    } else if (*op == CmpOp::Le || *op == CmpOp::Lt) && rhs.strip_narrow() == tv {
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
            Some(SymExpr::Const(bits)) => {
                let u = (*bits as i32) as u32;
                return FpVal::exact_f32(f32::from_bits(u)).with_origin(Some(name.to_string()));
            }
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
        FpVal::clean(FINITE_MASK).with_origin(Some(name.to_string()))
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
            return FpVal::clean(FINITE_MASK);
        }
        match ve {
            ValueExpr::Const(lit) => parse_float_literal(lit, self.contract),
            ValueExpr::Var(rn) => self.lookup_reg(rn, overrides, memo, depth + 1),
            ValueExpr::FromInt(se) => self.eval_from_int(se),
            ValueExpr::Input {
                tensor,
                byte_offset,
            } => {
                if let Some(tb) = self.contract.tensors.get(tensor) {
                    let dom = match tb.value_domain {
                        Some(vd) => vd,
                        None => FloatValueDomain::Finite,
                    };
                    return FpVal::from_domain_with_bound(dom, tb.max_abs_f32_bits);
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
                match op.as_str() {
                    "copy" => av,
                    "neg" => {
                        let src_v = match arg.as_ref() {
                            ValueExpr::Var(rn) => match &av.ssa_origin {
                                Some(orig) => Some(orig.clone()),
                                None => Some(rn.clone()),
                            },
                            _ => av.ssa_origin.clone(),
                        };
                        fp_neg(&av, src_v)
                    }
                    "abs" => {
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
                    "exp" | "vexp" => fp_exp(&av),
                    "ln" | "vln" => fp_ln(&av, site),
                    "sqrt" | "vsqrt" => fp_sqrt(&av, site),
                    "rsqrt" | "vrsqrt" => fp_rsqrt(&av, site),
                    "rcp" => {
                        let one = FpVal::exact_f32(1.0);
                        fp_div(&one, &av, false, site)
                    }
                    "varange" => FpVal::with_interval(POS_ZERO | POS_FIN, 0.0, 65536.0),
                    "vreduce_max" | "shfl_reduce" => {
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
                    "vreduce_sum" => fp_vreduce_sum(&av, 256.0, site),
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
                    _ => {
                        let mut out = av;
                        out.ssa_origin = None;
                        out.negated_of = None;
                        out
                    }
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let lv = self.eval_val(lhs, epoch, overrides, memo, site, depth + 1);
                let rv = self.eval_val(rhs, epoch, overrides, memo, site, depth + 1);
                let same_ssa = (lhs == rhs
                    && !matches!(lhs.as_ref(), ValueExpr::Input { tensor, .. } if !self.contract.tensors.contains_key(tensor)))
                    || (lv.ssa_origin.is_some() && lv.ssa_origin == rv.ssa_origin);
                let neg_pair = (lv.ssa_origin.is_some() && lv.ssa_origin == rv.negated_of)
                    || (rv.ssa_origin.is_some() && rv.ssa_origin == lv.negated_of);
                match op.as_str() {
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
                    "add" | "vadd" => fp_add(&lv, &rv, neg_pair, site),
                    "sub" | "vsub" => fp_sub(&lv, &rv, same_ssa, site),
                    "mul" | "vmul" => fp_mul(&lv, &rv, same_ssa, neg_pair, site),
                    "div" | "vdiv" => fp_div(&lv, &rv, same_ssa, site),
                    "max" | "vmax" => fp_minmax(&lv, &rv, true),
                    "min" | "vmin" => fp_minmax(&lv, &rv, false),
                    _ => {
                        let mut joined = lv.join(&rv);
                        joined.ssa_origin = None;
                        joined.negated_of = None;
                        joined
                    }
                }
            }
            ValueExpr::Select {
                cond,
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
        }
    }
}

fn emit_num_domain_smt2(
    sym: &str,
    dom: FloatValueDomain,
    max_abs_bits: Option<u32>,
    out: &mut String,
) {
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
    reg_cache: BTreeMap<String, String>,
    visiting: BTreeSet<String>,
    leaf_indices: BTreeMap<(String, SymExpr), usize>,
    leaves: Vec<(String, SymExpr)>,
    scalar_params: BTreeSet<String>,
    let_counter: usize,
    defs: String,
    indet_conds: Vec<String>,
    domain_conds: Vec<String>,
    divzero_conds: Vec<String>,
}

impl<'a> QfFpNumBuilder<'a> {
    fn new(state: &'a EvalState<'a>) -> Self {
        Self {
            state,
            reg_cache: BTreeMap::new(),
            visiting: BTreeSet::new(),
            leaf_indices: BTreeMap::new(),
            leaves: Vec::new(),
            scalar_params: BTreeSet::new(),
            let_counter: 0,
            defs: String::new(),
            indet_conds: Vec::new(),
            domain_conds: Vec::new(),
            divzero_conds: Vec::new(),
        }
    }

    fn bind_let(&mut self, rhs: &str) -> Option<String> {
        if self.let_counter > 48 {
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

    fn lower(&mut self, ve: &ValueExpr, depth: usize) -> Option<String> {
        if depth > 28 {
            return None;
        }
        match ve {
            ValueExpr::Const(lit) => {
                let t = lit.trim();
                if let Some(pk) = t.strip_prefix("fp_param:") {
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
                if let Some(cached) = self.reg_cache.get(rn) {
                    return Some(cached.clone());
                }
                if self.visiting.contains(rn) {
                    return None;
                }
                if let Some(def_ve) = self.state.val_defs.get(rn) {
                    self.visiting.insert(rn.clone());
                    let res = self.lower(def_ve, depth + 1);
                    self.visiting.remove(rn);
                    let sym = res?;
                    self.reg_cache.insert(rn.clone(), sym.clone());
                    return Some(sym);
                }
                if let Some(SymExpr::Const(bits)) = self.state.sym_defs.get(rn) {
                    let u = (*bits as i32) as u32;
                    return Some(f32_bits_to_smt2(u));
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
                let resolved_off = self.state.resolve_sym(byte_offset, 0);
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
            ValueExpr::FromInt(_) => None,
            ValueExpr::Unary { op, arg } => {
                let a = self.lower(arg, depth + 1)?;
                match op.as_str() {
                    "copy" => Some(a),
                    "neg" => self.bind_let(&format!("(fp.neg {})", a)),
                    "abs" => self.bind_let(&format!("(fp.abs {})", a)),
                    "sqrt" | "vsqrt" => {
                        self.domain_conds
                            .push(format!("(fp.lt {} (_ -zero 8 24))", a));
                        self.bind_let(&format!("(fp.sqrt RNE {})", a))
                    }
                    "rsqrt" | "vrsqrt" => {
                        self.domain_conds
                            .push(format!("(fp.lt {} (_ -zero 8 24))", a));
                        self.divzero_conds.push(format!("(fp.isZero {})", a));
                        let one = f32_bits_to_smt2(1.0f32.to_bits());
                        self.bind_let(&format!("(fp.div RNE {} (fp.sqrt RNE {}))", one, a))
                    }
                    "rcp" => {
                        self.divzero_conds.push(format!("(fp.isZero {})", a));
                        let one = f32_bits_to_smt2(1.0f32.to_bits());
                        self.bind_let(&format!("(fp.div RNE {} {})", one, a))
                    }
                    "trunc_fp8_e4m3" => {
                        self.domain_conds.push(format!("(fp.isInfinite {})", a));
                        Some(a)
                    }
                    _ => None,
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                if op == "vec_pack" {
                    return None;
                }
                let l = self.lower(lhs, depth + 1)?;
                let r = self.lower(rhs, depth + 1)?;
                match op.as_str() {
                    "add" | "vadd" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (not (= (fp.isPositive {l}) (fp.isPositive {r}))))"
                        ));
                        self.bind_let(&format!("(fp.add RNE {} {})", l, r))
                    }
                    "sub" | "vsub" => {
                        self.indet_conds.push(format!(
                            "(and (fp.isInfinite {l}) (fp.isInfinite {r}) (= (fp.isPositive {l}) (fp.isPositive {r})))"
                        ));
                        self.bind_let(&format!("(fp.sub RNE {} {})", l, r))
                    }
                    "mul" | "vmul" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isInfinite {r})) (and (fp.isInfinite {l}) (fp.isZero {r})))"
                        ));
                        self.bind_let(&format!("(fp.mul RNE {} {})", l, r))
                    }
                    "div" | "vdiv" => {
                        self.indet_conds.push(format!(
                            "(or (and (fp.isZero {l}) (fp.isZero {r})) (and (fp.isInfinite {l}) (fp.isInfinite {r})))"
                        ));
                        self.divzero_conds
                            .push(format!("(and (not (fp.isZero {l})) (fp.isZero {r}))"));
                        self.bind_let(&format!("(fp.div RNE {} {})", l, r))
                    }
                    "max" | "vmax" => self.bind_let(&format!("(fp.max {} {})", l, r)),
                    "min" | "vmin" => self.bind_let(&format!("(fp.min {} {})", l, r)),
                    _ => None,
                }
            }
            ValueExpr::Select { .. } => None,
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

pub fn verify_numerical_domain(
    raw_cfg: &CfgProgram,
    kernel: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let n_bbs = raw_cfg.blocks.len();
    if n_bbs == 0 {
        return (Vec::new(), Vec::new());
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
    let mut has_back_edge_bbs: BTreeSet<usize> = BTreeSet::new();
    for (rpo_i, &bb) in dom.rpo.iter().enumerate() {
        for &p in &preds[bb] {
            if let Some(p_rpo) = dom.rpo.iter().position(|&x| x == p) {
                if p_rpo >= rpo_i {
                    has_back_edge_bbs.insert(bb);
                }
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

    let mut state = EvalState {
        contract,
        smt_ctx,
        sym_defs,
        val_defs,
        phi_regs,
        reg_env: BTreeMap::new(),
        sram_env: BTreeMap::new(),
        sram_bool: BTreeMap::new(),
    };

    let mut reachable_bbs = BTreeSet::new();
    let mut reachable_edges = BTreeSet::new();
    let mut store_epochs: BTreeMap<usize, usize> = BTreeMap::new();

    for pass_idx in 0..8 {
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
                let mut acc: Option<FpVal> = None;
                for (p_bb, inc_r) in &phi.incoming {
                    if !reachable_edges.contains(&(*p_bb, bb)) && *p_bb >= bb {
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
                    if is_loop_hdr && pass_idx >= 1 {
                        if let Some(prev_v) = prev_reg.get(&phi.dst) {
                            joined = widen_loop_phi(prev_v, joined, max_trips_opt);
                        }
                    }
                    joined.ssa_origin = Some(phi.dst.clone());
                    state.reg_env.insert(phi.dst.clone(), joined);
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

        if state.reg_env == prev_reg && state.sram_env == prev_sram {
            break;
        }
    }

    let mut findings = Vec::new();
    let mut unknowns = Vec::new();
    let mut reported_keys: BTreeSet<(String, String)> = BTreeSet::new();
    let mut checked_qf_fp_sigs: BTreeSet<String> = BTreeSet::new();
    let max_tid = (contract.threads_per_block - 1).max(0);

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
                    let site_label = format!("gm_store:{}:op{}", buffer, op_id);
                    let fv = state.eval_val(
                        ve,
                        ep,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                        &site_label,
                        0,
                    );
                    let mop_opt = kernel.mem_ops.iter().find(|m| m.op_id == *op_id);
                    let active_l: &[usize] = match mop_opt {
                        Some(m) => m.active_loops.as_slice(),
                        None => &[],
                    };
                    let g_expr = match mop_opt {
                        Some(m) => m.guard.clone(),
                        None => BoolExpr::Lit(true),
                    };

                    let mut lanes = Vec::new();
                    flatten_store_lanes(ve, &mut lanes);
                    let mut all_lanes_qf_fp_handled = true;

                    for lane_ve in &lanes {
                        let mut builder = QfFpNumBuilder::new(&state);
                        let Some(out_fp) = builder.lower(lane_ve, 0) else {
                            all_lanes_qf_fp_handled = false;
                            break;
                        };
                        let mut viol_disj: Vec<String> = Vec::new();
                        viol_disj.push(format!("(fp.isNaN {})", out_fp));
                        for c in &builder.indet_conds {
                            viol_disj.push(c.clone());
                        }
                        for c in &builder.domain_conds {
                            viol_disj.push(c.clone());
                        }
                        for c in &builder.divzero_conds {
                            viol_disj.push(c.clone());
                        }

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
                            script.push_str(&format!(
                                "(declare-const {} (_ FloatingPoint 8 24))\n",
                                fp_sym
                            ));
                            let (dom, max_bits) = match contract.tensors.get(t_name) {
                                Some(tb) => (
                                    match tb.value_domain {
                                        Some(vd) => vd,
                                        None => FloatValueDomain::Finite,
                                    },
                                    tb.max_abs_f32_bits,
                                ),
                                None => (FloatValueDomain::Finite, None),
                            };
                            emit_num_domain_smt2(&fp_sym, dom, max_bits, &mut script);
                        }
                        for pk in &builder.scalar_params {
                            let clean: String = pk
                                .chars()
                                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                                .collect();
                            let sym = format!("__fp_param_{}", clean);
                            script.push_str(&format!(
                                "(declare-const {} (_ FloatingPoint 8 24))\n",
                                sym
                            ));
                            let (dom, max_bits) = match resolve_scalar_binding(contract, pk) {
                                Some(sb) => (
                                    match sb.value_domain {
                                        Some(vd) => vd,
                                        None => FloatValueDomain::Finite,
                                    },
                                    sb.max_abs_f32_bits,
                                ),
                                None => (FloatValueDomain::Finite, None),
                            };
                            emit_num_domain_smt2(&sym, dom, max_bits, &mut script);
                        }
                        script.push_str(&builder.defs);
                        let disj_expr = if viol_disj.len() == 1 {
                            viol_disj[0].clone()
                        } else {
                            format!("(or {})", viol_disj.join(" "))
                        };
                        script.push_str(&format!("(assert {})\n", disj_expr));

                        let qf_dedup_sig = format!(
                            "{}:{:?}:{}:{:?}",
                            buffer,
                            g_expr,
                            script,
                            tensor_leaves.len()
                        );
                        if tensor_leaves.len() <= 1 && checked_qf_fp_sigs.contains(&qf_dedup_sig) {
                            continue;
                        }

                        let qf_res = prep_ctx.check_qf_fp_with_offsets(
                            z3,
                            &g_expr,
                            &tensor_leaves,
                            &script,
                            &["block_idx", "tid", "step"],
                            2000,
                        );

                        match qf_res {
                            Ok(SatOutcome::Unsat) => {
                                if tensor_leaves.len() <= 1 {
                                    checked_qf_fp_sigs.insert(qf_dedup_sig);
                                }
                            }
                            Ok(SatOutcome::Unknown(r)) => {
                                if (fv.bits & NAN_BIT) != 0 || fv.hazard.is_some() {
                                    if all_offsets_exact {
                                        unknowns.push(format!(
                                            "Inconclusive QF_FP numerical check on '{}': {}",
                                            buffer, r
                                        ));
                                    } else {
                                        all_lanes_qf_fp_handled = false;
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                if all_offsets_exact {
                                    unknowns.push(e);
                                } else {
                                    all_lanes_qf_fp_handled = false;
                                    break;
                                }
                            }
                            Ok(SatOutcome::Sat(witness)) => {
                                if !all_offsets_exact {
                                    all_lanes_qf_fp_handled = false;
                                    break;
                                }
                                let (rule_id, detail) = match &fv.hazard {
                                    Some(hz) => (hz.rule_id, hz.detail.clone()),
                                    None => {
                                        if !builder.domain_conds.is_empty() {
                                            (
                                                "DOMAIN_VIOLATION_NAN",
                                                format!(
                                                    "QF_FP proved domain NaN reachable at {}",
                                                    site_label
                                                ),
                                            )
                                        } else if !builder.indet_conds.is_empty() {
                                            (
                                                "IEEE754_INDETERMINATE_NAN",
                                                format!("QF_FP proved indeterminate IEEE-754 NaN reachable at {}", site_label),
                                            )
                                        } else if !builder.divzero_conds.is_empty() {
                                            (
                                                "FLOAT_DIVIDE_BY_ZERO",
                                                format!("QF_FP proved divide-by-zero pole reachable at {}", site_label),
                                            )
                                        } else {
                                            (
                                                "IEEE754_INDETERMINATE_NAN",
                                                format!(
                                                    "QF_FP proved NaN output reachable at {}",
                                                    site_label
                                                ),
                                            )
                                        }
                                    }
                                };
                                let dedup_k = (rule_id.to_string(), buffer.clone());
                                if !reported_keys.contains(&dedup_k) {
                                    reported_keys.insert(dedup_k);
                                    findings.push(Finding {
                                        category: "numerical".to_string(),
                                        rule_id: rule_id.to_string(),
                                        message: format!(
                                            "Global output '{}' admits IEEE-754 numerical violation {}: {}",
                                            buffer,
                                            format_bits(fv.bits | NAN_BIT),
                                            detail
                                        ),
                                        witness,
                                    });
                                }
                            }
                        }
                    }

                    if all_lanes_qf_fp_handled {
                        continue;
                    }

                    if let Some(hz) = fv.hazard {
                        let dedup_k = (hz.rule_id.to_string(), buffer.clone());
                        if reported_keys.contains(&dedup_k) {
                            continue;
                        }
                        let sat_res: Result<Option<BTreeMap<String, i64>>, String> = (|| {
                            let mut ctx = SmtContext::new(contract)?;
                            ctx.bind_exec_domain(arch, kernel, active_l)?;
                            ctx.declare_bounded_var("tid", 0, max_tid);
                            match ctx.check_single(
                                z3,
                                &BoolExpr::Lit(true),
                                &g_expr,
                                &["block_idx", "tid", "step"],
                            )? {
                                SatOutcome::Unsat => Ok(None),
                                SatOutcome::Sat(w) => Ok(Some(w)),
                                SatOutcome::Unknown(r) => Err(format!(
                                    "Inconclusive numerical hazard reachability on '{}': {}",
                                    buffer, r
                                )),
                            }
                        })(
                        );

                        match sat_res {
                            Ok(Some(witness)) => {
                                reported_keys.insert(dedup_k);
                                findings.push(Finding {
                                    category: "numerical".to_string(),
                                    rule_id: hz.rule_id.to_string(),
                                    message: format!(
                                        "Global output '{}' receives tainted numerical value {}: {}",
                                        buffer,
                                        format_bits(fv.bits),
                                        hz.detail
                                    ),
                                    witness,
                                });
                            }
                            Ok(None) => {}
                            Err(e) => {
                                unknowns.push(e);
                            }
                        }
                    }
                }
            }
        }
    }

    (findings, unknowns)
}
