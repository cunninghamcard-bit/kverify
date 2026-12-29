use std::collections::{BTreeMap, BTreeSet};

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::{FloatValueDomain, KernelContract};
use kverify_core::report::Finding;
use kverify_ir::cfg::{CfgInst, CfgProgram, MemKind, SyncKind, Terminator};
use kverify_ir::dom::compute_dominators_from_adj;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};
use kverify_middle::model::AnalyzedKernel;

use crate::smt::{SatOutcome, SmtContext, Z3Process};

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct HazardCause {
    rule_id: &'static str,
    detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FpVal {
    bits: u8,
    pad_neginf_only: bool,
    pad_zero_only: bool,
    negated_of: Option<String>,
    hazard: Option<HazardCause>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SramBoolState {
    Unknown,
    ConstTrue,
    ConstFalse,
}

impl FpVal {
    fn clean(bits: u8) -> Self {
        Self {
            bits,
            pad_neginf_only: false,
            pad_zero_only: false,
            negated_of: None,
            hazard: None,
        }
    }

    fn from_domain(dom: FloatValueDomain) -> Self {
        let bits = match dom {
            FloatValueDomain::Finite => FINITE_MASK,
            FloatValueDomain::NonNegativeFinite => POS_ZERO | POS_FIN,
            FloatValueDomain::PositiveFinite => POS_FIN,
            FloatValueDomain::LogProb => NEG_INF | NEG_FIN | ZERO_MASK,
            FloatValueDomain::MaskedLogit => NEG_INF | FINITE_MASK,
        };
        Self::clean(bits)
    }

    fn join(&self, other: &Self) -> Self {
        let merged_bits = self.bits | other.bits;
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
            pad_neginf_only: pad_only,
            pad_zero_only: pad_z_only,
            negated_of: neg_of,
            hazard: hz,
        }
    }

    fn without_bits(&self, strip: u8) -> Self {
        let nb = self.bits & !strip;
        Self {
            bits: nb,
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

fn parse_float_literal(lit: &str, contract: &KernelContract) -> FpVal {
    let t = lit.trim();
    if let Some(pk) = t.strip_prefix("fp_param:") {
        if let Some(sb) = contract.scalar_bindings.get(pk) {
            if let Some(vd) = sb.value_domain {
                return FpVal::from_domain(vd);
            }
        }
        return FpVal::clean(POS_FIN);
    }
    if let Some(hex) = t.strip_prefix("0f").or_else(|| t.strip_prefix("0F")) {
        if let Ok(u) = u32::from_str_radix(hex, 16) {
            return FpVal::clean(classify_f64(f64::from(f32::from_bits(u))));
        }
    }
    if let Some(hex) = t.strip_prefix("0d").or_else(|| t.strip_prefix("0D")) {
        if let Ok(u) = u64::from_str_radix(hex, 16) {
            return FpVal::clean(classify_f64(f64::from_bits(u)));
        }
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if hex.len() <= 8 {
            if let Ok(u) = u32::from_str_radix(hex, 16) {
                return FpVal::clean(classify_f64(f64::from(f32::from_bits(u))));
            }
        } else if let Ok(u) = u64::from_str_radix(hex, 16) {
            return FpVal::clean(classify_f64(f64::from_bits(u)));
        }
    }
    if t.eq_ignore_ascii_case("-inf") || t.eq_ignore_ascii_case("-infinity") {
        return FpVal::clean(NEG_INF);
    }
    if t.eq_ignore_ascii_case("inf")
        || t.eq_ignore_ascii_case("+inf")
        || t.eq_ignore_ascii_case("infinity")
    {
        return FpVal::clean(POS_INF);
    }
    if let Ok(iv) = t.parse::<i64>() {
        let u = (iv as i32) as u32;
        return FpVal::clean(classify_f64(f64::from(f32::from_bits(u))));
    }
    if let Ok(fv) = t.parse::<f64>() {
        return FpVal::clean(classify_f64(fv));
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
    FpVal {
        bits: r,
        pad_neginf_only: false,
        pad_zero_only: false,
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

fn fp_add(a: &FpVal, b: &FpVal, site: &str) -> FpVal {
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
            if (xa == POS_INF && yb == NEG_INF) || (xa == NEG_INF && yb == POS_INF) {
                r |= NAN_BIT;
            } else if xa == POS_INF || yb == POS_INF {
                r |= POS_INF;
            } else if xa == NEG_INF || yb == NEG_INF {
                r |= NEG_INF;
            } else if (xa & ZERO_MASK) != 0 && (yb & ZERO_MASK) != 0 {
                if xa == POS_ZERO || yb == POS_ZERO {
                    r |= POS_ZERO;
                } else {
                    r |= NEG_ZERO;
                }
            } else if (xa & ZERO_MASK) != 0 {
                r |= yb;
            } else if (yb & ZERO_MASK) != 0 {
                r |= xa;
            } else if xa == POS_FIN && yb == POS_FIN {
                r |= POS_FIN;
            } else if xa == NEG_FIN && yb == NEG_FIN {
                r |= NEG_FIN;
            } else {
                r |= NEG_FIN | POS_ZERO | POS_FIN;
            }
        }
    }

    let pad_n_only = (r & NEG_INF) != 0
        && ((a.pad_neginf_only && (b.bits & (INF_MASK | NAN_BIT)) == 0)
            || (b.pad_neginf_only && (a.bits & (INF_MASK | NAN_BIT)) == 0));
    let nonneg_only = (a.bits & (NEG_INF | NEG_FIN | NAN_BIT)) == 0
        && (b.bits & (NEG_INF | NEG_FIN | NAN_BIT)) == 0;
    let pad_z_only = nonneg_only && (r & ZERO_MASK) != 0 && a.pad_zero_only && b.pad_zero_only;
    FpVal {
        bits: r,
        pad_neginf_only: pad_n_only,
        pad_zero_only: pad_z_only,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn fp_sub(a: &FpVal, b: &FpVal, site: &str) -> FpVal {
    let nb = fp_neg(b, None);
    fp_add(a, &nb, site)
}

fn fp_mul(a: &FpVal, b: &FpVal, same_operand: bool, neg_pair: bool, site: &str) -> FpVal {
    if same_operand {
        let mut r = a.bits & NAN_BIT;
        if (a.bits & INF_MASK) != 0 {
            r |= POS_INF;
        }
        if (a.bits & (NEG_FIN | POS_FIN)) != 0 {
            r |= POS_FIN;
        }
        if (a.bits & ZERO_MASK) != 0 {
            r |= POS_ZERO;
        }
        return FpVal {
            bits: r,
            pad_neginf_only: false,
            pad_zero_only: false,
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
            let same_sign = ((xa & pos_group) != 0) == ((yb & pos_group) != 0);
            if ((xa & ZERO_MASK) != 0 && (yb & INF_MASK) != 0)
                || ((yb & ZERO_MASK) != 0 && (xa & INF_MASK) != 0)
            {
                r |= NAN_BIT;
            } else if (xa & ZERO_MASK) != 0 || (yb & ZERO_MASK) != 0 {
                r |= if same_sign { POS_ZERO } else { NEG_ZERO };
            } else if (xa & INF_MASK) != 0 || (yb & INF_MASK) != 0 {
                r |= if same_sign { POS_INF } else { NEG_INF };
            } else {
                r |= if same_sign { POS_FIN } else { NEG_FIN };
            }
        }
    }

    let pad_n_only = (r & NEG_INF) != 0
        && ((a.pad_neginf_only && b.bits == POS_FIN) || (b.pad_neginf_only && a.bits == POS_FIN));
    FpVal {
        bits: r,
        pad_neginf_only: pad_n_only,
        pad_zero_only: false,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn fp_div(a: &FpVal, b: &FpVal, site: &str) -> FpVal {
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
            } else {
                r |= if same_sign { POS_FIN } else { NEG_FIN };
            }
        }
    }

    FpVal {
        bits: r,
        pad_neginf_only: false,
        pad_zero_only: false,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), new_hz),
    }
}

fn fp_exp(a: &FpVal) -> FpVal {
    let mut r = a.bits & NAN_BIT;
    if (a.bits & NEG_INF) != 0 {
        r |= POS_ZERO;
    }
    if (a.bits & FINITE_MASK) != 0 {
        r |= POS_FIN;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
    }
    let pad_z = a.pad_neginf_only && (a.bits & FINITE_MASK) != 0 && (r & ZERO_MASK) != 0;
    FpVal {
        bits: r,
        pad_neginf_only: false,
        pad_zero_only: pad_z,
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
    if (a.bits & POS_FIN) != 0 {
        r |= NEG_FIN | POS_ZERO | POS_FIN;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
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
        pad_neginf_only: false,
        pad_zero_only: false,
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
    if (a.bits & POS_FIN) != 0 {
        r |= POS_FIN;
    }
    if (a.bits & POS_INF) != 0 {
        r |= POS_INF;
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
        pad_neginf_only: false,
        pad_zero_only: false,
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
    let has_neginf = (r & NEG_INF) != 0;
    let pad_only = has_neginf
        && (((a.bits & NEG_INF) == 0 || a.pad_neginf_only)
            && ((b.bits & NEG_INF) == 0 || b.pad_neginf_only));
    FpVal {
        bits: r,
        pad_neginf_only: pad_only,
        pad_zero_only: false,
        negated_of: None,
        hazard: inherit_or_new(a, Some(b), None),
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
                if lo >= 1 {
                    return FpVal::clean(POS_FIN);
                }
                if lo == 0 && hi == 0 {
                    return FpVal::clean(POS_ZERO);
                }
                if lo >= 0 {
                    return FpVal::clean(POS_ZERO | POS_FIN);
                }
                if hi <= -1 {
                    return FpVal::clean(NEG_FIN);
                }
                if hi <= 0 {
                    return FpVal::clean(NEG_FIN | POS_ZERO);
                }
            }
        }
        if let Some(floor_lo) = Self::infer_unbounded_max_floor(&resolved) {
            if floor_lo >= 1 {
                return FpVal::clean(POS_FIN);
            }
            if floor_lo >= 0 {
                return FpVal::clean(POS_ZERO | POS_FIN);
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
            return ov.clone();
        }
        if !overrides.is_empty() && depth < 24 {
            if let Some(cached) = memo.get(name) {
                return cached.clone();
            }
            if let Some(ve) = self.val_defs.get(name) {
                let computed = self.eval_val(ve, 0, overrides, memo, name, depth + 1);
                memo.insert(name.to_string(), computed.clone());
                return computed;
            }
        }
        if let Some(fv) = self.reg_env.get(name) {
            return fv.clone();
        }
        match self.sym_defs.get(name) {
            Some(SymExpr::Const(bits)) => {
                let u = (*bits as i32) as u32;
                return FpVal::clean(classify_f64(f64::from(f32::from_bits(u))));
            }
            Some(SymExpr::Var(alias)) if alias != name && depth < 16 => {
                return self.lookup_reg(alias, overrides, memo, depth + 1);
            }
            _ => {}
        }
        if self.contract.dims.contains_key(name) {
            return FpVal::clean(POS_FIN);
        }
        FpVal::clean(FINITE_MASK)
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
                    return match tb.value_domain {
                        Some(vd) => FpVal::from_domain(vd),
                        None => FpVal::clean(FINITE_MASK),
                    };
                }
                let k_exact = sram_key(tensor, byte_offset, epoch);
                if let Some(sv) = self.sram_env.get(&k_exact) {
                    return sv.clone();
                }
                let k_ep = format!("{}@ep{}", tensor, epoch);
                if let Some(sv) = self.sram_env.get(&k_ep) {
                    return sv.clone();
                }
                FpVal::clean(FINITE_MASK)
            }
            ValueExpr::Unary { op, arg } => {
                let av = self.eval_val(arg, epoch, overrides, memo, site, depth + 1);
                match op.as_str() {
                    "neg" => {
                        let src_v = match arg.as_ref() {
                            ValueExpr::Var(rn) => Some(rn.clone()),
                            _ => None,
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
                        FpVal {
                            bits: r,
                            pad_neginf_only: false,
                            pad_zero_only: false,
                            negated_of: None,
                            hazard: av.hazard,
                        }
                    }
                    "exp" | "vexp" => fp_exp(&av),
                    "ln" | "vln" => fp_ln(&av, site),
                    "sqrt" | "vsqrt" => fp_sqrt(&av, site),
                    "rsqrt" | "vrsqrt" => {
                        let sq = fp_sqrt(&av, site);
                        let one = FpVal::clean(POS_FIN);
                        fp_div(&one, &sq, site)
                    }
                    "rcp" => {
                        let one = FpVal::clean(POS_FIN);
                        fp_div(&one, &av, site)
                    }
                    "varange" => FpVal::clean(POS_ZERO | POS_FIN),
                    "vreduce_max" | "shfl_reduce" => {
                        let mut cur = av;
                        if cur.pad_neginf_only && (cur.bits & FINITE_MASK) != 0 {
                            cur = cur.without_bits(NEG_INF);
                        }
                        if cur.pad_zero_only && (cur.bits & POS_FIN) != 0 {
                            cur = cur.without_bits(ZERO_MASK);
                        }
                        cur
                    }
                    "vreduce_sum" => fp_add(&av, &av, site),
                    "trunc_fp8_e4m3" => {
                        if (av.bits & INF_MASK) != 0 {
                            FpVal {
                                bits: (av.bits & !INF_MASK) | NAN_BIT,
                                pad_neginf_only: false,
                                pad_zero_only: false,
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
                            av
                        }
                    }
                    _ => av,
                }
            }
            ValueExpr::Binary { op, lhs, rhs, .. } => {
                let lv = self.eval_val(lhs, epoch, overrides, memo, site, depth + 1);
                let rv = self.eval_val(rhs, epoch, overrides, memo, site, depth + 1);
                match op.as_str() {
                    "pad_merge" => {
                        let mut joined = lv.join(&rv);
                        if (lv.bits & NEG_INF) == 0
                            && (rv.bits & NEG_INF) != 0
                            && (lv.bits & FINITE_MASK) != 0
                        {
                            joined.pad_neginf_only = true;
                        }
                        joined
                    }
                    "vec_pack" => lv.join(&rv),
                    "add" | "vadd" => fp_add(&lv, &rv, site),
                    "sub" | "vsub" => fp_sub(&lv, &rv, site),
                    "mul" | "vmul" => {
                        let same = lhs == rhs;
                        let neg_pair = match (lhs.as_ref(), rhs.as_ref()) {
                            (ValueExpr::Var(la), ValueExpr::Var(rb)) => {
                                lv.negated_of.as_deref() == Some(rb.as_str())
                                    || rv.negated_of.as_deref() == Some(la.as_str())
                            }
                            _ => false,
                        };
                        fp_mul(&lv, &rv, same, neg_pair, site)
                    }
                    "div" | "vdiv" => fp_div(&lv, &rv, site),
                    "max" | "vmax" => fp_minmax(&lv, &rv, true),
                    "min" | "vmin" => fp_minmax(&lv, &rv, false),
                    _ => lv.join(&rv),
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

    let mut sym_defs: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut val_defs: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut bool_defs: BTreeMap<String, BoolExpr> = BTreeMap::new();

    for &bb in &dom.rpo {
        for inst in &raw_cfg.blocks[bb].insts {
            match inst {
                CfgInst::AssignSym { dst, expr, .. } => {
                    sym_defs.insert(dst.clone(), expr.clone());
                }
                CfgInst::AssignVal { dst, val, .. } => {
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
        reg_env: BTreeMap::new(),
        sram_env: BTreeMap::new(),
        sram_bool: BTreeMap::new(),
    };

    let mut reachable_bbs = BTreeSet::new();
    let mut reachable_edges = BTreeSet::new();
    let mut store_epochs: BTreeMap<usize, usize> = BTreeMap::new();

    for _ in 0..5 {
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
                if let Some(joined) = acc {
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
                        let fv = state.eval_val(
                            val,
                            cur_epoch,
                            &BTreeMap::new(),
                            &mut BTreeMap::new(),
                            dst,
                            0,
                        );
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
                                        let merged = if matches!(logical_lo, SymExpr::Const(_)) {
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
                    let fv = state.eval_val(
                        ve,
                        ep,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                        &format!("gm_store:{}:op{}", buffer, op_id),
                        0,
                    );
                    if let Some(hz) = fv.hazard {
                        let dedup_k = (hz.rule_id.to_string(), buffer.clone());
                        if reported_keys.contains(&dedup_k) {
                            continue;
                        }
                        let mop_opt = kernel.mem_ops.iter().find(|m| m.op_id == *op_id);
                        let sat_res: Result<Option<BTreeMap<String, i64>>, String> = (|| {
                            let mut ctx = SmtContext::new(contract)?;
                            let active_l = match mop_opt {
                                Some(m) => m.active_loops.as_slice(),
                                None => &[],
                            };
                            ctx.bind_exec_domain(arch, kernel, active_l)?;
                            let g_expr = match mop_opt {
                                Some(m) => m.guard.clone(),
                                None => BoolExpr::Lit(true),
                            };
                            match ctx.check_single(
                                z3,
                                &BoolExpr::Lit(true),
                                &g_expr,
                                &["block_idx", "step"],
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
