use kverify_ir::expr::collect_bool_vars;
use std::collections::{BTreeMap, BTreeSet};

use kverify_ir::cfg::{BlockId, CfgInst, CfgProgram, MemKind, PtrInfo, SyncKind, Terminator};
use kverify_ir::dom::{
    compute_dominators, compute_post_dominators, DominatorTree, PostDominatorTree,
};
use kverify_ir::expr::{
    collect_sym_vars, collect_unknowns_bool, collect_unknowns_sym, collect_unknowns_val,
    eval_const_bool, eval_const_sym, subst_bool, subst_sym, subst_val, BoolExpr, CmpOp, SymExpr,
    ValueExpr,
};

use crate::egraph::simplify_sym_via_egraph;
use crate::loops::{analyze_loops, LoopForest, NaturalLoop};
use crate::model::{
    AnalyzedKernel, LoopDimension, LoweredCastObligation, LoweredLifecycleOp, LoweredMemOp,
    LoweredSyncOp, LoweredTmaTransfer, LoweredValOp, PhaseTag,
};
use crate::slice::slice_cone_of_influence;

fn is_power_of_two_pos(v: i64) -> bool {
    v > 0 && (v & (v - 1)) == 0
}

fn extract_bit_runs_u64(mut mask: u64) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    let mut bit = 0u32;
    while mask != 0 && bit < 63 {
        let tz = mask.trailing_zeros();
        bit += tz;
        mask >>= tz;
        let ones = (!mask).trailing_zeros();
        let hi = (bit + ones).min(62);
        if hi > bit {
            runs.push((bit, hi));
        }
        if ones >= 64 {
            break;
        }
        bit += ones;
        mask >>= ones;
    }
    runs
}

fn is_provably_nonneg_sym(e: &SymExpr) -> bool {
    match e {
        SymExpr::Const(v) => *v >= 0,
        SymExpr::Var(n) => {
            n == "tid"
                || n == "block_idx"
                || n == "sub_block_idx"
                || n == "step"
                || n.starts_with("ctaid_")
                || n.starts_with("step_")
        }
        SymExpr::Mod(_, m) => *m > 0,
        SymExpr::FloorDiv(n, d) | SymExpr::CeilDiv(n, d) | SymExpr::AlignUp(n, d) => {
            *d > 0 && is_provably_nonneg_sym(n)
        }
        SymExpr::Add(a, b)
        | SymExpr::Mul(a, b)
        | SymExpr::BitAnd(a, b)
        | SymExpr::BitOr(a, b)
        | SymExpr::BitXor(a, b)
        | SymExpr::BitShl(a, b)
        | SymExpr::BitShr(a, b) => is_provably_nonneg_sym(a) && is_provably_nonneg_sym(b),
        SymExpr::TruncBits { .. } | SymExpr::ZeroExt { .. } => true,
        SymExpr::SignExt { expr: inner, bits } => {
            if (1..=62).contains(bits) {
                provable_nonneg_upper_bound(inner)
                    .is_some_and(|ub| ub <= (1i128 << (*bits - 1)) - 1)
            } else {
                is_provably_nonneg_sym(inner)
            }
        }
        SymExpr::Ite {
            then_val, else_val, ..
        } => is_provably_nonneg_sym(then_val) && is_provably_nonneg_sym(else_val),
        _ => false,
    }
}

fn provable_nonneg_upper_bound(e: &SymExpr) -> Option<i128> {
    match e {
        SymExpr::Const(v) if *v >= 0 => Some(i128::from(*v)),
        SymExpr::Mod(_, m) if *m > 0 => Some(i128::from(*m - 1)),
        SymExpr::FloorDiv(n, d) if *d > 0 => Some(provable_nonneg_upper_bound(n)? / i128::from(*d)),
        SymExpr::CeilDiv(n, d) if *d > 0 => {
            let un = provable_nonneg_upper_bound(n)?;
            let di = i128::from(*d);
            Some(un.checked_add(di - 1)? / di)
        }
        SymExpr::Add(a, b) => {
            provable_nonneg_upper_bound(a)?.checked_add(provable_nonneg_upper_bound(b)?)
        }
        SymExpr::Mul(a, b) => {
            provable_nonneg_upper_bound(a)?.checked_mul(provable_nonneg_upper_bound(b)?)
        }
        SymExpr::BitAnd(a, b) => {
            match (
                provable_nonneg_upper_bound(a),
                provable_nonneg_upper_bound(b),
            ) {
                (Some(ua), Some(ub)) => Some(ua.min(ub)),
                (Some(u), None) | (None, Some(u)) => Some(u),
                (None, None) => None,
            }
        }
        SymExpr::TruncBits { bits, .. } | SymExpr::ZeroExt { bits, .. }
            if (1..=62).contains(bits) =>
        {
            Some((1i128 << *bits) - 1)
        }
        SymExpr::SignExt { expr: inner, bits } if (1..=62).contains(bits) => {
            let ui = provable_nonneg_upper_bound(inner)?;
            if ui <= (1i128 << (*bits - 1)) - 1 {
                Some(ui)
            } else {
                None
            }
        }
        SymExpr::Ite {
            then_val, else_val, ..
        } => {
            Some(provable_nonneg_upper_bound(then_val)?.max(provable_nonneg_upper_bound(else_val)?))
        }
        _ => None,
    }
}

fn possible_nonzero_bits_u64(e: &SymExpr) -> Option<u64> {
    if !is_provably_nonneg_sym(e) {
        return None;
    }
    match e {
        SymExpr::Const(v) if *v >= 0 => Some(*v as u64),
        SymExpr::Mod(_, m) if *m > 0 => {
            let cap = (*m as u64).next_power_of_two();
            Some(cap - 1)
        }
        SymExpr::TruncBits { bits, .. } | SymExpr::ZeroExt { bits, .. }
            if (1..=63).contains(bits) =>
        {
            Some((1u64 << *bits) - 1)
        }
        SymExpr::FloorDiv(n, d) if is_power_of_two_pos(*d) => {
            let mn = possible_nonzero_bits_u64(n)?;
            Some(mn >> d.unsigned_abs().trailing_zeros())
        }
        SymExpr::Mul(a, b) => match (a.as_ref(), b.as_ref()) {
            (inner, SymExpr::Const(sc)) | (SymExpr::Const(sc), inner) if *sc > 0 => {
                let tz = sc.unsigned_abs().trailing_zeros().min(63);
                if is_power_of_two_pos(*sc) {
                    let mi = possible_nonzero_bits_u64(inner).map_or(!0u64, |v| v);
                    mi.checked_shl(tz)
                } else {
                    (!0u64).checked_shl(tz)
                }
            }
            _ => Some(!0u64),
        },
        SymExpr::Add(a, b) => {
            let ma = possible_nonzero_bits_u64(a)?;
            let mb = possible_nonzero_bits_u64(b)?;
            if (ma & mb) == 0 {
                Some(ma | mb)
            } else {
                let tz = ma.trailing_zeros().min(mb.trailing_zeros()).min(63);
                let sum_hi = ma.saturating_add(mb);
                let cap = if sum_hi < (1u64 << 62) {
                    ((sum_hi + 1).next_power_of_two()) - 1
                } else {
                    !0u64
                };
                Some(cap & (!0u64).checked_shl(tz)?)
            }
        }
        SymExpr::BitAnd(a, b) => match (possible_nonzero_bits_u64(a), possible_nonzero_bits_u64(b))
        {
            (Some(ma), Some(mb)) => Some(ma & mb),
            (Some(m), None) | (None, Some(m)) => Some(m),
            (None, None) => Some(!0u64),
        },
        SymExpr::BitOr(a, b) | SymExpr::BitXor(a, b) => {
            let ma = possible_nonzero_bits_u64(a)?;
            let mb = possible_nonzero_bits_u64(b)?;
            Some(ma | mb)
        }
        _ => Some(!0u64),
    }
}

fn bit_support_mask(e: &SymExpr) -> Option<u32> {
    match e {
        SymExpr::Const(v) if u16::try_from(*v).is_ok() => Some(*v as u32),
        SymExpr::Mod(_, m) if is_power_of_two_pos(*m) && *m <= i64::from(u16::MAX) + 1 => {
            Some((*m - 1) as u32)
        }
        SymExpr::TruncBits { bits, .. } | SymExpr::ZeroExt { bits, .. } if *bits <= 16 => {
            Some(((1u32 << *bits) - 1) as u32)
        }
        SymExpr::Mul(a, b) => {
            if let (SymExpr::FloorDiv(inner_m, lo), SymExpr::Const(sc)) = (a.as_ref(), b.as_ref()) {
                if let SymExpr::Mod(_, hi) = inner_m.as_ref() {
                    if *lo == *sc
                        && is_power_of_two_pos(*sc)
                        && is_power_of_two_pos(*hi)
                        && *hi <= i64::from(u16::MAX) + 1
                        && *hi > *lo
                    {
                        return Some((*hi - *lo) as u32);
                    }
                }
            }
            match (a.as_ref(), b.as_ref()) {
                (inner, SymExpr::Const(sc)) | (SymExpr::Const(sc), inner)
                    if is_power_of_two_pos(*sc) && u16::try_from(*sc).is_ok() =>
                {
                    bit_support_mask(inner).and_then(|m| {
                        let scaled = (m as u64).saturating_mul(*sc as u64);
                        if u16::try_from(scaled).is_ok() {
                            Some(scaled as u32)
                        } else {
                            None
                        }
                    })
                }
                _ => None,
            }
        }
        SymExpr::Add(a, b) => {
            let ma = bit_support_mask(a)?;
            let mb = bit_support_mask(b)?;
            if (ma & mb) == 0 {
                Some(ma | mb)
            } else {
                None
            }
        }
        SymExpr::BitOr(a, b) | SymExpr::BitXor(a, b) => {
            let ma = bit_support_mask(a)?;
            let mb = bit_support_mask(b)?;
            Some(ma | mb)
        }
        SymExpr::BitAnd(a, b) => match (bit_support_mask(a), bit_support_mask(b)) {
            (Some(ma), Some(mb)) => Some(ma & mb),
            (Some(m), None) | (None, Some(m)) => Some(m),
            (None, None) => None,
        },
        _ => None,
    }
}

fn decompose_pos_bitmask(expr_part: &SymExpr, mask: i64) -> Option<SymExpr> {
    if mask <= 0 {
        return None;
    }
    if ((mask + 1) & mask) == 0 {
        return Some(SymExpr::Mod(Box::new(expr_part.clone()), mask + 1));
    }
    let stripped = expr_part;
    if let SymExpr::Mul(inner_e, scale_box) = stripped {
        if let SymExpr::Const(scale) = **scale_box {
            if is_power_of_two_pos(scale) && mask % scale == 0 {
                let shifted_mask = mask / scale;
                if shifted_mask > 0 && ((shifted_mask + 1) & shifted_mask) == 0 {
                    let mod_v = shifted_mask + 1;
                    return Some(SymExpr::mul(
                        SymExpr::Mod(Box::new((**inner_e).clone()), mod_v),
                        SymExpr::Const(scale),
                    ));
                }
            }
        }
    }
    let runs = extract_bit_runs_u64(mask as u64);
    if runs.is_empty() || runs.len() > 8 {
        return None;
    }
    let mut acc = SymExpr::Const(0);
    for (lo_b, hi_b) in runs {
        let hi_mod = 1i64 << hi_b;
        let scale = 1i64 << lo_b;
        let term = match stripped {
            SymExpr::Mul(inner_e, scale_box) if matches!(**scale_box, SymExpr::Const(sc) if is_power_of_two_pos(sc) && sc <= scale) =>
            {
                let sc = match **scale_box {
                    SymExpr::Const(v) => v,
                    _ => 1,
                };
                let inner_hi = hi_mod / sc;
                let inner_lo = scale / sc;
                let m_part = SymExpr::Mod(Box::new((**inner_e).clone()), inner_hi);
                let d_part = if inner_lo <= 1 {
                    m_part
                } else {
                    SymExpr::FloorDiv(Box::new(m_part), inner_lo)
                };
                SymExpr::mul(d_part, SymExpr::Const(scale))
            }
            _ => {
                let inner_mod = SymExpr::Mod(Box::new(expr_part.clone()), hi_mod);
                if scale == 1 {
                    inner_mod
                } else {
                    SymExpr::mul(
                        SymExpr::FloorDiv(Box::new(inner_mod), scale),
                        SymExpr::Const(scale),
                    )
                }
            }
        };
        acc = SymExpr::add(acc, term);
    }
    Some(acc)
}

fn map_guard_or_true(m: &BTreeMap<BlockId, BoolExpr>, k: BlockId) -> BoolExpr {
    match m.get(&k) {
        Some(g) => g.clone(),
        None => BoolExpr::Lit(true),
    }
}

fn strip_same_width_ring_mods(e: &SymExpr, bits: u32) -> (SymExpr, bool) {
    match e {
        SymExpr::TruncBits {
            expr: inner,
            bits: b,
        }
        | SymExpr::ZeroExt {
            expr: inner,
            bits: b,
        }
        | SymExpr::SignExt {
            expr: inner,
            bits: b,
        } if *b >= bits => {
            let (si, _) = strip_same_width_ring_mods(inner, bits);
            (si, true)
        }
        SymExpr::Add(a, b) => {
            let (sa, ca) = strip_same_width_ring_mods(a, bits);
            let (sb, cb) = strip_same_width_ring_mods(b, bits);
            if ca || cb {
                (SymExpr::add(sa, sb), true)
            } else {
                (e.clone(), false)
            }
        }
        SymExpr::Sub(a, b) => {
            let (sa, ca) = strip_same_width_ring_mods(a, bits);
            let (sb, cb) = strip_same_width_ring_mods(b, bits);
            if ca || cb {
                (SymExpr::sub(sa, sb), true)
            } else {
                (e.clone(), false)
            }
        }
        SymExpr::Mul(a, b) => {
            let (sa, ca) = strip_same_width_ring_mods(a, bits);
            let (sb, cb) = strip_same_width_ring_mods(b, bits);
            if ca || cb {
                (SymExpr::mul(sa, sb), true)
            } else {
                (e.clone(), false)
            }
        }
        _ => (e.clone(), false),
    }
}

fn normalize_sym(
    expr: &SymExpr,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    depth: usize,
) -> SymExpr {
    if depth > 64 {
        return expr.clone();
    }
    match expr {
        SymExpr::Const(v) => SymExpr::Const(*v),
        SymExpr::Var(name) => {
            if let Some(bound) = ssa_sym.get(name) {
                if bound == expr {
                    return expr.clone();
                }
                return normalize_sym(bound, ssa_sym, ssa_bool, depth + 1);
            }
            if let Some(b_bound) = ssa_bool.get(name) {
                let nb = normalize_bool(b_bound, ssa_sym, ssa_bool, depth + 1);
                return match nb {
                    BoolExpr::Lit(true) => SymExpr::Const(1),
                    BoolExpr::Lit(false) => SymExpr::Const(0),
                    other => SymExpr::Ite {
                        cond: Box::new(other),
                        then_val: Box::new(SymExpr::Const(1)),
                        else_val: Box::new(SymExpr::Const(0)),
                    },
                };
            }
            if name.starts_with('%') && !name.contains("__ssa") {
                return SymExpr::UnknownVal(format!("Unbound scalar {name}"));
            }
            SymExpr::Var(name.clone())
        }
        SymExpr::Add(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            fn try_euclid_reconstruct(a: &SymExpr, b: &SymExpr) -> Option<SymExpr> {
                match (a, b) {
                    (v, SymExpr::Sub(x, y)) if v == y.as_ref() => Some((**x).clone()),
                    (SymExpr::Mul(q_box, c1_box), SymExpr::Mod(x2, k2)) => {
                        if let (SymExpr::FloorDiv(x1, k1), SymExpr::Const(c1)) =
                            (q_box.as_ref(), c1_box.as_ref())
                        {
                            if k1 == k2 && *c1 == *k1 && x1 == x2 {
                                return Some((**x1).clone());
                            }
                        }
                        None
                    }
                    (SymExpr::Mul(q_box, d1_box), SymExpr::SymMod(x2, d2_box)) => {
                        if let SymExpr::SymDiv(x1, dq_box) = q_box.as_ref() {
                            if dq_box == d1_box && dq_box == d2_box && x1 == x2 {
                                return Some((**x1).clone());
                            }
                        }
                        if let SymExpr::SymDiv(x1, dq_box) = d1_box.as_ref() {
                            if dq_box == q_box && dq_box == d2_box && x1 == x2 {
                                return Some((**x1).clone());
                            }
                        }
                        None
                    }
                    (SymExpr::Mul(q_box, c1_box), SymExpr::Mul(r_box, c2_box)) => {
                        if let (
                            SymExpr::FloorDiv(x1, k1),
                            SymExpr::Const(c1),
                            SymExpr::Mod(x2, k2),
                            SymExpr::Const(c2),
                        ) = (
                            q_box.as_ref(),
                            c1_box.as_ref(),
                            r_box.as_ref(),
                            c2_box.as_ref(),
                        ) {
                            if k1 == k2 && *c2 > 0 && k1.checked_mul(*c2) == Some(*c1) && x1 == x2 {
                                return Some(SymExpr::mul((**x1).clone(), SymExpr::Const(*c2)));
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            if let Some(reconstructed) =
                try_euclid_reconstruct(&nl, &nr).or_else(|| try_euclid_reconstruct(&nr, &nl))
            {
                return reconstructed;
            }
            fn factor_or_add(a: SymExpr, b: SymExpr) -> SymExpr {
                match (&a, &b) {
                    (SymExpr::Mul(x1, s1), SymExpr::Mul(x2, s2)) if s1 == s2 => {
                        return SymExpr::mul(
                            factor_or_add((**x1).clone(), (**x2).clone()),
                            (**s1).clone(),
                        );
                    }
                    (SymExpr::Mul(s1, x1), SymExpr::Mul(s2, x2)) if s1 == s2 => {
                        return SymExpr::mul(
                            (**s1).clone(),
                            factor_or_add((**x1).clone(), (**x2).clone()),
                        );
                    }
                    (SymExpr::Add(p1, p2), SymExpr::Mul(x2, s2)) => {
                        if let SymExpr::Mul(x1, s1) = p2.as_ref() {
                            if s1 == s2 {
                                return SymExpr::add(
                                    (**p1).clone(),
                                    SymExpr::mul(
                                        factor_or_add((**x1).clone(), (**x2).clone()),
                                        (**s1).clone(),
                                    ),
                                );
                            }
                        }
                        if let SymExpr::Mul(x1, s1) = p1.as_ref() {
                            if s1 == s2 {
                                return SymExpr::add(
                                    (**p2).clone(),
                                    SymExpr::mul(
                                        factor_or_add((**x1).clone(), (**x2).clone()),
                                        (**s1).clone(),
                                    ),
                                );
                            }
                        }
                    }
                    (SymExpr::Mul(x1, s1), SymExpr::Add(p1, p2)) => {
                        if let SymExpr::Mul(x2, s2) = p2.as_ref() {
                            if s1 == s2 {
                                return SymExpr::add(
                                    (**p1).clone(),
                                    SymExpr::mul(
                                        factor_or_add((**x1).clone(), (**x2).clone()),
                                        (**s1).clone(),
                                    ),
                                );
                            }
                        }
                        if let SymExpr::Mul(x2, s2) = p1.as_ref() {
                            if s1 == s2 {
                                return SymExpr::add(
                                    (**p2).clone(),
                                    SymExpr::mul(
                                        factor_or_add((**x1).clone(), (**x2).clone()),
                                        (**s1).clone(),
                                    ),
                                );
                            }
                        }
                    }
                    _ => {}
                }
                SymExpr::add(a, b)
            }
            factor_or_add(nl, nr)
        }
        SymExpr::Sub(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let SymExpr::Mul(a_box, b_box) = &nr {
                match (a_box.as_ref(), b_box.as_ref()) {
                    (SymExpr::FloorDiv(x_div, d), SymExpr::Const(c))
                    | (SymExpr::Const(c), SymExpr::FloorDiv(x_div, d))
                        if *d > 0 && *c == *d && x_div.as_ref() == &nl =>
                    {
                        return SymExpr::Mod(Box::new(nl), *d);
                    }
                    (SymExpr::SymDiv(x_div, d_div), d_mul)
                    | (d_mul, SymExpr::SymDiv(x_div, d_div))
                        if d_div.as_ref() == d_mul && x_div.as_ref() == &nl =>
                    {
                        return SymExpr::SymMod(Box::new(nl), Box::new(d_mul.clone()));
                    }
                    _ => {}
                }
            }
            SymExpr::sub(nl, nr)
        }
        SymExpr::Mul(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            match (&nl, &nr) {
                (SymExpr::Mul(inner_l, inner_c), SymExpr::Const(c2)) => {
                    if let SymExpr::Const(c1) = **inner_c {
                        if let Some(prod) = c1.checked_mul(*c2) {
                            return SymExpr::mul((**inner_l).clone(), SymExpr::Const(prod));
                        }
                    }
                    SymExpr::mul(nl, nr)
                }
                _ => SymExpr::mul(nl, nr),
            }
        }
        SymExpr::FloorDiv(n, d) => {
            let nn = normalize_sym(n, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nn.first_unknown() {
                return SymExpr::UnknownVal(u.to_string());
            }
            if *d <= 0 {
                return SymExpr::UnknownVal(format!("Non-positive divisor {}", d));
            }
            if *d == 1 {
                return nn;
            }
            if let SymExpr::Const(v) = nn {
                return SymExpr::Const(v.div_euclid(*d));
            }
            SymExpr::FloorDiv(Box::new(nn), *d)
        }
        SymExpr::CeilDiv(n, d) => {
            let nn = normalize_sym(n, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nn.first_unknown() {
                return SymExpr::UnknownVal(u.to_string());
            }
            if *d <= 0 {
                return SymExpr::UnknownVal(format!("Non-positive ceil divisor {}", d));
            }
            if *d == 1 {
                return nn;
            }
            if let SymExpr::Const(v) = nn {
                return SymExpr::Const((v + *d - 1).div_euclid(*d));
            }
            SymExpr::CeilDiv(Box::new(nn), *d)
        }
        SymExpr::Mod(n, d) => {
            let nn = normalize_sym(n, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nn.first_unknown() {
                return SymExpr::UnknownVal(u.to_string());
            }
            if *d <= 0 {
                return SymExpr::UnknownVal(format!("Non-positive modulus {}", d));
            }
            if *d == 1 {
                return SymExpr::Const(0);
            }
            if let SymExpr::Const(v) = nn {
                return SymExpr::Const(v.rem_euclid(*d));
            }
            SymExpr::Mod(Box::new(nn), *d)
        }
        SymExpr::SignedDiv(l, r) | SymExpr::SignedRem(l, r) => {
            let n = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let d = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            let rem = matches!(expr, SymExpr::SignedRem(..));
            if is_provably_nonneg_sym(&n) {
                if let SymExpr::Const(k) = d {
                    if k > 1 {
                        return if rem {
                            SymExpr::Mod(Box::new(n), k)
                        } else {
                            SymExpr::FloorDiv(Box::new(n), k)
                        };
                    }
                }
            }
            SymExpr::trunc_divmod(n, d, rem)
        }
        SymExpr::SymDiv(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            if let SymExpr::Const(d) = &nr {
                if *d <= 0 {
                    return SymExpr::UnknownVal(format!("Non-positive symbolic divisor {}", d));
                }
                if *d == 1 {
                    return nl;
                }
                if let SymExpr::Const(v) = &nl {
                    return SymExpr::Const(v.div_euclid(*d));
                }
                return SymExpr::FloorDiv(Box::new(nl), *d);
            }
            if nl == nr {
                return SymExpr::Const(1);
            }
            SymExpr::SymDiv(Box::new(nl), Box::new(nr))
        }
        SymExpr::SymMod(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            if let SymExpr::Const(d) = &nr {
                if *d <= 0 {
                    return SymExpr::UnknownVal(format!("Non-positive symbolic modulus {}", d));
                }
                if *d == 1 {
                    return SymExpr::Const(0);
                }
                if let SymExpr::Const(v) = &nl {
                    return SymExpr::Const(v.rem_euclid(*d));
                }
                return SymExpr::Mod(Box::new(nl), *d);
            }
            if nl == nr {
                return SymExpr::Const(0);
            }
            SymExpr::SymMod(Box::new(nl), Box::new(nr))
        }
        SymExpr::AlignUp(e, a) => {
            let ne = normalize_sym(e, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = ne.first_unknown() {
                return SymExpr::UnknownVal(u.to_string());
            }
            SymExpr::align_up(ne, *a)
        }
        SymExpr::BitAnd(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            let (expr_part, mask_opt) = match (&nl, &nr) {
                (_, SymExpr::Const(m)) => (nl.clone(), Some(*m)),
                (SymExpr::Const(m), _) => (nr.clone(), Some(*m)),
                _ => (nl.clone(), None),
            };
            if let Some(mask) = mask_opt {
                if let SymExpr::Const(v) = &expr_part {
                    return SymExpr::Const(*v & mask);
                }
                if mask == 0 {
                    return SymExpr::Const(0);
                }
                if mask == -1 {
                    return expr_part;
                }
                let is_32bit_narrow = matches!(
                    &expr_part,
                    SymExpr::TruncBits {
                        bits: u32::BITS,
                        ..
                    } | SymExpr::ZeroExt {
                        bits: u32::BITS,
                        ..
                    } | SymExpr::SignExt {
                        bits: u32::BITS,
                        ..
                    }
                );
                if is_32bit_narrow
                    && (i64::from(i32::MAX) + 1..=i64::from(u32::MAX)).contains(&mask)
                {
                    let s32_mask = (mask as u32) as i32 as i64;
                    if s32_mask == -1 {
                        return expr_part;
                    }
                    if s32_mask < 0 && is_power_of_two_pos(-s32_mask) {
                        let align = -s32_mask;
                        return SymExpr::mul(
                            SymExpr::FloorDiv(Box::new(expr_part), align),
                            SymExpr::Const(align),
                        );
                    }
                }
                if mask > 0 {
                    if let Some(decomposed) = decompose_pos_bitmask(&expr_part, mask) {
                        return decomposed;
                    }
                }
                if mask < 0 {
                    if is_power_of_two_pos(-mask) {
                        let align = -mask;
                        return SymExpr::mul(
                            SymExpr::FloorDiv(Box::new(expr_part), align),
                            SymExpr::Const(align),
                        );
                    }
                    let inv = !mask;
                    if inv > 0 {
                        if let Some(cleared_bits) = decompose_pos_bitmask(&expr_part, inv) {
                            return SymExpr::sub(expr_part, cleared_bits);
                        }
                    }
                }
            }
            SymExpr::BitAnd(Box::new(nl), Box::new(nr))
        }
        SymExpr::BitOr(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            match (&nl, &nr) {
                (SymExpr::Const(a), SymExpr::Const(b)) => SymExpr::Const(*a | *b),
                (_, SymExpr::Const(0)) => nl,
                (SymExpr::Const(0), _) => nr,
                (sl, sr) => {
                    if let (Some(ml), Some(mr)) =
                        (possible_nonzero_bits_u64(sl), possible_nonzero_bits_u64(sr))
                    {
                        if (ml & mr) == 0 {
                            return SymExpr::add(nl, nr);
                        }
                    }
                    if let (Some(ml), Some(mr)) = (bit_support_mask(sl), bit_support_mask(sr)) {
                        if (ml & mr) == 0 {
                            return SymExpr::add(nl, nr);
                        }
                    }
                    if let (SymExpr::Mul(_, sc_box), Some(mr)) = (sl, bit_support_mask(sr)) {
                        if let SymExpr::Const(sc) = sc_box.as_ref() {
                            if is_power_of_two_pos(*sc) && (mr as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    if let (Some(ml), SymExpr::Mul(_, sc_box)) = (bit_support_mask(sl), sr) {
                        if let SymExpr::Const(sc) = sc_box.as_ref() {
                            if is_power_of_two_pos(*sc) && (ml as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    SymExpr::BitOr(Box::new(nl), Box::new(nr))
                }
            }
        }
        SymExpr::BitXor(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            if nl == nr {
                return SymExpr::Const(0);
            }
            match (&nl, &nr) {
                (SymExpr::Const(a), SymExpr::Const(b)) => SymExpr::Const(*a ^ *b),
                (_, SymExpr::Const(0)) => nl,
                (SymExpr::Const(0), _) => nr,
                (m @ SymExpr::Mod(_, 2), SymExpr::Const(1))
                | (SymExpr::Const(1), m @ SymExpr::Mod(_, 2)) => {
                    SymExpr::sub(SymExpr::Const(1), m.clone())
                }
                (SymExpr::Mul(ma, mb), SymExpr::Const(k))
                | (SymExpr::Const(k), SymExpr::Mul(ma, mb))
                    if is_power_of_two_pos(*k) =>
                {
                    match (ma.as_ref(), mb.as_ref()) {
                        (m @ SymExpr::Mod(_, 2), SymExpr::Const(c))
                        | (SymExpr::Const(c), m @ SymExpr::Mod(_, 2))
                            if *c == *k =>
                        {
                            SymExpr::mul(
                                SymExpr::sub(SymExpr::Const(1), m.clone()),
                                SymExpr::Const(*k),
                            )
                        }
                        _ => {
                            if let (Some(ml), Some(mr)) =
                                (bit_support_mask(&nl), bit_support_mask(&nr))
                            {
                                if (ml & mr) == 0 {
                                    return SymExpr::add(nl, nr);
                                }
                            }
                            SymExpr::BitXor(Box::new(nl), Box::new(nr))
                        }
                    }
                }
                (sl, sr) => {
                    if let (Some(ml), Some(mr)) =
                        (possible_nonzero_bits_u64(sl), possible_nonzero_bits_u64(sr))
                    {
                        if (ml & mr) == 0 {
                            return SymExpr::add(nl, nr);
                        }
                    }
                    if let (Some(ml), Some(mr)) = (bit_support_mask(sl), bit_support_mask(sr)) {
                        if (ml & mr) == 0 {
                            return SymExpr::add(nl, nr);
                        }
                    }
                    if let (SymExpr::Mul(_, sc_box), Some(mr)) = (sl, bit_support_mask(sr)) {
                        if let SymExpr::Const(sc) = sc_box.as_ref() {
                            if is_power_of_two_pos(*sc) && (mr as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    if let (Some(ml), SymExpr::Mul(_, sc_box)) = (bit_support_mask(sl), sr) {
                        if let SymExpr::Const(sc) = sc_box.as_ref() {
                            if is_power_of_two_pos(*sc) && (ml as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    SymExpr::BitXor(Box::new(nl), Box::new(nr))
                }
            }
        }
        SymExpr::BitShl(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            match &nr {
                SymExpr::Const(0) => nl,
                SymExpr::Const(sh) if (1..63).contains(sh) => {
                    SymExpr::mul(nl, SymExpr::Const(1i64 << *sh))
                }
                SymExpr::Const(sh) if *sh >= 63 => SymExpr::Const(0),
                _ => {
                    if nl == SymExpr::Const(0) {
                        SymExpr::Const(0)
                    } else {
                        SymExpr::BitShl(Box::new(nl), Box::new(nr))
                    }
                }
            }
        }
        SymExpr::BitShr(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            match &nr {
                SymExpr::Const(0) => nl,
                SymExpr::Const(sh) if (1..63).contains(sh) => {
                    SymExpr::FloorDiv(Box::new(nl), 1i64 << *sh)
                }
                SymExpr::Const(sh) if *sh >= 63 => SymExpr::Const(0),
                _ => {
                    if nl == SymExpr::Const(0) {
                        SymExpr::Const(0)
                    } else {
                        SymExpr::BitShr(Box::new(nl), Box::new(nr))
                    }
                }
            }
        }
        SymExpr::TruncBits { expr: inner, bits } => {
            let mut ni = normalize_sym(inner, ssa_sym, ssa_bool, depth + 1);
            if *bits >= 1 {
                let (stripped, changed) = strip_same_width_ring_mods(&ni, *bits);
                if changed {
                    ni = normalize_sym(&stripped, ssa_sym, ssa_bool, depth + 1);
                }
            }
            if (1..=62).contains(bits) {
                if let Some(ub) = provable_nonneg_upper_bound(&ni) {
                    if ub <= (1i128 << *bits) - 1 {
                        return ni;
                    }
                }
            }
            SymExpr::trunc_bits(ni, *bits)
        }
        SymExpr::ZeroExt { expr: inner, bits } => {
            let mut ni = normalize_sym(inner, ssa_sym, ssa_bool, depth + 1);
            if *bits >= 1 {
                let (stripped, changed) = strip_same_width_ring_mods(&ni, *bits);
                if changed {
                    ni = normalize_sym(&stripped, ssa_sym, ssa_bool, depth + 1);
                }
            }
            if (1..=62).contains(bits) {
                if let Some(ub) = provable_nonneg_upper_bound(&ni) {
                    if ub <= (1i128 << *bits) - 1 {
                        return ni;
                    }
                }
            }
            SymExpr::zero_ext(ni, *bits)
        }
        SymExpr::SignExt { expr: inner, bits } => {
            let mut ni = normalize_sym(inner, ssa_sym, ssa_bool, depth + 1);
            if *bits >= 1 {
                let (stripped, changed) = strip_same_width_ring_mods(&ni, *bits);
                if changed {
                    ni = normalize_sym(&stripped, ssa_sym, ssa_bool, depth + 1);
                }
            }
            if (1..=62).contains(bits) {
                if let Some(ub) = provable_nonneg_upper_bound(&ni) {
                    if ub <= (1i128 << (*bits - 1)) - 1 {
                        return ni;
                    }
                }
            }
            SymExpr::sign_ext(ni, *bits)
        }
        SymExpr::UninterpretedLoad {
            tensor,
            index,
            bits,
            signed,
        } => SymExpr::UninterpretedLoad {
            tensor: tensor.clone(),
            bits: *bits,
            signed: *signed,
            index: Box::new(normalize_sym(index, ssa_sym, ssa_bool, depth + 1)),
        },
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let nc = normalize_bool(cond, ssa_sym, ssa_bool, depth + 1);
            match nc {
                BoolExpr::Lit(true) => normalize_sym(then_val, ssa_sym, ssa_bool, depth + 1),
                BoolExpr::Lit(false) => normalize_sym(else_val, ssa_sym, ssa_bool, depth + 1),
                other => {
                    let nt = normalize_sym(then_val, ssa_sym, ssa_bool, depth + 1);
                    let ne = normalize_sym(else_val, ssa_sym, ssa_bool, depth + 1);
                    if nt == ne && other.first_unknown().is_none() {
                        nt
                    } else {
                        if let BoolExpr::Cmp { op, lhs, rhs } = &other {
                            if rhs.as_ref() == &SymExpr::Const(1) {
                                if *op == CmpOp::Eq {
                                    if let SymExpr::SymDiv(num_d, den_d) = &ne {
                                        if num_d.as_ref() == &nt && den_d == lhs {
                                            return ne;
                                        }
                                    }
                                } else if *op == CmpOp::Ne {
                                    if let SymExpr::SymDiv(num_d, den_d) = &nt {
                                        if num_d.as_ref() == &ne && den_d == lhs {
                                            return nt;
                                        }
                                    }
                                }
                            }
                        }
                        SymExpr::Ite {
                            cond: Box::new(other),
                            then_val: Box::new(nt),
                            else_val: Box::new(ne),
                        }
                    }
                }
            }
        }
        SymExpr::UnknownVal(reason) => SymExpr::UnknownVal(reason.clone()),
    }
}

fn normalize_bool(
    bexpr: &BoolExpr,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    depth: usize,
) -> BoolExpr {
    if depth > 64 {
        return bexpr.clone();
    }
    match bexpr {
        BoolExpr::Lit(b) => BoolExpr::Lit(*b),
        BoolExpr::Var(name) => {
            if let Some(bound) = ssa_bool.get(name) {
                if bound != bexpr {
                    return normalize_bool(bound, ssa_sym, ssa_bool, depth + 1);
                }
            }
            if let Some(sym_bound) = ssa_sym.get(name) {
                let ns = normalize_sym(sym_bound, ssa_sym, ssa_bool, depth + 1);
                return BoolExpr::Cmp {
                    op: CmpOp::Ne,
                    lhs: Box::new(ns),
                    rhs: Box::new(SymExpr::Const(0)),
                };
            }
            BoolExpr::Var(name.clone())
        }
        BoolExpr::Cmp { op, lhs, rhs } => {
            let nl = normalize_sym(lhs, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(rhs, ssa_sym, ssa_bool, depth + 1);
            if *op == CmpOp::Lt && nr == SymExpr::Const(0) && is_provably_nonneg_sym(&nl) {
                return BoolExpr::Lit(false);
            }
            if let (SymExpr::Const(a), SymExpr::Const(b)) = (&nl, &nr) {
                let res = match op {
                    CmpOp::Eq => a == b,
                    CmpOp::Ne => a != b,
                    CmpOp::Lt => a < b,
                    CmpOp::Le => a <= b,
                    CmpOp::Gt => a > b,
                    CmpOp::Ge => a >= b,
                };
                return BoolExpr::Lit(res);
            }
            BoolExpr::Cmp {
                op: *op,
                lhs: Box::new(nl),
                rhs: Box::new(nr),
            }
        }
        BoolExpr::FpCmp {
            op,
            unordered_true,
            lhs,
            rhs,
        } => BoolExpr::FpCmp {
            op: *op,
            unordered_true: *unordered_true,
            lhs: lhs.clone(),
            rhs: rhs.clone(),
        },
        BoolExpr::And(l, r) => BoolExpr::and(
            normalize_bool(l, ssa_sym, ssa_bool, depth + 1),
            normalize_bool(r, ssa_sym, ssa_bool, depth + 1),
        ),
        BoolExpr::Or(l, r) => BoolExpr::or(
            normalize_bool(l, ssa_sym, ssa_bool, depth + 1),
            normalize_bool(r, ssa_sym, ssa_bool, depth + 1),
        ),
        BoolExpr::Not(a) => BoolExpr::not(normalize_bool(a, ssa_sym, ssa_bool, depth + 1)),
        BoolExpr::Xor(l, r) => {
            let nl = normalize_bool(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_bool(r, ssa_sym, ssa_bool, depth + 1);
            BoolExpr::or(
                BoolExpr::and(nl.clone(), BoolExpr::not(nr.clone())),
                BoolExpr::and(BoolExpr::not(nl), nr),
            )
        }
        BoolExpr::UnknownPred(reason) => BoolExpr::UnknownPred(reason.clone()),
    }
}

fn normalize_val(
    val: &ValueExpr,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    ssa_val: &BTreeMap<String, ValueExpr>,
    depth: usize,
) -> ValueExpr {
    if depth > 48 {
        return val.clone();
    }
    match val {
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => ValueExpr::Input {
            tensor: tensor.clone(),
            byte_offset: normalize_sym(byte_offset, ssa_sym, ssa_bool, 0),
        },
        ValueExpr::Var(reg) => {
            if let Some(bound) = ssa_val.get(reg) {
                if bound != val {
                    return normalize_val(bound, ssa_sym, ssa_bool, ssa_val, depth + 1);
                }
            }
            ValueExpr::Var(reg.clone())
        }
        ValueExpr::F32(_) | ValueExpr::Bits { .. } => val.clone(),
        ValueExpr::FromInt(se, bits, signed) => {
            ValueExpr::FromInt(normalize_sym(se, ssa_sym, ssa_bool, 0), *bits, *signed)
        }
        ValueExpr::Unary { op, arg } => ValueExpr::Unary {
            op: op.clone(),
            arg: Box::new(normalize_val(arg, ssa_sym, ssa_bool, ssa_val, depth + 1)),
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
            arg: Box::new(normalize_val(arg, ssa_sym, ssa_bool, ssa_val, depth + 1)),
        },
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => ValueExpr::Binary {
            op: op.clone(),
            lhs: Box::new(normalize_val(lhs, ssa_sym, ssa_bool, ssa_val, depth + 1)),
            rhs: Box::new(normalize_val(rhs, ssa_sym, ssa_bool, ssa_val, depth + 1)),
            commutative: *commutative,
        },
        ValueExpr::Select {
            cond,
            cond_bool,
            then_val,
            else_val,
        } => {
            let resolved_cb = match cond_bool {
                Some(cb) => Some(Box::new(normalize_bool_with_val(
                    cb,
                    ssa_sym,
                    ssa_bool,
                    ssa_val,
                    depth + 1,
                ))),
                None => ssa_bool.get(cond).map(|b| {
                    Box::new(normalize_bool_with_val(
                        b,
                        ssa_sym,
                        ssa_bool,
                        ssa_val,
                        depth + 1,
                    ))
                }),
            };
            let nt = normalize_val(then_val, ssa_sym, ssa_bool, ssa_val, depth + 1);
            let ne = normalize_val(else_val, ssa_sym, ssa_bool, ssa_val, depth + 1);
            match resolved_cb.as_deref() {
                Some(BoolExpr::Lit(true)) => nt,
                Some(BoolExpr::Lit(false)) => ne,
                _ => ValueExpr::Select {
                    cond: cond.clone(),
                    cond_bool: resolved_cb,
                    then_val: Box::new(nt),
                    else_val: Box::new(ne),
                },
            }
        }
    }
}

fn normalize_bool_with_val(
    bexpr: &BoolExpr,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    ssa_val: &BTreeMap<String, ValueExpr>,
    depth: usize,
) -> BoolExpr {
    if depth > 48 {
        return bexpr.clone();
    }
    let nb = normalize_bool(bexpr, ssa_sym, ssa_bool, 0);
    rewrite_fpcmp_vals(&nb, ssa_sym, ssa_bool, ssa_val, depth)
}

fn rewrite_fpcmp_vals(
    bexpr: &BoolExpr,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    ssa_val: &BTreeMap<String, ValueExpr>,
    depth: usize,
) -> BoolExpr {
    match bexpr {
        BoolExpr::FpCmp {
            op,
            unordered_true,
            lhs,
            rhs,
        } => BoolExpr::FpCmp {
            op: *op,
            unordered_true: *unordered_true,
            lhs: Box::new(normalize_val(lhs, ssa_sym, ssa_bool, ssa_val, depth + 1)),
            rhs: Box::new(normalize_val(rhs, ssa_sym, ssa_bool, ssa_val, depth + 1)),
        },
        BoolExpr::And(l, r) => BoolExpr::and(
            rewrite_fpcmp_vals(l, ssa_sym, ssa_bool, ssa_val, depth),
            rewrite_fpcmp_vals(r, ssa_sym, ssa_bool, ssa_val, depth),
        ),
        BoolExpr::Or(l, r) => BoolExpr::or(
            rewrite_fpcmp_vals(l, ssa_sym, ssa_bool, ssa_val, depth),
            rewrite_fpcmp_vals(r, ssa_sym, ssa_bool, ssa_val, depth),
        ),
        BoolExpr::Not(a) => BoolExpr::not(rewrite_fpcmp_vals(a, ssa_sym, ssa_bool, ssa_val, depth)),
        BoolExpr::Xor(l, r) => BoolExpr::Xor(
            Box::new(rewrite_fpcmp_vals(l, ssa_sym, ssa_bool, ssa_val, depth)),
            Box::new(rewrite_fpcmp_vals(r, ssa_sym, ssa_bool, ssa_val, depth)),
        ),
        other => other.clone(),
    }
}

fn loop_stay_condition(
    lp: &NaturalLoop,
    prog: &CfgProgram,
    sym: &BTreeMap<String, SymExpr>,
    predicates: &BTreeMap<String, BoolExpr>,
) -> Option<(BoolExpr, bool)> {
    let [latch] = lp.latches.as_slice() else {
        return None;
    };
    let mut exits = lp.body_blocks.iter().filter(|&&bb| {
        prog.blocks[bb]
            .term
            .successors()
            .iter()
            .any(|dst| !lp.body_blocks.contains(dst))
    });
    let &bb = exits.next()?;
    if exits.next().is_some() || (bb != *latch && bb != lp.header) {
        return None;
    }
    let Terminator::Branch {
        cond_reg,
        cond_expr,
        then_bb,
        else_bb,
    } = &prog.blocks[bb].term
    else {
        return None;
    };
    let raw = cond_reg
        .as_ref()
        .map_or_else(|| cond_expr.clone(), |r| BoolExpr::Var(r.clone()));
    let cond = normalize_bool(&raw, sym, predicates, 0);
    match (
        lp.body_blocks.contains(then_bb),
        lp.body_blocks.contains(else_bb),
    ) {
        (true, false) => Some((cond, bb == *latch)),
        (false, true) => Some((BoolExpr::not(cond), bb == *latch)),
        _ => None,
    }
}

fn closed_linear_phi(
    back: &SymExpr,
    initial: &SymExpr,
    name: &str,
    iv: &str,
    forbidden: &BTreeSet<String>,
) -> Option<SymExpr> {
    let (update, cast) = match back {
        SymExpr::TruncBits { expr, bits } | SymExpr::ZeroExt { expr, bits } => {
            (expr.as_ref(), Some((*bits, false)))
        }
        SymExpr::SignExt { expr, bits } => (expr.as_ref(), Some((*bits, true))),
        _ => (back, None),
    };
    let (coefficient, stride) = extract_linear_iv_coeff_and_rest(update, name)?;
    let mut vars = BTreeSet::new();
    collect_sym_vars(&stride, &mut vars);
    if coefficient != 1 || !vars.is_disjoint(forbidden) || stride.first_unknown().is_some() {
        return None;
    }
    let closed = SymExpr::add(initial.clone(), SymExpr::mul(SymExpr::v(iv), stride));
    let Some((bits, signed)) = cast else {
        return Some(closed);
    };
    let wrap = if signed {
        SymExpr::sign_ext
    } else {
        SymExpr::trunc_bits
    };
    let wrapped = wrap(closed, bits);
    if wrap(initial.clone(), bits) == *initial {
        Some(wrapped)
    } else {
        Some(SymExpr::Ite {
            cond: Box::new(BoolExpr::cmp(CmpOp::Eq, SymExpr::v(iv), SymExpr::Const(0))),
            then_val: Box::new(initial.clone()),
            else_val: Box::new(wrapped),
        })
    }
}

fn try_build_halving_sequence(
    init_e: &SymExpr,
    back_e: &SymExpr,
    phi_var: &str,
    iv_name: &str,
) -> Option<(SymExpr, i64)> {
    let mut cur = eval_const_sym(init_e)?;
    if cur <= 0 {
        return None;
    }
    let mut seq = Vec::new();
    while cur > 0 {
        seq.push(cur);
        let next = eval_const_sym(&subst_sym(back_e, phi_var, &SymExpr::Const(cur)))?;
        if next != cur / 2 {
            return None;
        }
        cur = next;
    }
    if eval_const_sym(&subst_sym(back_e, phi_var, &SymExpr::Const(0)))? != 0 {
        return None;
    }
    let count = seq.len() as i64;
    let mut acc = SymExpr::Const(0);
    for idx in (0..seq.len()).rev() {
        acc = SymExpr::Ite {
            cond: Box::new(BoolExpr::Cmp {
                op: CmpOp::Eq,
                lhs: Box::new(SymExpr::Var(iv_name.to_string())),
                rhs: Box::new(SymExpr::Const(idx as i64)),
            }),
            then_val: Box::new(SymExpr::Const(seq[idx])),
            else_val: Box::new(acc),
        };
    }
    Some((acc, count))
}

fn solve_header_phis_for_loop(
    lp: &NaturalLoop,
    prog: &CfgProgram,
    dom: &DominatorTree,
    ssa_sym: &mut BTreeMap<String, SymExpr>,
    ssa_bool: &mut BTreeMap<String, BoolExpr>,
    ssa_ptr: &mut BTreeMap<String, PtrInfo>,
    ring_mod_out: &mut i64,
    concrete_trip_override: &mut Option<i64>,
) {
    let header_bb = &prog.blocks[lp.header];
    if header_bb.phis.is_empty() {
        return;
    }

    let mut probe_sym = ssa_sym.clone();
    let mut probe_bool = ssa_bool.clone();
    let mut forbidden = BTreeSet::from([lp.iv_name.clone()]);
    for &bb in &lp.body_blocks {
        for phi in &prog.blocks[bb].phis {
            forbidden.insert(phi.dst.clone());
            probe_sym.insert(phi.dst.clone(), SymExpr::v(&phi.dst));
        }
        forbidden.extend(
            prog.blocks[bb]
                .insts
                .iter()
                .filter_map(CfgInst::def_reg)
                .map(str::to_owned),
        );
    }
    for &bb in &dom.rpo {
        if !lp.body_blocks.contains(&bb) {
            continue;
        }
        for inst in &prog.blocks[bb].insts {
            match inst {
                CfgInst::AssignSym { dst, expr, .. } => {
                    let ne = normalize_sym(expr, &probe_sym, &probe_bool, 0);
                    probe_sym.insert(dst.clone(), ne);
                }
                CfgInst::AssignBool { dst, expr, .. } => {
                    let nb = normalize_bool(expr, &probe_sym, &probe_bool, 0);
                    probe_bool.insert(dst.clone(), nb);
                }
                CfgInst::AssignPtr { dst, ptr, .. } => {
                    let noff = normalize_sym(&ptr.byte_offset, &probe_sym, &probe_bool, 0);
                    probe_sym.insert(dst.clone(), noff);
                }
                CfgInst::OpaqueCompute {
                    dst: Some(d),
                    mnemonic,
                    ..
                } => {
                    let tag = format!("Opaque compute '{}' defining '{}'", mnemonic, d);
                    probe_sym.insert(d.clone(), SymExpr::UnknownVal(tag.clone()));
                    probe_bool.insert(d.clone(), BoolExpr::UnknownPred(tag));
                }
                _ => {}
            }
        }
    }

    let stay = loop_stay_condition(lp, prog, &probe_sym, &probe_bool);
    let mut rings = BTreeMap::new();
    let mut unresolved = Vec::new();
    for phi in &header_bb.phis {
        let unknown = || SymExpr::UnknownVal(format!("Unresolved loop recurrence for {}", phi.dst));
        let incoming = |inside: bool| {
            let mut regs = phi
                .incoming
                .iter()
                .filter(|(pred, _)| dom.reachable[*pred] && lp.body_blocks.contains(pred) == inside)
                .map(|(_, r)| r.as_str());
            let first = regs.next()?;
            regs.all(|r| r == first).then_some(first)
        };
        let (Some(init_reg), Some(back_reg)) = (incoming(false), incoming(true)) else {
            ssa_sym.insert(phi.dst.clone(), unknown());
            continue;
        };
        let resolve = |reg: &str,
                       sym: &BTreeMap<String, SymExpr>,
                       predicates: &BTreeMap<String, BoolExpr>| {
            reg.parse::<i64>().map_or_else(
                |_| normalize_sym(&SymExpr::v(reg), sym, predicates, 0),
                SymExpr::Const,
            )
        };
        let ptr = ssa_ptr.get(init_reg).cloned();
        let initial = ptr.as_ref().map_or_else(
            || resolve(init_reg, ssa_sym, ssa_bool),
            |p| p.byte_offset.clone(),
        );
        let back = resolve(back_reg, &probe_sym, &probe_bool);
        let closed = if back == initial || back == SymExpr::v(&phi.dst) {
            initial
        } else if let Some(closed) =
            closed_linear_phi(&back, &initial, &phi.dst, &lp.iv_name, &forbidden)
        {
            closed
        } else if let Some((sequence, steps)) =
            try_build_halving_sequence(&initial, &back, &phi.dst, &lp.iv_name)
        {
            if let Some((condition @ BoolExpr::Cmp { .. }, latch)) = &stay {
                let mut vars = BTreeSet::new();
                collect_bool_vars(condition, &mut vars);
                if vars.contains(&phi.dst) {
                    for step in 0..=steps {
                        let value = subst_sym(&sequence, &lp.iv_name, &SymExpr::Const(step));
                        match eval_const_bool(&subst_bool(condition, &phi.dst, &value)) {
                            Some(false) => {
                                *concrete_trip_override = Some(step + i64::from(*latch));
                                break;
                            }
                            Some(true) => {}
                            None => break,
                        }
                    }
                }
            }
            sequence
        } else if let Some(modulus) = ring_period(&initial, &back, &phi.dst) {
            *ring_mod_out = (*ring_mod_out).max(modulus);
            rings.insert(phi.dst.clone(), (initial.clone(), modulus));
            SymExpr::Mod(
                Box::new(SymExpr::add(initial, SymExpr::v(&lp.iv_name))),
                modulus,
            )
        } else if let Some(sel_rec) =
            try_build_selection_recurrence(&initial, &back, &phi.dst, &lp.iv_name, &forbidden)
        {
            sel_rec
        } else {
            unresolved.push((phi.dst.clone(), initial, back));
            unknown()
        };
        if let Some(mut p) = ptr {
            p.byte_offset = closed.clone();
            ssa_ptr.insert(phi.dst.clone(), p);
        }
        ssa_sym.insert(phi.dst.clone(), closed);
    }
    for (dst, initial, back) in unresolved {
        if !matches!(initial, SymExpr::Const(0 | 1)) || !matches!(back, SymExpr::Ite { .. }) {
            continue;
        }
        for (slot, (start, period)) in &rings {
            if (0..*period).all(|i| {
                (0..=1).all(|phase| {
                    let next = subst_sym(
                        &subst_sym(&back, slot, &SymExpr::Const(i)),
                        &dst,
                        &SymExpr::Const(phase),
                    );
                    eval_const_sym(&next) == Some(phase ^ i64::from(i + 1 == *period))
                })
            }) {
                let wraps = SymExpr::FloorDiv(
                    Box::new(SymExpr::add(start.clone(), SymExpr::v(&lp.iv_name))),
                    *period,
                );
                ssa_sym.insert(
                    dst.clone(),
                    SymExpr::Mod(Box::new(SymExpr::add(initial.clone(), wraps)), 2),
                );
                break;
            }
        }
    }
}

fn try_build_selection_recurrence(
    initial: &SymExpr,
    back: &SymExpr,
    phi_dst: &str,
    iv_name: &str,
    forbidden: &BTreeSet<String>,
) -> Option<SymExpr> {
    if initial.first_unknown().is_some() {
        return None;
    }
    let SymExpr::Ite {
        then_val, else_val, ..
    } = back
    else {
        return None;
    };
    let phi_v = SymExpr::v(phi_dst);
    let update = if else_val.as_ref() == &phi_v || else_val.as_ref() == initial {
        then_val.as_ref()
    } else if then_val.as_ref() == &phi_v || then_val.as_ref() == initial {
        else_val.as_ref()
    } else {
        return None;
    };
    if update.first_unknown().is_some() {
        return None;
    }
    let mut uvars = BTreeSet::new();
    kverify_ir::expr::collect_sym_vars(update, &mut uvars);
    if uvars.iter().any(|u| forbidden.contains(u) && u != iv_name) {
        return None;
    }
    let clean: String = phi_dst
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let b_var = SymExpr::Var(format!("__loop_sel_b_{clean}"));
    let k_var = SymExpr::Var(format!("__loop_sel_k_{clean}"));
    let iv_sym = SymExpr::v(iv_name);
    let iv_pos = SymExpr::Ite {
        cond: Box::new(BoolExpr::cmp(CmpOp::Le, iv_sym.clone(), SymExpr::Const(0))),
        then_val: Box::new(SymExpr::Const(1)),
        else_val: Box::new(iv_sym.clone()),
    };
    let k_bounded = SymExpr::SymMod(Box::new(k_var), Box::new(iv_pos));
    let sampled_update = subst_sym(update, iv_name, &k_bounded);
    let take_init = BoolExpr::or(
        BoolExpr::cmp(CmpOp::Le, iv_sym, SymExpr::Const(0)),
        BoolExpr::cmp(CmpOp::Eq, b_var, SymExpr::Const(0)),
    );
    Some(SymExpr::Ite {
        cond: Box::new(take_init),
        then_val: Box::new(initial.clone()),
        else_val: Box::new(sampled_update),
    })
}

fn ring_period(initial: &SymExpr, back: &SymExpr, name: &str) -> Option<i64> {
    let SymExpr::Ite { cond, .. } = back else {
        return None;
    };
    let BoolExpr::Cmp { rhs, .. } = cond.as_ref() else {
        return None;
    };
    let bound = eval_const_sym(rhs)?;
    let init = eval_const_sym(initial)?;
    [bound, bound.checked_add(1)?].into_iter().find(|&period| {
        (1..=256).contains(&period)
            && (0..period).contains(&init)
            && (0..period).all(|i| {
                eval_const_sym(&subst_sym(back, name, &SymExpr::Const(i))) == Some((i + 1) % period)
            })
    })
}

fn extract_linear_iv_coeff_and_rest(expr: &SymExpr, iv_name: &str) -> Option<(i64, SymExpr)> {
    match expr {
        SymExpr::Var(v) if v == iv_name => Some((1, SymExpr::Const(0))),
        SymExpr::Const(c) => Some((0, SymExpr::Const(*c))),
        SymExpr::Mul(l, r) => match (l.as_ref(), r.as_ref()) {
            (SymExpr::Var(v), SymExpr::Const(c)) if v == iv_name => Some((*c, SymExpr::Const(0))),
            (SymExpr::Const(c), SymExpr::Var(v)) if v == iv_name => Some((*c, SymExpr::Const(0))),
            _ => {
                let mut vars = BTreeSet::new();
                collect_sym_vars(expr, &mut vars);
                if !vars.contains(iv_name) {
                    Some((0, expr.clone()))
                } else {
                    None
                }
            }
        },
        SymExpr::Add(l, r) => {
            let (cl, rl) = extract_linear_iv_coeff_and_rest(l, iv_name)?;
            let (cr, rr) = extract_linear_iv_coeff_and_rest(r, iv_name)?;
            Some((cl.checked_add(cr)?, SymExpr::add(rl, rr)))
        }
        SymExpr::Sub(l, r) => {
            let (cl, rl) = extract_linear_iv_coeff_and_rest(l, iv_name)?;
            let (cr, rr) = extract_linear_iv_coeff_and_rest(r, iv_name)?;
            Some((cl.checked_sub(cr)?, SymExpr::sub(rl, rr)))
        }
        other => {
            let mut vars = BTreeSet::new();
            collect_sym_vars(other, &mut vars);
            if !vars.contains(iv_name) {
                Some((0, other.clone()))
            } else {
                None
            }
        }
    }
}

fn infer_trip_count_for_loop(
    lp: &NaturalLoop,
    prog: &CfgProgram,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    concrete_override: Option<i64>,
    entry: &BoolExpr,
    prove: &mut dyn FnMut(&str, &BoolExpr, &BoolExpr) -> bool,
) -> (SymExpr, SymExpr, i64) {
    if let Some(steps) = concrete_override {
        return (SymExpr::Const(0), SymExpr::Const(steps), 1);
    }
    if let (Some(lb), Some(ub), Some(st_e)) = (&lp.hint_lower, &lp.hint_upper, &lp.hint_step) {
        let nlb = normalize_sym(lb, ssa_sym, ssa_bool, 0);
        let nub = normalize_sym(ub, ssa_sym, ssa_bool, 0);
        let nst = normalize_sym(st_e, ssa_sym, ssa_bool, 0);
        let span = SymExpr::sub(nub, nlb.clone());
        match nst {
            SymExpr::Const(st) if st > 0 => {
                let trip = if st == 1 {
                    span
                } else {
                    SymExpr::CeilDiv(Box::new(span), st)
                };
                let trip = match trip.eval_const_i64() {
                    Some(n) => SymExpr::Const(n.max(0)),
                    None => SymExpr::Ite {
                        cond: Box::new(BoolExpr::cmp(CmpOp::Gt, trip.clone(), SymExpr::Const(0))),
                        then_val: Box::new(trip),
                        else_val: Box::new(SymExpr::Const(0)),
                    },
                };
                return (nlb, trip, st);
            }
            SymExpr::Const(_) => {}
            other => {
                let nonpositive = BoolExpr::cmp(CmpOp::Le, other.clone(), SymExpr::Const(0));
                if !prove(&lp.iv_name, entry, &nonpositive) {
                    return (
                        nlb,
                        SymExpr::UnknownVal("Unproved positive loop stride".into()),
                        1,
                    );
                }
                let span = SymExpr::Ite {
                    cond: Box::new(BoolExpr::cmp(CmpOp::Gt, span.clone(), SymExpr::Const(0))),
                    then_val: Box::new(span),
                    else_val: Box::new(SymExpr::Const(0)),
                };
                let adj = SymExpr::sub(SymExpr::add(span, other.clone()), SymExpr::Const(1));
                let trip = SymExpr::SymDiv(Box::new(adj), Box::new(other));
                return (nlb, trip, 1);
            }
        }
    }

    if let Some((BoolExpr::Cmp { op, lhs, rhs }, latch)) =
        loop_stay_condition(lp, prog, ssa_sym, ssa_bool)
    {
        if let Some((trip, stride)) =
            checked_affine_trip(&lp.iv_name, *lhs, *rhs, op, latch, entry, prove)
        {
            return (SymExpr::Const(0), trip, stride);
        }
    }
    (
        SymExpr::Const(0),
        SymExpr::UnknownVal(format!("Unresolved loop trip count for {}", lp.iv_name)),
        1,
    )
}

fn affine_candidate(expr: &SymExpr, iv: &str) -> SymExpr {
    let mut vars = BTreeSet::new();
    collect_sym_vars(expr, &mut vars);
    if !vars.contains(iv) {
        return expr.clone();
    }
    let lift = |v| affine_candidate(v, iv);
    match expr {
        SymExpr::SignExt { expr, .. }
        | SymExpr::TruncBits { expr, .. }
        | SymExpr::ZeroExt { expr, .. } => lift(expr),
        SymExpr::Add(a, b) => SymExpr::add(lift(a), lift(b)),
        SymExpr::Sub(a, b) => SymExpr::sub(lift(a), lift(b)),
        SymExpr::Mul(a, b) => SymExpr::mul(lift(a), lift(b)),
        SymExpr::Ite { cond, else_val, .. }
            if **cond == BoolExpr::cmp(CmpOp::Eq, SymExpr::v(iv), SymExpr::Const(0)) =>
        {
            lift(else_val)
        }
        _ => expr.clone(),
    }
}

fn checked_affine_trip(
    iv: &str,
    lhs: SymExpr,
    rhs: SymExpr,
    op: CmpOp,
    latch: bool,
    entry: &BoolExpr,
    prove: &mut dyn FnMut(&str, &BoolExpr, &BoolExpr) -> bool,
) -> Option<(SymExpr, i64)> {
    let left = affine_candidate(&lhs, iv);
    let right = affine_candidate(&rhs, iv);
    let (lc, lr) = extract_linear_iv_coeff_and_rest(&left, iv)?;
    let (rc, rr) = extract_linear_iv_coeff_and_rest(&right, iv)?;
    let delta = lc.checked_sub(rc)?;
    if delta == 0 {
        return None;
    }
    let stride = delta.checked_abs()?;
    let (mut distance, cmp) = if delta > 0 {
        (SymExpr::sub(rr, lr), op)
    } else {
        (SymExpr::sub(lr, rr), op.flip())
    };
    if distance.first_unknown().is_some() {
        return None;
    }
    let zero = SymExpr::Const(0);
    let mut invalid = BoolExpr::Lit(false);
    match cmp {
        CmpOp::Ne => {
            invalid = BoolExpr::cmp(CmpOp::Lt, distance.clone(), zero.clone());
            if stride > 1 {
                invalid = BoolExpr::or(
                    invalid,
                    BoolExpr::cmp(
                        CmpOp::Ne,
                        SymExpr::Mod(Box::new(distance.clone()), stride),
                        zero.clone(),
                    ),
                );
            }
        }
        CmpOp::Lt => {}
        CmpOp::Le => distance = SymExpr::add(distance, SymExpr::Const(1)),
        _ => return None,
    }
    let quotient = if stride == 1 {
        distance
    } else {
        SymExpr::CeilDiv(Box::new(distance), stride)
    };
    let last = if cmp == CmpOp::Ne {
        quotient
    } else {
        SymExpr::Ite {
            cond: Box::new(BoolExpr::cmp(CmpOp::Lt, quotient.clone(), zero.clone())),
            then_val: Box::new(zero.clone()),
            else_val: Box::new(quotient),
        }
    };
    let changed = |a, b| {
        if a == b {
            BoolExpr::Lit(false)
        } else {
            BoolExpr::cmp(CmpOp::Ne, a, b)
        }
    };
    let casts = BoolExpr::or(changed(lhs, left), changed(rhs, right));
    let domain = BoolExpr::and(
        BoolExpr::cmp(CmpOp::Ge, SymExpr::v(iv), zero),
        BoolExpr::cmp(CmpOp::Le, SymExpr::v(iv), last.clone()),
    );
    invalid = BoolExpr::or(invalid, BoolExpr::and(domain, casts));
    if invalid != BoolExpr::Lit(false) && !prove(iv, entry, &invalid) {
        return None;
    }
    Some((SymExpr::add(last, SymExpr::Const(i64::from(latch))), stride))
}

fn detect_expr_stage_modulus(expr: &SymExpr, iv_name: &str, max_mod: &mut i64) {
    match expr {
        SymExpr::Mod(num, den) => {
            let mut vars = BTreeSet::new();
            collect_sym_vars(num, &mut vars);
            if vars.contains(iv_name) && *den > *max_mod {
                *max_mod = *den;
            }
            detect_expr_stage_modulus(num, iv_name, max_mod);
        }
        SymExpr::Add(l, r)
        | SymExpr::Sub(l, r)
        | SymExpr::Mul(l, r)
        | SymExpr::SignedDiv(l, r)
        | SymExpr::SignedRem(l, r)
        | SymExpr::SymDiv(l, r)
        | SymExpr::SymMod(l, r)
        | SymExpr::BitAnd(l, r)
        | SymExpr::BitOr(l, r)
        | SymExpr::BitXor(l, r)
        | SymExpr::BitShl(l, r)
        | SymExpr::BitShr(l, r) => {
            detect_expr_stage_modulus(l, iv_name, max_mod);
            detect_expr_stage_modulus(r, iv_name, max_mod);
        }
        SymExpr::FloorDiv(n, _) | SymExpr::CeilDiv(n, _) | SymExpr::AlignUp(n, _) => {
            detect_expr_stage_modulus(n, iv_name, max_mod);
        }
        SymExpr::TruncBits { expr: inner, .. }
        | SymExpr::SignExt { expr: inner, .. }
        | SymExpr::ZeroExt { expr: inner, .. } => {
            detect_expr_stage_modulus(inner, iv_name, max_mod);
        }
        SymExpr::UninterpretedLoad { index, .. } => {
            detect_expr_stage_modulus(index, iv_name, max_mod);
        }
        SymExpr::Ite {
            then_val, else_val, ..
        } => {
            detect_expr_stage_modulus(then_val, iv_name, max_mod);
            detect_expr_stage_modulus(else_val, iv_name, max_mod);
        }
        SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_) => {}
    }
}

fn compute_block_guards(
    prog: &CfgProgram,
    dom: &DominatorTree,
    pdom: &PostDominatorTree,
    loops: &LoopForest,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
) -> BTreeMap<BlockId, BoolExpr> {
    let mut guards: BTreeMap<BlockId, BoolExpr> = BTreeMap::new();
    guards.insert(prog.entry, BoolExpr::Lit(true));

    for &bb in &dom.rpo {
        if bb == prog.entry {
            continue;
        }
        if let Some(idom_bb) = dom.idom[bb] {
            if idom_bb != bb && pdom.post_dominates(bb, idom_bb) {
                let g_dom = map_guard_or_true(&guards, idom_bb);
                guards.insert(bb, g_dom);
                continue;
            }
        }

        let mut disj: Option<BoolExpr> = None;
        for &pred in &prog.blocks[bb].preds {
            if !dom.reachable[pred] || loops.is_back_edge(pred, bb) {
                continue;
            }
            let pred_loops = loops.block_loops.get(&pred);
            let bb_loops = loops.block_loops.get(&bb);
            let is_loop_exit = match (pred_loops, bb_loops) {
                (Some(pl), Some(bl)) => pl.len() > bl.len(),
                (Some(pl), None) => !pl.is_empty(),
                _ => false,
            };

            let pred_g = map_guard_or_true(&guards, pred);
            let edge_c = if is_loop_exit {
                BoolExpr::Lit(true)
            } else {
                match &prog.blocks[pred].term {
                    Terminator::Jump(_) | Terminator::Return => BoolExpr::Lit(true),
                    Terminator::Branch {
                        cond_reg,
                        cond_expr,
                        then_bb,
                        else_bb,
                    } => {
                        if then_bb == else_bb {
                            BoolExpr::Lit(true)
                        } else {
                            let raw_c = match cond_reg {
                                Some(r) => BoolExpr::Var(r.clone()),
                                None => cond_expr.clone(),
                            };
                            let nc = normalize_bool(&raw_c, ssa_sym, ssa_bool, 0);
                            if *then_bb == bb {
                                nc
                            } else {
                                BoolExpr::not(nc)
                            }
                        }
                    }
                }
            };
            let path_g = BoolExpr::and(pred_g, edge_c);
            disj = Some(match disj {
                None => path_g,
                Some(acc) => BoolExpr::or(acc, path_g),
            });
        }
        let final_g = match disj {
            Some(g) => g,
            None => BoolExpr::Lit(true),
        };
        guards.insert(bb, final_g);
    }

    guards
}

fn close_exited_ivs_on_edge(
    mut expr: SymExpr,
    pred_bb: BlockId,
    dst_bb: BlockId,
    loop_forest: &LoopForest,
    known_trips: Option<&[SymExpr]>,
) -> SymExpr {
    if let Some(trips) = known_trips {
        for (lp_idx, lp) in loop_forest.loops.iter().enumerate().rev() {
            if lp.body_blocks.contains(&pred_bb) && !lp.body_blocks.contains(&dst_bb) {
                let exit_val = lp.exit_index(&trips[lp_idx]);
                expr = subst_sym(&expr, &lp.iv_name, &exit_val);
            }
        }
    }
    expr
}

fn close_inactive_loop_ivs_sym(
    mut expr: SymExpr,
    active_loops: &[usize],
    loop_forest: &LoopForest,
    trips: &[SymExpr],
) -> SymExpr {
    for (lp_idx, lp) in loop_forest.loops.iter().enumerate().rev() {
        if !active_loops.contains(&lp_idx) {
            let exit_val = lp.exit_index(&trips[lp_idx]);
            expr = subst_sym(&expr, &lp.iv_name, &exit_val);
        }
    }
    expr
}

fn close_inactive_loop_ivs_bool(
    mut bexpr: BoolExpr,
    active_loops: &[usize],
    loop_forest: &LoopForest,
    trips: &[SymExpr],
) -> BoolExpr {
    for (lp_idx, lp) in loop_forest.loops.iter().enumerate().rev() {
        if !active_loops.contains(&lp_idx) {
            let exit_val =
                kverify_ir::expr::subst_bool(&bexpr, &lp.iv_name, &lp.exit_index(&trips[lp_idx]));
            bexpr = exit_val;
        }
    }
    bexpr
}

fn compute_edge_reach_guard(
    prog: &CfgProgram,
    loops: &LoopForest,
    guards: &BTreeMap<BlockId, BoolExpr>,
    ssa_sym: &BTreeMap<String, SymExpr>,
    ssa_bool: &BTreeMap<String, BoolExpr>,
    pred: BlockId,
    bb: BlockId,
) -> (BoolExpr, bool) {
    let pred_loops = loops.block_loops.get(&pred);
    let bb_loops = loops.block_loops.get(&bb);
    let is_loop_exit = match (pred_loops, bb_loops) {
        (Some(pl), Some(bl)) => pl.len() > bl.len(),
        (Some(pl), None) => !pl.is_empty(),
        _ => false,
    };
    let pred_g = map_guard_or_true(guards, pred);
    let edge_c = if is_loop_exit {
        BoolExpr::Lit(true)
    } else {
        match &prog.blocks[pred].term {
            Terminator::Jump(_) | Terminator::Return => BoolExpr::Lit(true),
            Terminator::Branch {
                cond_reg,
                cond_expr,
                then_bb,
                else_bb,
            } => {
                if then_bb == else_bb {
                    BoolExpr::Lit(true)
                } else {
                    let raw_c = match cond_reg {
                        Some(r) => BoolExpr::Var(r.clone()),
                        None => cond_expr.clone(),
                    };
                    let nc = normalize_bool(&raw_c, ssa_sym, ssa_bool, 0);
                    if *then_bb == bb {
                        nc
                    } else {
                        BoolExpr::not(nc)
                    }
                }
            }
        }
    };
    (BoolExpr::and(pred_g, edge_c), is_loop_exit)
}

fn run_symbolic_rpo_pass(
    sliced_prog: &CfgProgram,
    dom: &DominatorTree,
    pdom: &PostDominatorTree,
    loop_forest: &LoopForest,
    known_trips: Option<&[SymExpr]>,
) -> (
    BTreeMap<String, SymExpr>,
    BTreeMap<String, BoolExpr>,
    BTreeMap<String, PtrInfo>,
    BTreeMap<String, ValueExpr>,
    Vec<i64>,
    Vec<Option<i64>>,
) {
    let mut ssa_sym: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut ssa_bool: BTreeMap<String, BoolExpr> = BTreeMap::new();
    let mut ssa_ptr: BTreeMap<String, PtrInfo> = BTreeMap::new();
    let mut ssa_val: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut rpo_guards: BTreeMap<BlockId, BoolExpr> = BTreeMap::new();
    rpo_guards.insert(sliced_prog.entry, BoolExpr::Lit(true));
    let mut loop_stage_mods: Vec<i64> = vec![1; loop_forest.loops.len()];
    let mut loop_trip_overrides: Vec<Option<i64>> = vec![None; loop_forest.loops.len()];
    let mut solved_headers: BTreeSet<BlockId> = BTreeSet::new();

    for &bb in &dom.rpo {
        if bb != sliced_prog.entry {
            let mut post_dom_copied = false;
            if let Some(idom_bb) = dom.idom[bb] {
                if idom_bb != bb && pdom.post_dominates(bb, idom_bb) {
                    let g_dom = map_guard_or_true(&rpo_guards, idom_bb);
                    rpo_guards.insert(bb, g_dom);
                    post_dom_copied = true;
                }
            }
            if !post_dom_copied {
                let mut disj: Option<BoolExpr> = None;
                for &pred in &sliced_prog.blocks[bb].preds {
                    if !dom.reachable[pred] || loop_forest.is_back_edge(pred, bb) {
                        continue;
                    }
                    let (path_g, _) = compute_edge_reach_guard(
                        sliced_prog,
                        loop_forest,
                        &rpo_guards,
                        &ssa_sym,
                        &ssa_bool,
                        pred,
                        bb,
                    );
                    disj = Some(match disj {
                        None => path_g,
                        Some(acc) => BoolExpr::or(acc, path_g),
                    });
                }
                rpo_guards.insert(
                    bb,
                    match disj {
                        Some(g) => g,
                        None => BoolExpr::Lit(true),
                    },
                );
            }
        }

        for (lp_idx, lp) in loop_forest.loops.iter().enumerate() {
            if lp.header == bb && solved_headers.insert(bb) {
                solve_header_phis_for_loop(
                    lp,
                    sliced_prog,
                    dom,
                    &mut ssa_sym,
                    &mut ssa_bool,
                    &mut ssa_ptr,
                    &mut loop_stage_mods[lp_idx],
                    &mut loop_trip_overrides[lp_idx],
                );
            }
        }

        if !solved_headers.contains(&bb) {
            for phi in &sliced_prog.blocks[bb].phis {
                if phi.incoming.is_empty() {
                    continue;
                }
                let mut cond_arms: Vec<(BoolExpr, SymExpr)> = Vec::new();
                let mut fallback_arms: Vec<(BoolExpr, SymExpr)> = Vec::new();
                let mut val_cond_arms: Vec<(BoolExpr, ValueExpr)> = Vec::new();
                let mut val_fallback_arms: Vec<(BoolExpr, ValueExpr)> = Vec::new();
                let any_val_incoming = phi.incoming.iter().any(|(_, r)| ssa_val.contains_key(r));
                for &(pred_bb, ref inc_r) in &phi.incoming {
                    if !dom.reachable[pred_bb] {
                        continue;
                    }
                    let (edge_g, is_exit) = compute_edge_reach_guard(
                        sliced_prog,
                        loop_forest,
                        &rpo_guards,
                        &ssa_sym,
                        &ssa_bool,
                        pred_bb,
                        bb,
                    );
                    if edge_g == BoolExpr::Lit(false) {
                        continue;
                    }
                    let raw_e = normalize_sym(&SymExpr::Var(inc_r.clone()), &ssa_sym, &ssa_bool, 0);
                    let closed_e =
                        close_exited_ivs_on_edge(raw_e, pred_bb, bb, loop_forest, known_trips);
                    let ne = normalize_sym(&closed_e, &ssa_sym, &ssa_bool, 0);
                    if is_exit || edge_g == BoolExpr::Lit(true) {
                        fallback_arms.push((edge_g.clone(), ne));
                    } else {
                        cond_arms.push((edge_g.clone(), ne));
                    }
                    if any_val_incoming {
                        let raw_v = normalize_val(
                            &ValueExpr::Var(inc_r.clone()),
                            &ssa_sym,
                            &ssa_bool,
                            &ssa_val,
                            0,
                        );
                        let closed_v = close_exited_ivs_on_edge_val(
                            raw_v,
                            pred_bb,
                            bb,
                            loop_forest,
                            known_trips,
                        );
                        let nv = normalize_val(&closed_v, &ssa_sym, &ssa_bool, &ssa_val, 0);
                        let eg_v =
                            normalize_bool_with_val(&edge_g, &ssa_sym, &ssa_bool, &ssa_val, 0);
                        if is_exit || eg_v == BoolExpr::Lit(true) {
                            val_fallback_arms.push((eg_v, nv));
                        } else {
                            val_cond_arms.push((eg_v, nv));
                        }
                    }
                }
                let mut arms = cond_arms;
                arms.extend(fallback_arms);
                if arms.is_empty() {
                    let (p0, ref r0) = phi.incoming[0];
                    let raw_e = normalize_sym(&SymExpr::Var(r0.clone()), &ssa_sym, &ssa_bool, 0);
                    let closed_e =
                        close_exited_ivs_on_edge(raw_e, p0, bb, loop_forest, known_trips);
                    let ne = normalize_sym(&closed_e, &ssa_sym, &ssa_bool, 0);
                    ssa_sym.insert(phi.dst.clone(), ne);
                } else if arms.iter().all(|(_, e)| *e == arms[0].1) {
                    ssa_sym.insert(phi.dst.clone(), arms[0].1.clone());
                } else {
                    let mut acc = arms[arms.len() - 1].1.clone();
                    for (eg, ev) in arms[..arms.len() - 1].iter().rev() {
                        acc = match eg {
                            BoolExpr::Lit(true) => ev.clone(),
                            BoolExpr::Lit(false) => acc,
                            cond => SymExpr::Ite {
                                cond: Box::new(cond.clone()),
                                then_val: Box::new(ev.clone()),
                                else_val: Box::new(acc),
                            },
                        };
                    }
                    ssa_sym.insert(phi.dst.clone(), acc);
                }
                if any_val_incoming {
                    let mut varms = val_cond_arms;
                    varms.extend(val_fallback_arms);
                    if !varms.is_empty() {
                        if varms.iter().all(|(_, v)| *v == varms[0].1) {
                            ssa_val.insert(phi.dst.clone(), varms[0].1.clone());
                        } else {
                            let mut vacc = varms[varms.len() - 1].1.clone();
                            for (eg, ev) in varms[..varms.len() - 1].iter().rev() {
                                vacc = match eg {
                                    BoolExpr::Lit(true) => ev.clone(),
                                    BoolExpr::Lit(false) => vacc,
                                    cond => ValueExpr::Select {
                                        cond: format!("phi_guard:{}", phi.dst),
                                        cond_bool: Some(Box::new(cond.clone())),
                                        then_val: Box::new(ev.clone()),
                                        else_val: Box::new(vacc),
                                    },
                                };
                            }
                            ssa_val.insert(phi.dst.clone(), vacc);
                        }
                    }
                }
            }
        }

        for inst in &sliced_prog.blocks[bb].insts {
            match inst {
                CfgInst::AssignSym { dst, expr, .. } => {
                    let ne = normalize_sym(expr, &ssa_sym, &ssa_bool, 0);
                    ssa_sym.insert(dst.clone(), ne);
                }
                CfgInst::AssignBool { dst, expr, .. } => {
                    let nb = normalize_bool(expr, &ssa_sym, &ssa_bool, 0);
                    ssa_bool.insert(dst.clone(), nb);
                }
                CfgInst::AssignPtr { dst, ptr, .. } => {
                    let noff = normalize_sym(&ptr.byte_offset, &ssa_sym, &ssa_bool, 0);
                    let nlen = ptr
                        .byte_len
                        .as_ref()
                        .map(|bl| normalize_sym(bl, &ssa_sym, &ssa_bool, 0));
                    ssa_ptr.insert(
                        dst.clone(),
                        PtrInfo {
                            space: ptr.space.clone(),
                            buffer: ptr.buffer.clone(),
                            byte_offset: noff.clone(),
                            byte_len: nlen,
                            elem_bytes: ptr.elem_bytes,
                        },
                    );
                    ssa_sym.insert(dst.clone(), noff);
                }
                CfgInst::AssignVal { dst, val, .. } => {
                    let nv = normalize_val(val, &ssa_sym, &ssa_bool, &ssa_val, 0);
                    ssa_val.insert(dst.clone(), nv);
                }
                CfgInst::OpaqueCompute {
                    dst: Some(d),
                    mnemonic,
                    ..
                } => {
                    let tag = format!("Opaque compute '{}' defining '{}'", mnemonic, d);
                    ssa_sym.insert(d.clone(), SymExpr::UnknownVal(tag.clone()));
                    ssa_bool.insert(d.clone(), BoolExpr::UnknownPred(tag));
                }
                _ => {}
            }
        }
    }

    (
        ssa_sym,
        ssa_bool,
        ssa_ptr,
        ssa_val,
        loop_stage_mods,
        loop_trip_overrides,
    )
}

fn close_exited_ivs_on_edge_val(
    mut val: ValueExpr,
    pred_bb: BlockId,
    dst_bb: BlockId,
    loop_forest: &LoopForest,
    known_trips: Option<&[SymExpr]>,
) -> ValueExpr {
    if let Some(trips) = known_trips {
        for (lp_idx, lp) in loop_forest.loops.iter().enumerate().rev() {
            if lp.body_blocks.contains(&pred_bb) && !lp.body_blocks.contains(&dst_bb) {
                let exit_val = lp.exit_index(&trips[lp_idx]);
                val = subst_val(&val, &lp.iv_name, &exit_val);
            }
        }
    }
    val
}

fn close_inactive_loop_ivs_val(
    mut val: ValueExpr,
    active_loops: &[usize],
    loop_forest: &LoopForest,
    trips: &[SymExpr],
) -> ValueExpr {
    for (lp_idx, lp) in loop_forest.loops.iter().enumerate().rev() {
        if !active_loops.contains(&lp_idx) {
            let exit_val = lp.exit_index(&trips[lp_idx]);
            val = subst_val(&val, &lp.iv_name, &exit_val);
        }
    }
    val
}

fn compute_dag_forward_reach(prog: &CfgProgram, loops: &LoopForest) -> Vec<Vec<bool>> {
    let n = prog.blocks.len();
    let mut reach = vec![vec![false; n]; n];
    for u in 0..n {
        let mut stack = vec![u];
        while let Some(cur) = stack.pop() {
            for &succ in &prog.blocks[cur].succs {
                if succ < n && !loops.is_back_edge(cur, succ) && !reach[u][succ] {
                    reach[u][succ] = true;
                    stack.push(succ);
                }
            }
        }
    }
    reach
}

struct PeerWaitSite {
    bb: BlockId,
    inst_idx: usize,
    active_loops: Vec<usize>,
    guard: BoolExpr,
}

fn compute_pre_peer_wait_guard(
    bb: BlockId,
    inst_idx: usize,
    active_loops: &[usize],
    peer_waits: &[PeerWaitSite],
    fwd_reach: &[Vec<bool>],
    loop_forest: &LoopForest,
    final_trips: &[SymExpr],
) -> BoolExpr {
    let mut acc = BoolExpr::Lit(true);
    for pw in peer_waits {
        let same_iter_before =
            (pw.bb == bb && pw.inst_idx < inst_idx) || (pw.bb != bb && fwd_reach[pw.bb][bb]);
        if same_iter_before {
            let exited_lp = pw
                .active_loops
                .iter()
                .copied()
                .find(|lp_i| !active_loops.contains(lp_i));
            if let Some(lp_prev) = exited_lp {
                let iv_prev = &loop_forest.loops[lp_prev].iv_name;
                let zero_trips =
                    BoolExpr::cmp(CmpOp::Le, final_trips[lp_prev].clone(), SymExpr::Const(0));
                let mut vars = BTreeSet::new();
                collect_bool_vars(&pw.guard, &mut vars);
                let clear = if vars.contains(iv_prev) {
                    BoolExpr::Lit(false)
                } else {
                    BoolExpr::not(pw.guard.clone())
                };
                acc = BoolExpr::and(acc, BoolExpr::or(zero_trips, clear));
            } else {
                acc = BoolExpr::and(acc, BoolExpr::not(pw.guard.clone()));
            }
        }
        for &lp_shared in active_loops {
            if pw.active_loops.contains(&lp_shared) {
                let iv_name = &loop_forest.loops[lp_shared].iv_name;
                let first_trip =
                    BoolExpr::cmp(CmpOp::Eq, SymExpr::Var(iv_name.clone()), SymExpr::Const(0));
                let mut vars = BTreeSet::new();
                collect_bool_vars(&pw.guard, &mut vars);
                let not_on_zero = if vars.contains(iv_name) {
                    BoolExpr::Lit(false)
                } else {
                    BoolExpr::not(pw.guard.clone())
                };
                acc = BoolExpr::and(acc, BoolExpr::or(first_trip, not_on_zero));
            }
        }
        if acc == BoolExpr::Lit(false) {
            break;
        }
    }
    close_inactive_loop_ivs_bool(acc, active_loops, loop_forest, final_trips)
}

pub fn version_global_reads(
    prog: &mut CfgProgram,
    contract: &kverify_core::contract::KernelContract,
    independent: &BTreeSet<usize>,
) {
    fn version(expr: &mut ValueExpr, epochs: &BTreeMap<String, usize>, site: usize) {
        match expr {
            ValueExpr::Input { tensor, .. } => {
                if let Some(&epoch) = epochs.get(tensor) {
                    let tag = if epoch == 0 {
                        "initial_read".to_string()
                    } else {
                        format!("modified_read_{epoch}_{site}")
                    };
                    *expr = expr.clone().unary(&tag);
                }
            }
            ValueExpr::Unary { arg, .. } | ValueExpr::Reduce { arg, .. } => {
                version(arg, epochs, site)
            }
            ValueExpr::Binary { lhs, rhs, .. }
            | ValueExpr::Select {
                then_val: lhs,
                else_val: rhs,
                ..
            } => {
                version(lhs, epochs, site);
                version(rhs, epochs, site);
            }
            _ => (),
        }
    }
    prog.recompute_cfg_edges();
    let dom = compute_dominators(prog);
    let forest = analyze_loops(prog, &dom);
    let mut writes = Vec::new();
    for (pos, &bb) in dom.rpo.iter().enumerate() {
        for (i, inst) in prog.blocks[bb].insts.iter().enumerate() {
            match inst {
                CfgInst::MemAccess {
                    space,
                    buffer,
                    kind: MemKind::Write | MemKind::AtomicRmw,
                    op_id,
                    ..
                } if space == "gm" => writes.push((pos, bb, i, buffer.clone(), *op_id)),
                CfgInst::LifecycleEvent {
                    kind: kverify_ir::cfg::LifecycleKind::TmaTensorWrite,
                    target,
                    op_id,
                    ..
                } => writes.push((pos, bb, i, target.clone(), *op_id)),
                _ => (),
            }
        }
    }
    let mut predecessors = vec![BTreeSet::new(); prog.blocks.len()];
    for &bb in &dom.rpo {
        for &p in &prog.blocks[bb].preds {
            if !forest.is_back_edge(p, bb) {
                let previous = predecessors[p].clone();
                predecessors[bb].extend(previous);
                predecessors[bb].insert(p);
            }
        }
    }
    let mut site = 0;
    for (pos, &bb) in dom.rpo.iter().enumerate() {
        let mut epochs = BTreeMap::new();
        for (name, t) in &contract.tensors {
            if t.access != "read_only" {
                epochs.insert(name.clone(), usize::from(t.access == "write_only"));
            }
        }
        for (p, b, _, name, id) in &writes {
            if (*p < pos && predecessors[bb].contains(b))
                || !independent.contains(id)
                    && forest
                        .loops
                        .iter()
                        .any(|l| l.body_blocks.contains(b) && l.body_blocks.contains(&bb))
                || contract
                    .tensors
                    .get(name)
                    .is_some_and(|t| t.access == "read_only")
            {
                epochs.insert(name.clone(), id + 1);
            }
        }
        for (i, inst) in prog.blocks[bb].insts.iter_mut().enumerate() {
            site += 1;
            match inst {
                CfgInst::AssignVal { val, .. }
                | CfgInst::MemAccess {
                    value_expr: Some(val),
                    ..
                } => version(val, &epochs, site),
                _ => (),
            }
            for (_, _, _, name, id) in writes.iter().filter(|(_, b, j, _, _)| *b == bb && *j == i) {
                epochs.insert(name.clone(), id + 1);
            }
        }
    }
}

pub fn analyze_program(
    raw_prog: &CfgProgram,
    keep_value_exprs: bool,
    prove: &mut dyn FnMut(&str, &BoolExpr, &BoolExpr) -> bool,
) -> AnalyzedKernel {
    let written_tensors: BTreeSet<_> = raw_prog
        .blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter_map(|inst| match inst {
            CfgInst::MemAccess {
                space,
                kind: MemKind::Write | MemKind::AtomicRmw,
                buffer,
                ..
            } if space == "gm" => Some(buffer),
            _ => None,
        })
        .collect();
    let mut prog = raw_prog.clone();
    for inst in prog.blocks.iter_mut().flat_map(|bb| &mut bb.insts) {
        if let CfgInst::AssignSym { expr, .. } = inst {
            if let SymExpr::UninterpretedLoad { tensor, .. } = expr {
                if written_tensors.contains(&*tensor) {
                    *expr = SymExpr::UnknownVal(format!(
                        "Unresolved integer read from modified tensor {tensor}"
                    ));
                }
            }
        }
    }
    prog.recompute_cfg_edges();
    let dom = compute_dominators(&prog);
    let pdom = compute_post_dominators(&prog);
    let loop_forest = analyze_loops(&prog, &dom);

    let (sliced_prog, slice_stats) =
        slice_cone_of_influence(&prog, &pdom, &loop_forest, keep_value_exprs);

    let (p1_sym, p1_bool, _, _, _, p1_overrides) =
        run_symbolic_rpo_pass(&sliced_prog, &dom, &pdom, &loop_forest, None);
    let p1_guards =
        compute_block_guards(&sliced_prog, &dom, &pdom, &loop_forest, &p1_sym, &p1_bool);
    let mut prelim_trips: Vec<SymExpr> = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (_, trip, _) = infer_trip_count_for_loop(
            lp,
            &sliced_prog,
            &p1_sym,
            &p1_bool,
            p1_overrides[idx],
            &p1_guards[&lp.header],
            prove,
        );
        prelim_trips.push(trip);
    }

    let (ssa_sym, ssa_bool, _ssa_ptr, ssa_val, mut loop_stage_mods, loop_trip_overrides) =
        run_symbolic_rpo_pass(&sliced_prog, &dom, &pdom, &loop_forest, Some(&prelim_trips));
    let block_guards =
        compute_block_guards(&sliced_prog, &dom, &pdom, &loop_forest, &ssa_sym, &ssa_bool);
    let mut unsupported_reasons: Vec<String> = Vec::new();
    let mut final_trips = Vec::with_capacity(loop_forest.loops.len());
    let mut bounds = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (lb, trip, step) = infer_trip_count_for_loop(
            lp,
            &sliced_prog,
            &ssa_sym,
            &ssa_bool,
            loop_trip_overrides[idx],
            &block_guards[&lp.header],
            prove,
        );
        final_trips.push(trip);
        bounds.push((lb, step));
    }

    let rpo_index: BTreeMap<BlockId, usize> =
        dom.rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let first_loop_rpo = loop_forest
        .loops
        .first()
        .and_then(|lp| rpo_index.get(&lp.header).copied());

    let expanded_headers: BTreeSet<_> = loop_forest
        .loops
        .iter()
        .enumerate()
        .filter_map(|(id, lp)| {
            (lp.pre_test
                && sliced_prog.blocks[lp.header].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        CfgInst::MemAccess { .. }
                            | CfgInst::CastCheck { .. }
                            | CfgInst::AssignVal { .. }
                            | CfgInst::SyncEvent { .. }
                            | CfgInst::LifecycleEvent { .. }
                    )
                }))
            .then_some(id)
        })
        .collect();
    let fwd_reach = compute_dag_forward_reach(&sliced_prog, &loop_forest);
    let mut peer_waits: Vec<PeerWaitSite> = Vec::new();
    let mut has_unresolved_peer_sync = false;
    for &bb in &dom.rpo {
        let active_loops = match loop_forest.block_loops.get(&bb) {
            Some(v) => v.clone(),
            None => Vec::new(),
        };
        let mut bb_guard = map_guard_or_true(&block_guards, bb);
        for &id in &active_loops {
            let lp = &loop_forest.loops[id];
            if expanded_headers.contains(&id) && lp.header != bb {
                bb_guard = BoolExpr::and(
                    bb_guard,
                    BoolExpr::cmp(CmpOp::Lt, SymExpr::v(&lp.iv_name), final_trips[id].clone()),
                );
            }
        }
        if bb_guard == BoolExpr::Lit(false) {
            continue;
        }
        for (inst_idx, inst) in sliced_prog.blocks[bb].insts.iter().enumerate() {
            if let CfgInst::SyncEvent {
                kind, inst_guard, ..
            } = inst
            {
                if matches!(
                    kind,
                    SyncKind::UnresolvedPeerWait | SyncKind::UnresolvedPeerSignal
                ) {
                    has_unresolved_peer_sync = true;
                }
                if *kind == SyncKind::UnresolvedPeerWait {
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    peer_waits.push(PeerWaitSite {
                        bb,
                        inst_idx,
                        active_loops: active_loops.clone(),
                        guard: close_inactive_loop_ivs_bool(
                            BoolExpr::and(bb_guard.clone(), ig),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        ),
                    });
                }
            }
        }
    }

    let tma_by_op: BTreeMap<usize, &_> = sliced_prog
        .tma_transfers
        .iter()
        .map(|tr| (tr.op_id, tr))
        .collect();
    let mut mem_ops: Vec<LoweredMemOp> = Vec::new();
    let mut sync_ops: Vec<LoweredSyncOp> = Vec::new();
    let mut lowered_sync_parities: BTreeMap<usize, SymExpr> = BTreeMap::new();
    let mut lifecycle_ops: Vec<LoweredLifecycleOp> = Vec::new();
    let mut lowered_tma_transfers: Vec<LoweredTmaTransfer> = Vec::new();
    let mut cast_obligations: Vec<LoweredCastObligation> = Vec::new();
    let mut val_ops: Vec<LoweredValOp> = Vec::new();
    let mut uses_global_barrier = false;
    let mut prologue_signals = 0i64;
    let mut epilogue_waits = 0i64;
    let mut seq_counter = 0usize;

    for &bb in &dom.rpo {
        let active_loops = match loop_forest.block_loops.get(&bb) {
            Some(v) => v.clone(),
            None => Vec::new(),
        };
        let phase = if let Some(&innermost) = active_loops.last() {
            PhaseTag::LoopBody(innermost)
        } else if let Some(h_rpo) = first_loop_rpo {
            let cur_rpo = match rpo_index.get(&bb) {
                Some(idx) => *idx,
                None => 0,
            };
            if cur_rpo < h_rpo {
                PhaseTag::Prologue
            } else {
                PhaseTag::Epilogue
            }
        } else {
            PhaseTag::StraightLine
        };

        let mut bb_guard = map_guard_or_true(&block_guards, bb);
        for &id in &active_loops {
            let lp = &loop_forest.loops[id];
            if expanded_headers.contains(&id) && lp.header != bb {
                bb_guard = BoolExpr::and(
                    bb_guard,
                    BoolExpr::cmp(CmpOp::Lt, SymExpr::v(&lp.iv_name), final_trips[id].clone()),
                );
            }
        }
        if bb_guard == BoolExpr::Lit(false) {
            continue;
        }

        for (inst_idx, inst) in sliced_prog.blocks[bb].insts.iter().enumerate() {
            let pre_peer_wait_guard = if peer_waits.is_empty() {
                BoolExpr::Lit(true)
            } else {
                compute_pre_peer_wait_guard(
                    bb,
                    inst_idx,
                    &active_loops,
                    &peer_waits,
                    &fwd_reach,
                    &loop_forest,
                    &final_trips,
                )
            };
            match inst {
                CfgInst::CastCheck {
                    site,
                    expr,
                    bits,
                    signed,
                    inst_guard,
                    ..
                } => {
                    seq_counter += 1;
                    let ne = close_inactive_loop_ivs_sym(
                        normalize_sym(expr, &ssa_sym, &ssa_bool, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    let full_g = close_inactive_loop_ivs_bool(
                        BoolExpr::and(bb_guard.clone(), ig),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    cast_obligations.push(LoweredCastObligation {
                        seq_order: seq_counter,
                        block_id: bb,
                        site: site.clone(),
                        expr: ne,
                        bits: *bits,
                        signed: *signed,
                        guard: full_g,
                        pre_peer_wait_guard,
                        active_loops: active_loops.clone(),
                    });
                }
                CfgInst::AssignVal { dst, val, .. } if keep_value_exprs => {
                    seq_counter += 1;
                    let nv = close_inactive_loop_ivs_val(
                        normalize_val(val, &ssa_sym, &ssa_bool, &ssa_val, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    let full_g = close_inactive_loop_ivs_bool(
                        normalize_bool_with_val(&bb_guard, &ssa_sym, &ssa_bool, &ssa_val, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    val_ops.push(LoweredValOp {
                        seq_order: seq_counter,
                        block_id: bb,
                        phase,
                        active_loops: active_loops.clone(),
                        dst: dst.clone(),
                        guard: full_g,
                        pre_peer_wait_guard,
                        value_expr: nv,
                    });
                }
                CfgInst::MemAccess {
                    op_id,
                    unit,
                    kind,
                    space,
                    buffer,
                    logical_lo,
                    logical_hi,
                    physical_lo,
                    physical_hi,
                    alignment_req,
                    inst_guard,
                    dcci_covered,
                    proxy_fenced,
                    value_expr,
                    ..
                } => {
                    seq_counter += 1;
                    let n_llo = simplify_sym_via_egraph(&close_inactive_loop_ivs_sym(
                        normalize_sym(logical_lo, &ssa_sym, &ssa_bool, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    ));
                    let n_lhi = simplify_sym_via_egraph(&close_inactive_loop_ivs_sym(
                        normalize_sym(logical_hi, &ssa_sym, &ssa_bool, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    ));
                    let n_plo = simplify_sym_via_egraph(&close_inactive_loop_ivs_sym(
                        normalize_sym(physical_lo, &ssa_sym, &ssa_bool, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    ));
                    let n_phi = simplify_sym_via_egraph(&close_inactive_loop_ivs_sym(
                        normalize_sym(physical_hi, &ssa_sym, &ssa_bool, 0),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    ));
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    let full_g = close_inactive_loop_ivs_bool(
                        BoolExpr::and(bb_guard.clone(), ig),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    for &lp_i in &active_loops {
                        let iv_n = &loop_forest.loops[lp_i].iv_name;
                        detect_expr_stage_modulus(&n_plo, iv_n, &mut loop_stage_mods[lp_i]);
                    }
                    let n_val = if keep_value_exprs {
                        value_expr.as_ref().map(|ve| {
                            close_inactive_loop_ivs_val(
                                normalize_val(ve, &ssa_sym, &ssa_bool, &ssa_val, 0),
                                &active_loops,
                                &loop_forest,
                                &final_trips,
                            )
                        })
                    } else if *kind == kverify_ir::cfg::MemKind::AtomicRmw
                        || matches!(value_expr, Some(ValueExpr::F32(_) | ValueExpr::Bits { .. }))
                    {
                        value_expr.clone()
                    } else {
                        None
                    };
                    mem_ops.push(LoweredMemOp {
                        seq_order: seq_counter,
                        op_id: *op_id,
                        block_id: bb,
                        phase,
                        active_loops: active_loops.clone(),
                        unit: unit.clone(),
                        kind: *kind,
                        space: space.clone(),
                        buffer: buffer.clone(),
                        logical_lo: n_llo,
                        logical_hi: n_lhi,
                        physical_lo: n_plo,
                        physical_hi: n_phi,
                        alignment_req: *alignment_req,
                        guard: full_g,
                        pre_peer_wait_guard,
                        dcci_covered: *dcci_covered,
                        proxy_fenced: *proxy_fenced,
                        value_expr: n_val,
                    });
                }
                CfgInst::SyncEvent {
                    op_id,
                    kind,
                    src_unit,
                    dst_unit,
                    channel,
                    slot_index,
                    sem_class,
                    flag_id,
                    mode_id,
                    explicit_lag,
                    inst_guard,
                    ..
                } => {
                    seq_counter += 1;
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    let n_slot = slot_index.as_ref().map(|si| {
                        close_inactive_loop_ivs_sym(
                            normalize_sym(si, &ssa_sym, &ssa_bool, 0),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        )
                    });
                    if let Some(ref si_e) = n_slot {
                        for &lp_i in &active_loops {
                            let iv_n = &loop_forest.loops[lp_i].iv_name;
                            detect_expr_stage_modulus(si_e, iv_n, &mut loop_stage_mods[lp_i]);
                        }
                    }
                    if phase == PhaseTag::Prologue && *kind == SyncKind::Signal {
                        prologue_signals += 1;
                    }
                    if phase == PhaseTag::Epilogue && *kind == SyncKind::Wait {
                        epilogue_waits += 1;
                    }
                    sync_ops.push(LoweredSyncOp {
                        seq_order: seq_counter,
                        op_id: *op_id,
                        block_id: bb,
                        phase,
                        active_loops: active_loops.clone(),
                        kind: *kind,
                        src_unit: src_unit.clone(),
                        dst_unit: dst_unit.clone(),
                        channel: channel.clone(),
                        slot_index: n_slot,
                        sem_class: sem_class.clone(),
                        flag_id: *flag_id,
                        mode_id: *mode_id,
                        step_lag: *explicit_lag,
                        guard: close_inactive_loop_ivs_bool(
                            BoolExpr::and(bb_guard.clone(), ig),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        ),
                        pre_peer_wait_guard,
                    });
                    if let Some(par_raw) = sliced_prog.sync_parities.get(op_id) {
                        let n_par = close_inactive_loop_ivs_sym(
                            normalize_sym(par_raw, &ssa_sym, &ssa_bool, 0),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        );
                        lowered_sync_parities.insert(*op_id, n_par);
                    }
                }
                CfgInst::LifecycleEvent {
                    op_id,
                    kind,
                    unit,
                    space,
                    target,
                    slot_index,
                    byte_len,
                    mode_id,
                    inst_guard,
                    ..
                } => {
                    seq_counter += 1;
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    let full_g = close_inactive_loop_ivs_bool(
                        BoolExpr::and(bb_guard.clone(), ig),
                        &active_loops,
                        &loop_forest,
                        &final_trips,
                    );
                    let n_slot = slot_index.as_ref().map(|si| {
                        close_inactive_loop_ivs_sym(
                            normalize_sym(si, &ssa_sym, &ssa_bool, 0),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        )
                    });
                    let n_len = byte_len.as_ref().map(|bl| {
                        close_inactive_loop_ivs_sym(
                            normalize_sym(bl, &ssa_sym, &ssa_bool, 0),
                            &active_loops,
                            &loop_forest,
                            &final_trips,
                        )
                    });
                    lifecycle_ops.push(LoweredLifecycleOp {
                        seq_order: seq_counter,
                        op_id: *op_id,
                        block_id: bb,
                        phase,
                        active_loops: active_loops.clone(),
                        kind: *kind,
                        unit: unit.clone(),
                        space: space.clone(),
                        target: target.clone(),
                        slot_index: n_slot,
                        byte_len: n_len,
                        mode_id: *mode_id,
                        guard: full_g.clone(),
                        pre_peer_wait_guard,
                    });
                    if let Some(tr) = tma_by_op.get(op_id) {
                        let n_coords = tr
                            .coords
                            .iter()
                            .map(|ce| {
                                close_inactive_loop_ivs_sym(
                                    normalize_sym(ce, &ssa_sym, &ssa_bool, 0),
                                    &active_loops,
                                    &loop_forest,
                                    &final_trips,
                                )
                            })
                            .collect();
                        let n_smem_off = tr.smem_offset.as_ref().map(|so| {
                            close_inactive_loop_ivs_sym(
                                normalize_sym(so, &ssa_sym, &ssa_bool, 0),
                                &active_loops,
                                &loop_forest,
                                &final_trips,
                            )
                        });
                        lowered_tma_transfers.push(LoweredTmaTransfer {
                            op_id: *op_id,
                            block_id: bb,
                            phase,
                            active_loops: active_loops.clone(),
                            guard: full_g,
                            tensor: tr.tensor.clone(),
                            is_write: tr.is_write,
                            rank: tr.rank,
                            coords: n_coords,
                            smem_buffer: tr.smem_buffer.clone(),
                            smem_offset: n_smem_off,
                        });
                    }
                }
                CfgInst::GlobalBarrier => {
                    collect_unknowns_bool(&bb_guard, &mut unsupported_reasons);
                    uses_global_barrier = true;
                }
                CfgInst::UnsupportedEffect { reason } => {
                    collect_unknowns_bool(&bb_guard, &mut unsupported_reasons);
                    if !unsupported_reasons.contains(reason) {
                        unsupported_reasons.push(reason.clone());
                    }
                }
                CfgInst::OpaqueCompute {
                    dst: None,
                    mnemonic,
                    ..
                } => {
                    collect_unknowns_bool(&bb_guard, &mut unsupported_reasons);
                    let reason = format!(
                        "Opaque side-effecting instruction '{}' in active slice",
                        mnemonic
                    );
                    if !unsupported_reasons.contains(&reason) {
                        unsupported_reasons.push(reason);
                    }
                }
                _ => {}
            }
        }
    }

    let mut loops: Vec<LoopDimension> = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (lb, step) = bounds[idx].clone();
        let trip = final_trips[idx].clone();
        let stage_mod = loop_stage_mods[idx].max(1);
        loops.push(LoopDimension {
            loop_idx: idx,
            header: lp.header,
            depth: lp.depth,
            parent_loop: lp.parent,
            iv_name: lp.iv_name.clone(),
            lower_bound: lb,
            trip_count: if expanded_headers.contains(&idx) {
                SymExpr::add(trip, SymExpr::Const(1))
            } else {
                trip
            },
            step,
            stage_modulus: stage_mod,
            body_blocks: lp.body_blocks.clone(),
        });
    }

    if let Some(outer_mod) = loops.first().map(|l| l.stage_modulus) {
        for sop in &mut sync_ops {
            if !sop.active_loops.is_empty() && sop.step_lag == -1 {
                sop.step_lag = outer_mod;
            } else if sop.step_lag < 0 {
                sop.step_lag = 0;
            }
        }
    } else {
        for sop in &mut sync_ops {
            if sop.step_lag < 0 {
                sop.step_lag = 0;
            }
        }
    }

    let mut live_loops: BTreeSet<usize> = BTreeSet::new();
    for co in &cast_obligations {
        collect_unknowns_sym(&co.expr, &mut unsupported_reasons);
        collect_unknowns_bool(&co.guard, &mut unsupported_reasons);
        for &lp_i in &co.active_loops {
            live_loops.insert(lp_i);
        }
    }
    for mop in &mem_ops {
        collect_unknowns_sym(&mop.logical_lo, &mut unsupported_reasons);
        collect_unknowns_sym(&mop.logical_hi, &mut unsupported_reasons);
        collect_unknowns_sym(&mop.physical_lo, &mut unsupported_reasons);
        collect_unknowns_sym(&mop.physical_hi, &mut unsupported_reasons);
        collect_unknowns_bool(&mop.guard, &mut unsupported_reasons);
        if let Some(ref ve) = mop.value_expr {
            collect_unknowns_val(ve, &mut unsupported_reasons);
        }
        for &lp_i in &mop.active_loops {
            live_loops.insert(lp_i);
        }
    }
    for sop in &sync_ops {
        if let Some(ref si) = sop.slot_index {
            collect_unknowns_sym(si, &mut unsupported_reasons);
        }
        collect_unknowns_bool(&sop.guard, &mut unsupported_reasons);
        for &lp_i in &sop.active_loops {
            live_loops.insert(lp_i);
        }
    }
    for lop in &lifecycle_ops {
        if let Some(ref si) = lop.slot_index {
            collect_unknowns_sym(si, &mut unsupported_reasons);
        }
        if let Some(ref bl) = lop.byte_len {
            collect_unknowns_sym(bl, &mut unsupported_reasons);
        }
        collect_unknowns_bool(&lop.guard, &mut unsupported_reasons);
        for &lp_i in &lop.active_loops {
            live_loops.insert(lp_i);
        }
    }
    for vop in &val_ops {
        collect_unknowns_bool(&vop.guard, &mut unsupported_reasons);
        collect_unknowns_val(&vop.value_expr, &mut unsupported_reasons);
        for &lp_i in &vop.active_loops {
            live_loops.insert(lp_i);
        }
    }
    if !loops.is_empty() && (!sync_ops.is_empty() || keep_value_exprs) {
        live_loops.insert(0);
    }
    let mut expanded_live = live_loops.clone();
    for lp_i in live_loops {
        let mut cur = Some(lp_i);
        while let Some(idx) = cur {
            expanded_live.insert(idx);
            cur = loops.get(idx).and_then(|l| l.parent_loop);
        }
    }
    for lp_i in expanded_live {
        if let Some(lp) = loops.get(lp_i) {
            collect_unknowns_sym(&lp.lower_bound, &mut unsupported_reasons);
            collect_unknowns_sym(&lp.trip_count, &mut unsupported_reasons);
        }
    }

    let mut f2i_sources: BTreeMap<String, ValueExpr> = BTreeMap::new();
    if keep_value_exprs {
        for blk in &prog.blocks {
            let active_loops = match loop_forest.block_loops.get(&blk.id) {
                Some(v) => v.as_slice(),
                None => &[],
            };
            for inst in &blk.insts {
                if let CfgInst::AssignSym {
                    expr: SymExpr::Var(name),
                    ..
                } = inst
                {
                    if name.starts_with("__f2i_") && !name.starts_with("__f2i_cmpf_") {
                        let mut parts = name.split(':');
                        let _ = parts.next();
                        if let Some(src_ssa) = parts.next() {
                            if ssa_val.contains_key(src_ssa) {
                                let nv = close_inactive_loop_ivs_val(
                                    normalize_val(
                                        &ValueExpr::Var(src_ssa.to_string()),
                                        &ssa_sym,
                                        &ssa_bool,
                                        &ssa_val,
                                        0,
                                    ),
                                    active_loops,
                                    &loop_forest,
                                    &final_trips,
                                );
                                let mut u_tmp = Vec::new();
                                collect_unknowns_val(&nv, &mut u_tmp);
                                if u_tmp.is_empty() {
                                    f2i_sources.insert(name.clone(), nv);
                                }
                            }
                        }
                    }
                } else if let CfgInst::AssignBool {
                    expr: BoolExpr::Cmp { lhs, .. },
                    ..
                } = inst
                {
                    if let SymExpr::Var(name) = lhs.as_ref() {
                        if let Some(rest) = name.strip_prefix("__f2i_cmpf_") {
                            let mut parts = rest.split(':');
                            if let (Some(pred), Some(a_ssa), Some(b_ssa)) =
                                (parts.next(), parts.next(), parts.next())
                            {
                                if ssa_val.contains_key(a_ssa) && ssa_val.contains_key(b_ssa) {
                                    let na = close_inactive_loop_ivs_val(
                                        normalize_val(
                                            &ValueExpr::Var(a_ssa.to_string()),
                                            &ssa_sym,
                                            &ssa_bool,
                                            &ssa_val,
                                            0,
                                        ),
                                        active_loops,
                                        &loop_forest,
                                        &final_trips,
                                    );
                                    let nb = close_inactive_loop_ivs_val(
                                        normalize_val(
                                            &ValueExpr::Var(b_ssa.to_string()),
                                            &ssa_sym,
                                            &ssa_bool,
                                            &ssa_val,
                                            0,
                                        ),
                                        active_loops,
                                        &loop_forest,
                                        &final_trips,
                                    );
                                    let mut u_tmp = Vec::new();
                                    collect_unknowns_val(&na, &mut u_tmp);
                                    collect_unknowns_val(&nb, &mut u_tmp);
                                    if u_tmp.is_empty() {
                                        f2i_sources.insert(
                                            name.clone(),
                                            ValueExpr::Binary {
                                                op: format!("cmpf_{pred}"),
                                                lhs: Box::new(na),
                                                rhs: Box::new(nb),
                                                commutative: false,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    AnalyzedKernel {
        name: sliced_prog.name.clone(),
        frontend: sliced_prog.frontend.clone(),
        core_role: sliced_prog.core_role,
        units_used: sliced_prog.units_used.clone(),
        abi_bindings: sliced_prog.abi_bindings.clone(),
        launch_reqs: sliced_prog.launch_reqs.clone(),
        loops,
        prologue_peel_depth: prologue_signals,
        epilogue_drain_depth: epilogue_waits,
        mem_ops,
        sync_ops,
        sync_parities: lowered_sync_parities,
        lifecycle_ops,
        tma_transfers: lowered_tma_transfers,
        cast_obligations,
        val_ops,
        uses_global_barrier,
        has_unresolved_peer_sync,
        unsupported_reasons,
        slice_stats,
        locations: sliced_prog.locations,
        f2i_sources,
    }
}
