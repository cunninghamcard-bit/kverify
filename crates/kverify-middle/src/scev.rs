use std::collections::{BTreeMap, BTreeSet};

use kverify_ir::cfg::{BlockId, CfgInst, CfgProgram, PtrInfo, Terminator};
use kverify_ir::dom::{
    compute_dominators, compute_post_dominators, DominatorTree, PostDominatorTree,
};
use kverify_ir::expr::{
    collect_sym_vars, collect_unknowns_bool, collect_unknowns_sym, collect_unknowns_val,
    eval_const_sym, subst_sym, BoolExpr, CmpOp, SymExpr, ValueExpr,
};

use crate::egraph::simplify_sym_via_egraph;
use crate::loops::{analyze_loops, LoopForest, NaturalLoop};
use crate::model::{
    AnalyzedKernel, LoopDimension, LoweredCastObligation, LoweredLifecycleOp, LoweredMemOp,
    LoweredSyncOp, PhaseTag,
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
        SymExpr::NarrowCast { signed: false, .. } => true,
        SymExpr::NarrowCast { expr: inner, .. } => is_provably_nonneg_sym(inner),
        SymExpr::Ite {
            then_val, else_val, ..
        } => is_provably_nonneg_sym(then_val) && is_provably_nonneg_sym(else_val),
        _ => false,
    }
}

fn possible_nonzero_bits_u64(e: &SymExpr) -> Option<u64> {
    if !is_provably_nonneg_sym(e) {
        return None;
    }
    match e.strip_narrow() {
        SymExpr::Const(v) if *v >= 0 => Some(*v as u64),
        SymExpr::Mod(_, m) if *m > 0 => {
            let cap = (*m as u64).next_power_of_two();
            Some(cap - 1)
        }
        SymExpr::FloorDiv(n, d) if is_power_of_two_pos(*d) => {
            let mn = possible_nonzero_bits_u64(n)?;
            Some(mn >> d.unsigned_abs().trailing_zeros())
        }
        SymExpr::Mul(a, b) => match (a.strip_narrow(), b.strip_narrow()) {
            (inner, SymExpr::Const(sc)) | (SymExpr::Const(sc), inner) if *sc > 0 => {
                let tz = sc.unsigned_abs().trailing_zeros().min(63);
                if is_power_of_two_pos(*sc) {
                    let mi = possible_nonzero_bits_u64(inner).map_or(!0u64, |v| v);
                    Some(mi.checked_shl(tz).map_or(0, |v| v))
                } else {
                    Some((!0u64).checked_shl(tz).map_or(0, |v| v))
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
                Some(cap & ((!0u64).checked_shl(tz).map_or(0, |v| v)))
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
    match e.strip_narrow() {
        SymExpr::Const(v) if *v >= 0 && *v < 65536 => Some(*v as u32),
        SymExpr::Mod(_, m) if is_power_of_two_pos(*m) && *m <= 65536 => Some((*m - 1) as u32),
        SymExpr::Mul(a, b) => {
            if let (SymExpr::FloorDiv(inner_m, lo), SymExpr::Const(sc)) =
                (a.strip_narrow(), b.strip_narrow())
            {
                if let SymExpr::Mod(_, hi) = inner_m.strip_narrow() {
                    if *lo == *sc
                        && is_power_of_two_pos(*sc)
                        && is_power_of_two_pos(*hi)
                        && *hi <= 65536
                        && *hi > *lo
                    {
                        return Some((*hi - *lo) as u32);
                    }
                }
            }
            match (a.strip_narrow(), b.strip_narrow()) {
                (inner, SymExpr::Const(sc)) | (SymExpr::Const(sc), inner)
                    if is_power_of_two_pos(*sc) && *sc < 65536 =>
                {
                    bit_support_mask(inner).and_then(|m| {
                        let scaled = (m as u64).saturating_mul(*sc as u64);
                        if scaled < 65536 {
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
    let stripped = expr_part.strip_narrow();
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

fn map_sym_or_zero(m: &BTreeMap<String, SymExpr>, k: &str) -> SymExpr {
    match m.get(k) {
        Some(v) => v.clone(),
        None => SymExpr::Const(0),
    }
}

fn map_guard_or_true(m: &BTreeMap<BlockId, BoolExpr>, k: BlockId) -> BoolExpr {
    match m.get(&k) {
        Some(g) => g.clone(),
        None => BoolExpr::Lit(true),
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
                if bound != expr {
                    return normalize_sym(bound, ssa_sym, ssa_bool, depth + 1);
                }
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
                return SymExpr::Const(0);
            }
            SymExpr::Var(name.clone())
        }
        SymExpr::Add(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            fn try_euclid_reconstruct(a: &SymExpr, b: &SymExpr) -> Option<SymExpr> {
                match (a.strip_narrow(), b.strip_narrow()) {
                    (SymExpr::Mul(q_box, c1_box), SymExpr::Mod(x2, k2)) => {
                        if let (SymExpr::FloorDiv(x1, k1), SymExpr::Const(c1)) =
                            (q_box.strip_narrow(), c1_box.strip_narrow())
                        {
                            if k1 == k2 && *c1 == *k1 && x1.strip_narrow() == x2.strip_narrow() {
                                return Some(x1.strip_narrow().clone());
                            }
                        }
                        None
                    }
                    (SymExpr::Mul(q_box, d1_box), SymExpr::SymMod(x2, d2_box)) => {
                        if let SymExpr::SymDiv(x1, dq_box) = q_box.strip_narrow() {
                            if dq_box.strip_narrow() == d1_box.strip_narrow()
                                && dq_box.strip_narrow() == d2_box.strip_narrow()
                                && x1.strip_narrow() == x2.strip_narrow()
                            {
                                return Some(x1.strip_narrow().clone());
                            }
                        }
                        if let SymExpr::SymDiv(x1, dq_box) = d1_box.strip_narrow() {
                            if dq_box.strip_narrow() == q_box.strip_narrow()
                                && dq_box.strip_narrow() == d2_box.strip_narrow()
                                && x1.strip_narrow() == x2.strip_narrow()
                            {
                                return Some(x1.strip_narrow().clone());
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
                            q_box.strip_narrow(),
                            c1_box.strip_narrow(),
                            r_box.strip_narrow(),
                            c2_box.strip_narrow(),
                        ) {
                            if k1 == k2
                                && *c2 > 0
                                && *c1 == k1.saturating_mul(*c2)
                                && x1.strip_narrow() == x2.strip_narrow()
                            {
                                return Some(SymExpr::mul(
                                    x1.strip_narrow().clone(),
                                    SymExpr::Const(*c2),
                                ));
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
            if let SymExpr::Mul(a_box, b_box) = nr.strip_narrow() {
                match (a_box.strip_narrow(), b_box.strip_narrow()) {
                    (SymExpr::FloorDiv(x_div, d), SymExpr::Const(c))
                    | (SymExpr::Const(c), SymExpr::FloorDiv(x_div, d))
                        if *d > 0 && *c == *d && x_div.strip_narrow() == nl.strip_narrow() =>
                    {
                        return SymExpr::Mod(Box::new(nl), *d);
                    }
                    (SymExpr::SymDiv(x_div, d_div), d_mul)
                    | (d_mul, SymExpr::SymDiv(x_div, d_div))
                        if d_div.strip_narrow() == d_mul
                            && x_div.strip_narrow() == nl.strip_narrow() =>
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
                        return SymExpr::mul(
                            (**inner_l).clone(),
                            SymExpr::Const(c1.saturating_mul(*c2)),
                        );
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
        SymExpr::SymDiv(l, r) => {
            let nl = normalize_sym(l, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(r, ssa_sym, ssa_bool, depth + 1);
            if let Some(u) = nl.first_unknown().or_else(|| nr.first_unknown()) {
                return SymExpr::UnknownVal(u.to_string());
            }
            if let SymExpr::Const(d) = nr.strip_narrow() {
                if *d <= 0 {
                    return SymExpr::UnknownVal(format!("Non-positive symbolic divisor {}", d));
                }
                if *d == 1 {
                    return nl;
                }
                if let SymExpr::Const(v) = nl.strip_narrow() {
                    return SymExpr::Const(v.div_euclid(*d));
                }
                return SymExpr::FloorDiv(Box::new(nl), *d);
            }
            if nl.strip_narrow() == nr.strip_narrow() {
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
            if let SymExpr::Const(d) = nr.strip_narrow() {
                if *d <= 0 {
                    return SymExpr::UnknownVal(format!("Non-positive symbolic modulus {}", d));
                }
                if *d == 1 {
                    return SymExpr::Const(0);
                }
                if let SymExpr::Const(v) = nl.strip_narrow() {
                    return SymExpr::Const(v.rem_euclid(*d));
                }
                return SymExpr::Mod(Box::new(nl), *d);
            }
            if nl.strip_narrow() == nr.strip_narrow() {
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
            let (expr_part, mask_opt) = match (nl.strip_narrow(), nr.strip_narrow()) {
                (_, SymExpr::Const(m)) => (nl.clone(), Some(*m)),
                (SymExpr::Const(m), _) => (nr.clone(), Some(*m)),
                _ => (nl.clone(), None),
            };
            if let Some(mask) = mask_opt {
                if let SymExpr::Const(v) = expr_part.strip_narrow() {
                    return SymExpr::Const(*v & mask);
                }
                if mask == 0 {
                    return SymExpr::Const(0);
                }
                if mask == -1 {
                    return expr_part;
                }
                let is_32bit_narrow = matches!(&expr_part, SymExpr::NarrowCast { bits: 32, .. });
                if is_32bit_narrow && (0x8000_0000..=0xFFFF_FFFF).contains(&mask) {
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
            match (nl.strip_narrow(), nr.strip_narrow()) {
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
                        if let SymExpr::Const(sc) = sc_box.strip_narrow() {
                            if is_power_of_two_pos(*sc) && (mr as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    if let (Some(ml), SymExpr::Mul(_, sc_box)) = (bit_support_mask(sl), sr) {
                        if let SymExpr::Const(sc) = sc_box.strip_narrow() {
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
            let sl = nl.strip_narrow();
            let sr = nr.strip_narrow();
            if sl == sr {
                return SymExpr::Const(0);
            }
            match (sl, sr) {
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
                    match (ma.strip_narrow(), mb.strip_narrow()) {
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
                                (bit_support_mask(sl), bit_support_mask(sr))
                            {
                                if (ml & mr) == 0 {
                                    return SymExpr::add(nl, nr);
                                }
                            }
                            SymExpr::BitXor(Box::new(nl), Box::new(nr))
                        }
                    }
                }
                _ => {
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
                        if let SymExpr::Const(sc) = sc_box.strip_narrow() {
                            if is_power_of_two_pos(*sc) && (mr as i64) < *sc {
                                return SymExpr::add(nl, nr);
                            }
                        }
                    }
                    if let (Some(ml), SymExpr::Mul(_, sc_box)) = (bit_support_mask(sl), sr) {
                        if let SymExpr::Const(sc) = sc_box.strip_narrow() {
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
            match nr.strip_narrow() {
                SymExpr::Const(0) => nl,
                SymExpr::Const(sh) if (1..63).contains(sh) => {
                    SymExpr::mul(nl, SymExpr::Const(1i64 << *sh))
                }
                SymExpr::Const(sh) if *sh >= 63 => SymExpr::Const(0),
                _ => {
                    if *nl.strip_narrow() == SymExpr::Const(0) {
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
            match nr.strip_narrow() {
                SymExpr::Const(0) => nl,
                SymExpr::Const(sh) if (1..63).contains(sh) => {
                    SymExpr::FloorDiv(Box::new(nl), 1i64 << *sh)
                }
                SymExpr::Const(sh) if *sh >= 63 => SymExpr::Const(0),
                _ => {
                    if *nl.strip_narrow() == SymExpr::Const(0) {
                        SymExpr::Const(0)
                    } else {
                        SymExpr::BitShr(Box::new(nl), Box::new(nr))
                    }
                }
            }
        }
        SymExpr::NarrowCast {
            expr: inner,
            bits,
            signed,
            site,
        } => SymExpr::NarrowCast {
            expr: Box::new(normalize_sym(inner, ssa_sym, ssa_bool, depth + 1)),
            bits: *bits,
            signed: *signed,
            site: site.clone(),
        },
        SymExpr::UninterpretedLoad { tensor, index } => SymExpr::UninterpretedLoad {
            tensor: tensor.clone(),
            index: Box::new(normalize_sym(index, ssa_sym, ssa_bool, depth + 1)),
        },
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let nc = normalize_bool(cond, ssa_sym, ssa_bool, depth + 1);
            let nt = normalize_sym(then_val, ssa_sym, ssa_bool, depth + 1);
            let ne = normalize_sym(else_val, ssa_sym, ssa_bool, depth + 1);
            match nc {
                BoolExpr::Lit(true) => nt,
                BoolExpr::Lit(false) => ne,
                other => {
                    if nt == ne && other.first_unknown().is_none() {
                        nt
                    } else {
                        if let BoolExpr::Cmp { op, lhs, rhs } = &other {
                            if rhs.strip_narrow() == &SymExpr::Const(1) {
                                if *op == CmpOp::Eq {
                                    if let SymExpr::SymDiv(num_d, den_d) = ne.strip_narrow() {
                                        if num_d.strip_narrow() == nt.strip_narrow()
                                            && den_d.strip_narrow() == lhs.strip_narrow()
                                        {
                                            return ne;
                                        }
                                    }
                                } else if *op == CmpOp::Ne {
                                    if let SymExpr::SymDiv(num_d, den_d) = nt.strip_narrow() {
                                        if num_d.strip_narrow() == ne.strip_narrow()
                                            && den_d.strip_narrow() == lhs.strip_narrow()
                                        {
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
            BoolExpr::Lit(true)
        }
        BoolExpr::Cmp { op, lhs, rhs } => {
            let nl = normalize_sym(lhs, ssa_sym, ssa_bool, depth + 1);
            let nr = normalize_sym(rhs, ssa_sym, ssa_bool, depth + 1);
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
        ValueExpr::Const(c) => ValueExpr::Const(c.clone()),
        ValueExpr::FromInt(se) => ValueExpr::FromInt(normalize_sym(se, ssa_sym, ssa_bool, 0)),
        ValueExpr::Unary { op, arg } => ValueExpr::Unary {
            op: op.clone(),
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
            then_val,
            else_val,
        } => ValueExpr::Select {
            cond: cond.clone(),
            then_val: Box::new(normalize_val(
                then_val,
                ssa_sym,
                ssa_bool,
                ssa_val,
                depth + 1,
            )),
            else_val: Box::new(normalize_val(
                else_val,
                ssa_sym,
                ssa_bool,
                ssa_val,
                depth + 1,
            )),
        },
    }
}

fn match_plus_const(expr: &SymExpr, var_name: &str) -> Option<i64> {
    let stripped = expr.strip_narrow();
    match stripped {
        SymExpr::Add(l, r) => match (l.strip_narrow(), r.strip_narrow()) {
            (SymExpr::Var(v), SymExpr::Const(c)) if v == var_name => Some(*c),
            (SymExpr::Const(c), SymExpr::Var(v)) if v == var_name => Some(*c),
            _ => None,
        },
        SymExpr::Sub(l, r) => match (l.strip_narrow(), r.strip_narrow()) {
            (SymExpr::Var(v), SymExpr::Const(c)) if v == var_name => Some(-(*c)),
            _ => None,
        },
        _ => None,
    }
}

fn match_invariant_stride(
    expr: &SymExpr,
    var_name: &str,
    forbidden_vars: &BTreeSet<String>,
) -> Option<SymExpr> {
    if let Some(c) = match_plus_const(expr, var_name) {
        return Some(SymExpr::Const(c));
    }
    let (coeff, rest) = extract_linear_iv_coeff_and_rest(expr, var_name)?;
    if coeff != 1 {
        return None;
    }
    let mut rvars = BTreeSet::new();
    collect_sym_vars(&rest, &mut rvars);
    if rvars.iter().any(|v| forbidden_vars.contains(v)) {
        return None;
    }
    Some(rest)
}

fn match_ring_wrap_modulus(cond: &BoolExpr, var_name: &str) -> Option<(i64, bool)> {
    match cond {
        BoolExpr::Cmp { op, lhs, rhs } => {
            if let (Some(1), SymExpr::Const(s)) =
                (match_plus_const(lhs, var_name), rhs.strip_narrow())
            {
                if *s >= 1 {
                    match op {
                        CmpOp::Eq | CmpOp::Ge => return Some((*s, true)),
                        CmpOp::Lt | CmpOp::Ne => return Some((*s, false)),
                        _ => {}
                    }
                }
            }
            if let (SymExpr::Var(v), SymExpr::Const(sm1)) = (lhs.strip_narrow(), rhs.strip_narrow())
            {
                if v == var_name && *sm1 >= 0 {
                    match op {
                        CmpOp::Eq | CmpOp::Ge => return Some((*sm1 + 1, true)),
                        CmpOp::Lt => return Some((*sm1 + 1, false)),
                        _ => {}
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn try_build_halving_sequence(
    init_e: &SymExpr,
    back_e: &SymExpr,
    phi_var: &str,
    iv_name: &str,
) -> Option<(SymExpr, i64)> {
    let init_val = match init_e {
        SymExpr::Const(v) if *v >= 1 && *v <= 4096 => *v,
        _ => return None,
    };
    let mut seq = Vec::new();
    let mut cur = init_val;
    while cur >= 1 && seq.len() <= 16 {
        seq.push(cur);
        let next_expr = subst_sym(back_e, phi_var, &SymExpr::Const(cur));
        let next_val = eval_const_sym(&next_expr)?;
        if next_val != cur / 2 {
            return None;
        }
        if cur == 1 {
            break;
        }
        cur = next_val;
    }
    if seq.is_empty() {
        return None;
    }
    let count = seq.len() as i64;
    let mut acc = SymExpr::Const(*seq.last()?);
    for idx in (0..seq.len() - 1).rev() {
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

    let mut init_syms: BTreeMap<String, SymExpr> = BTreeMap::new();
    let mut init_ptrs: BTreeMap<String, PtrInfo> = BTreeMap::new();
    let mut back_regs: BTreeMap<String, String> = BTreeMap::new();

    for phi in &header_bb.phis {
        let mut init_r: Option<&str> = None;
        let mut back_r: Option<&str> = None;
        for (pred, reg) in &phi.incoming {
            if lp.body_blocks.contains(pred) {
                back_r = Some(reg.as_str());
            } else if init_r.is_none() {
                init_r = Some(reg.as_str());
            }
        }
        if let Some(ir) = init_r {
            if let Some(p) = ssa_ptr.get(ir) {
                init_ptrs.insert(phi.dst.clone(), p.clone());
                init_syms.insert(phi.dst.clone(), p.byte_offset.clone());
            } else if let Ok(c_val) = ir.parse::<i64>() {
                init_syms.insert(phi.dst.clone(), SymExpr::Const(c_val));
            } else {
                let resolved = normalize_sym(&SymExpr::Var(ir.to_string()), ssa_sym, ssa_bool, 0);
                init_syms.insert(phi.dst.clone(), resolved);
            }
        } else {
            init_syms.insert(phi.dst.clone(), SymExpr::Const(0));
        }
        if let Some(br) = back_r {
            back_regs.insert(phi.dst.clone(), br.to_string());
        }
    }

    let mut probe_sym = ssa_sym.clone();
    let mut probe_bool = ssa_bool.clone();
    let mut probe_ptr = ssa_ptr.clone();
    for phi in &header_bb.phis {
        probe_sym.insert(phi.dst.clone(), SymExpr::Var(phi.dst.clone()));
        if let Some(ip) = init_ptrs.get(&phi.dst) {
            probe_ptr.insert(
                phi.dst.clone(),
                PtrInfo {
                    space: ip.space.clone(),
                    buffer: ip.buffer.clone(),
                    byte_offset: SymExpr::Var(phi.dst.clone()),
                    byte_len: ip.byte_len.clone(),
                    elem_bytes: ip.elem_bytes,
                },
            );
        }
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
                    probe_ptr.insert(
                        dst.clone(),
                        PtrInfo {
                            space: ptr.space.clone(),
                            buffer: ptr.buffer.clone(),
                            byte_offset: noff.clone(),
                            byte_len: ptr.byte_len.clone(),
                            elem_bytes: ptr.elem_bytes,
                        },
                    );
                    probe_sym.insert(dst.clone(), noff);
                }
                _ => {}
            }
        }
    }

    let mut solved_ring_slots: BTreeMap<String, (SymExpr, i64)> = BTreeMap::new();
    let mut forbidden_loop_vars: BTreeSet<String> =
        header_bb.phis.iter().map(|p| p.dst.clone()).collect();
    forbidden_loop_vars.insert(lp.iv_name.clone());

    for phi in &header_bb.phis {
        let init_e = map_sym_or_zero(&init_syms, &phi.dst);
        let back_r = match back_regs.get(&phi.dst) {
            Some(r) => r,
            None => {
                ssa_sym.insert(phi.dst.clone(), init_e);
                continue;
            }
        };
        let back_e = if let Ok(cv) = back_r.parse::<i64>() {
            SymExpr::Const(cv)
        } else {
            normalize_sym(&SymExpr::Var(back_r.clone()), &probe_sym, &probe_bool, 0)
        };

        if back_e == SymExpr::Var(phi.dst.clone()) {
            ssa_sym.insert(phi.dst.clone(), init_e.clone());
            if let Some(ip) = init_ptrs.get(&phi.dst) {
                ssa_ptr.insert(phi.dst.clone(), ip.clone());
            }
            continue;
        }

        if let Some(stride_expr) = match_invariant_stride(&back_e, &phi.dst, &forbidden_loop_vars) {
            let closed = SymExpr::add(
                init_e,
                SymExpr::mul(SymExpr::Var(lp.iv_name.clone()), stride_expr),
            );
            if let Some(ip) = init_ptrs.get(&phi.dst) {
                ssa_ptr.insert(
                    phi.dst.clone(),
                    PtrInfo {
                        space: ip.space.clone(),
                        buffer: ip.buffer.clone(),
                        byte_offset: closed.clone(),
                        byte_len: ip.byte_len.clone(),
                        elem_bytes: ip.elem_bytes,
                    },
                );
            }
            ssa_sym.insert(phi.dst.clone(), closed);
            continue;
        }

        if let Some((halving_ite, steps)) =
            try_build_halving_sequence(&init_e, &back_e, &phi.dst, &lp.iv_name)
        {
            *concrete_trip_override = Some(steps);
            ssa_sym.insert(phi.dst.clone(), halving_ite);
            continue;
        }

        if let SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } = back_e.strip_narrow()
        {
            if let Some((mod_s, wraps_on_true)) = match_ring_wrap_modulus(cond, &phi.dst) {
                let is_zero_then = then_val.strip_narrow() == &SymExpr::Const(0)
                    && match_plus_const(else_val, &phi.dst) == Some(1);
                let is_zero_else = else_val.strip_narrow() == &SymExpr::Const(0)
                    && match_plus_const(then_val, &phi.dst) == Some(1);
                if (wraps_on_true && is_zero_then) || (!wraps_on_true && is_zero_else) {
                    *ring_mod_out = (*ring_mod_out).max(mod_s);
                    solved_ring_slots.insert(phi.dst.clone(), (init_e.clone(), mod_s));
                    let closed = SymExpr::Mod(
                        Box::new(SymExpr::add(init_e, SymExpr::Var(lp.iv_name.clone()))),
                        mod_s,
                    );
                    ssa_sym.insert(phi.dst.clone(), closed);
                    continue;
                }
            }
        }
    }

    for phi in &header_bb.phis {
        if ssa_sym.contains_key(&phi.dst) {
            continue;
        }
        let init_e = map_sym_or_zero(&init_syms, &phi.dst);
        let back_r = match back_regs.get(&phi.dst) {
            Some(r) => r,
            None => {
                ssa_sym.insert(phi.dst.clone(), init_e);
                continue;
            }
        };
        let back_e = match probe_sym.get(back_r) {
            Some(e) => e.clone(),
            None => SymExpr::Var(back_r.clone()),
        };
        let mut matched_phase = false;
        if let SymExpr::Ite { cond, .. } = back_e.strip_narrow() {
            for (slot_reg, (slot_init, mod_s)) in &solved_ring_slots {
                if match_ring_wrap_modulus(cond, slot_reg).is_some() {
                    let closed_phase = SymExpr::Mod(
                        Box::new(SymExpr::add(
                            init_e.clone(),
                            SymExpr::FloorDiv(
                                Box::new(SymExpr::add(
                                    slot_init.clone(),
                                    SymExpr::Var(lp.iv_name.clone()),
                                )),
                                *mod_s,
                            ),
                        )),
                        2,
                    );
                    ssa_sym.insert(phi.dst.clone(), closed_phase);
                    matched_phase = true;
                    break;
                }
            }
        }
        if !matched_phase {
            if let Some(u) = back_e.first_unknown() {
                ssa_sym.insert(phi.dst.clone(), SymExpr::UnknownVal(u.to_string()));
            } else {
                ssa_sym.insert(phi.dst.clone(), init_e);
            }
        }
    }
}

fn extract_linear_iv_coeff_and_rest(expr: &SymExpr, iv_name: &str) -> Option<(i64, SymExpr)> {
    let stripped = expr.strip_narrow();
    match stripped {
        SymExpr::Var(v) if v == iv_name => Some((1, SymExpr::Const(0))),
        SymExpr::Const(c) => Some((0, SymExpr::Const(*c))),
        SymExpr::Mul(l, r) => match (l.strip_narrow(), r.strip_narrow()) {
            (SymExpr::Var(v), SymExpr::Const(c)) if v == iv_name => Some((*c, SymExpr::Const(0))),
            (SymExpr::Const(c), SymExpr::Var(v)) if v == iv_name => Some((*c, SymExpr::Const(0))),
            _ => {
                let mut vars = BTreeSet::new();
                collect_sym_vars(stripped, &mut vars);
                if !vars.contains(iv_name) {
                    Some((0, stripped.clone()))
                } else {
                    None
                }
            }
        },
        SymExpr::Add(l, r) => {
            let (cl, rl) = extract_linear_iv_coeff_and_rest(l, iv_name)?;
            let (cr, rr) = extract_linear_iv_coeff_and_rest(r, iv_name)?;
            Some((cl + cr, SymExpr::add(rl, rr)))
        }
        SymExpr::Sub(l, r) => {
            let (cl, rl) = extract_linear_iv_coeff_and_rest(l, iv_name)?;
            let (cr, rr) = extract_linear_iv_coeff_and_rest(r, iv_name)?;
            Some((cl - cr, SymExpr::sub(rl, rr)))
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
                return (nlb, trip, st);
            }
            SymExpr::Const(_) => {}
            other => {
                let adj = SymExpr::sub(SymExpr::add(span, other.clone()), SymExpr::Const(1));
                let trip = SymExpr::SymDiv(Box::new(adj), Box::new(other));
                return (nlb, trip, 1);
            }
        }
    }

    let mut candidates = lp.latches.clone();
    if !candidates.contains(&lp.header) {
        candidates.push(lp.header);
    }

    for bb in candidates {
        if let Terminator::Branch {
            cond_reg,
            cond_expr,
            then_bb,
            else_bb,
        } = &prog.blocks[bb].term
        {
            let raw_c = match cond_reg {
                Some(r) => BoolExpr::Var(r.clone()),
                None => cond_expr.clone(),
            };
            let stay_cond = if lp.body_blocks.contains(then_bb) && !lp.body_blocks.contains(else_bb)
            {
                Some(normalize_bool(&raw_c, ssa_sym, ssa_bool, 0))
            } else if lp.body_blocks.contains(else_bb) && !lp.body_blocks.contains(then_bb) {
                Some(BoolExpr::not(normalize_bool(&raw_c, ssa_sym, ssa_bool, 0)))
            } else {
                None
            };

            let mut stay_conjs = Vec::new();
            if let Some(ref sc) = stay_cond {
                fn collect_and_leaves<'b>(e: &'b BoolExpr, out: &mut Vec<&'b BoolExpr>) {
                    match e {
                        BoolExpr::And(l, r) => {
                            collect_and_leaves(l, out);
                            collect_and_leaves(r, out);
                        }
                        other => out.push(other),
                    }
                }
                collect_and_leaves(sc, &mut stay_conjs);
            }

            for conj in stay_conjs {
                if let BoolExpr::Cmp { op, lhs, rhs } = conj {
                    if let (Some((c_l, r_l)), Some((c_r, r_r))) = (
                        extract_linear_iv_coeff_and_rest(lhs, &lp.iv_name),
                        extract_linear_iv_coeff_and_rest(rhs, &lp.iv_name),
                    ) {
                        let raw_diff = c_l - c_r;
                        if raw_diff != 0 {
                            let (stride, bound_minus_offset, norm_op) = if raw_diff > 0 {
                                (raw_diff, SymExpr::sub(r_r, r_l), *op)
                            } else {
                                (-raw_diff, SymExpr::sub(r_l, r_r), op.flip())
                            };
                            let is_latch = lp.latches.contains(&bb);
                            match norm_op {
                                CmpOp::Lt | CmpOp::Ne => {
                                    let adj = if is_latch {
                                        SymExpr::add(bound_minus_offset, SymExpr::Const(stride))
                                    } else {
                                        bound_minus_offset
                                    };
                                    let trip = if stride == 1 {
                                        adj
                                    } else if norm_op == CmpOp::Ne {
                                        SymExpr::FloorDiv(Box::new(adj), stride)
                                    } else {
                                        SymExpr::CeilDiv(Box::new(adj), stride)
                                    };
                                    return (SymExpr::Const(0), trip, stride);
                                }
                                CmpOp::Le => {
                                    let inc = if is_latch { stride + 1 } else { 1 };
                                    let adj = SymExpr::add(bound_minus_offset, SymExpr::Const(inc));
                                    let trip = if stride == 1 {
                                        adj
                                    } else {
                                        SymExpr::CeilDiv(Box::new(adj), stride)
                                    };
                                    return (SymExpr::Const(0), trip, stride);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    (SymExpr::Const(0), SymExpr::Const(1), 1)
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
        SymExpr::NarrowCast { expr: inner, .. } => {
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
        for (lp_idx, lp) in loop_forest.loops.iter().enumerate() {
            if lp.body_blocks.contains(&pred_bb) && !lp.body_blocks.contains(&dst_bb) {
                let exit_val = if pred_bb == lp.header && !lp.latches.contains(&pred_bb) {
                    trips[lp_idx].clone()
                } else {
                    SymExpr::sub(trips[lp_idx].clone(), SymExpr::Const(1))
                };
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
    for (lp_idx, lp) in loop_forest.loops.iter().enumerate() {
        if !active_loops.contains(&lp_idx) {
            let exit_val = SymExpr::sub(trips[lp_idx].clone(), SymExpr::Const(1));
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
    for (lp_idx, lp) in loop_forest.loops.iter().enumerate() {
        if !active_loops.contains(&lp_idx) {
            let exit_val = kverify_ir::expr::subst_bool(
                &bexpr,
                &lp.iv_name,
                &SymExpr::sub(trips[lp_idx].clone(), SymExpr::Const(1)),
            );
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
                        fallback_arms.push((edge_g, ne));
                    } else {
                        cond_arms.push((edge_g, ne));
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

pub fn analyze_program(raw_prog: &CfgProgram, keep_value_exprs: bool) -> AnalyzedKernel {
    let mut prog = raw_prog.clone();
    prog.recompute_cfg_edges();
    let dom = compute_dominators(&prog);
    let pdom = compute_post_dominators(&prog);
    let loop_forest = analyze_loops(&prog, &dom);

    let (sliced_prog, slice_stats) =
        slice_cone_of_influence(&prog, &pdom, &loop_forest, keep_value_exprs);

    let (p1_sym, p1_bool, _, _, _, p1_overrides) =
        run_symbolic_rpo_pass(&sliced_prog, &dom, &pdom, &loop_forest, None);
    let mut prelim_trips: Vec<SymExpr> = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (_, trip, _) =
            infer_trip_count_for_loop(lp, &sliced_prog, &p1_sym, &p1_bool, p1_overrides[idx]);
        prelim_trips.push(trip);
    }

    let (ssa_sym, ssa_bool, _ssa_ptr, ssa_val, mut loop_stage_mods, loop_trip_overrides) =
        if loop_forest.loops.is_empty() {
            run_symbolic_rpo_pass(&sliced_prog, &dom, &pdom, &loop_forest, None)
        } else {
            run_symbolic_rpo_pass(&sliced_prog, &dom, &pdom, &loop_forest, Some(&prelim_trips))
        };

    let mut unsupported_reasons: Vec<String> = Vec::new();
    let mut final_trips: Vec<SymExpr> = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (_, trip, _) = infer_trip_count_for_loop(
            lp,
            &sliced_prog,
            &ssa_sym,
            &ssa_bool,
            loop_trip_overrides[idx],
        );
        final_trips.push(trip);
    }

    let block_guards =
        compute_block_guards(&sliced_prog, &dom, &pdom, &loop_forest, &ssa_sym, &ssa_bool);

    let rpo_index: BTreeMap<BlockId, usize> =
        dom.rpo.iter().enumerate().map(|(i, &b)| (b, i)).collect();
    let first_loop_rpo = loop_forest
        .loops
        .first()
        .and_then(|lp| rpo_index.get(&lp.header).copied());

    let mut mem_ops: Vec<LoweredMemOp> = Vec::new();
    let mut sync_ops: Vec<LoweredSyncOp> = Vec::new();
    let mut lifecycle_ops: Vec<LoweredLifecycleOp> = Vec::new();
    let mut cast_obligations: Vec<LoweredCastObligation> = Vec::new();
    let mut uses_global_barrier = false;
    let mut prologue_signals = 0i64;
    let mut epilogue_waits = 0i64;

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

        let bb_guard = map_guard_or_true(&block_guards, bb);
        if bb_guard == BoolExpr::Lit(false) {
            continue;
        }

        for inst in &sliced_prog.blocks[bb].insts {
            match inst {
                CfgInst::CastCheck {
                    site,
                    expr,
                    bits,
                    signed,
                    inst_guard,
                    ..
                } => {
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
                        site: site.clone(),
                        expr: ne,
                        bits: *bits,
                        signed: *signed,
                        guard: full_g,
                        active_loops: active_loops.clone(),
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
                        value_expr
                            .as_ref()
                            .map(|ve| normalize_val(ve, &ssa_sym, &ssa_bool, &ssa_val, 0))
                    } else if matches!(value_expr, Some(ValueExpr::Const(_))) {
                        value_expr.clone()
                    } else {
                        None
                    };
                    mem_ops.push(LoweredMemOp {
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
                    let ig = normalize_bool(inst_guard, &ssa_sym, &ssa_bool, 0);
                    let n_slot = slot_index
                        .as_ref()
                        .map(|si| normalize_sym(si, &ssa_sym, &ssa_bool, 0));
                    if let Some(ref si_e) = n_slot {
                        for &lp_i in &active_loops {
                            let iv_n = &loop_forest.loops[lp_i].iv_name;
                            detect_expr_stage_modulus(si_e, iv_n, &mut loop_stage_mods[lp_i]);
                        }
                    }
                    if phase == PhaseTag::Prologue && *kind == kverify_ir::cfg::SyncKind::Signal {
                        prologue_signals += 1;
                    }
                    if phase == PhaseTag::Epilogue && *kind == kverify_ir::cfg::SyncKind::Wait {
                        epilogue_waits += 1;
                    }
                    sync_ops.push(LoweredSyncOp {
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
                        guard: BoolExpr::and(bb_guard.clone(), ig),
                    });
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
                        guard: full_g,
                    });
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
                _ => {}
            }
        }
    }

    let mut loops: Vec<LoopDimension> = Vec::with_capacity(loop_forest.loops.len());
    for (idx, lp) in loop_forest.loops.iter().enumerate() {
        let (lb, trip, step) = infer_trip_count_for_loop(
            lp,
            &sliced_prog,
            &ssa_sym,
            &ssa_bool,
            loop_trip_overrides[idx],
        );
        let stage_mod = loop_stage_mods[idx].max(1);
        loops.push(LoopDimension {
            loop_idx: idx,
            header: lp.header,
            depth: lp.depth,
            parent_loop: lp.parent,
            iv_name: lp.iv_name.clone(),
            lower_bound: lb,
            trip_count: trip,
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

    AnalyzedKernel {
        name: sliced_prog.name.clone(),
        frontend: sliced_prog.frontend.clone(),
        units_used: sliced_prog.units_used.clone(),
        loops,
        prologue_peel_depth: prologue_signals,
        epilogue_drain_depth: epilogue_waits,
        mem_ops,
        sync_ops,
        lifecycle_ops,
        cast_obligations,
        uses_global_barrier,
        unsupported_reasons,
        slice_stats,
    }
}
