use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn from_token(tok: &str) -> Result<CmpOp, String> {
        match tok {
            "==" | "eq" | "equ" => Ok(CmpOp::Eq),
            "!=" | "ne" | "neu" => Ok(CmpOp::Ne),
            "<" | "lt" | "ltu" | "slt" | "ult" | "lo" => Ok(CmpOp::Lt),
            "<=" | "le" | "leu" | "sle" | "ule" | "ls" => Ok(CmpOp::Le),
            ">" | "gt" | "gtu" | "sgt" | "ugt" | "hi" => Ok(CmpOp::Gt),
            ">=" | "ge" | "geu" | "sge" | "uge" | "hs" => Ok(CmpOp::Ge),
            _ => Err(format!("Unsupported comparison token '{}'", tok)),
        }
    }

    pub fn as_smt(&self) -> &'static str {
        match self {
            CmpOp::Eq => "=",
            CmpOp::Ne => "distinct",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }

    pub fn negate(&self) -> CmpOp {
        match self {
            CmpOp::Eq => CmpOp::Ne,
            CmpOp::Ne => CmpOp::Eq,
            CmpOp::Lt => CmpOp::Ge,
            CmpOp::Le => CmpOp::Gt,
            CmpOp::Gt => CmpOp::Le,
            CmpOp::Ge => CmpOp::Lt,
        }
    }

    pub fn flip(&self) -> CmpOp {
        match self {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SymExpr {
    Const(i64),
    Var(String),
    Add(Box<SymExpr>, Box<SymExpr>),
    Sub(Box<SymExpr>, Box<SymExpr>),
    Mul(Box<SymExpr>, Box<SymExpr>),
    FloorDiv(Box<SymExpr>, i64),
    CeilDiv(Box<SymExpr>, i64),
    Mod(Box<SymExpr>, i64),
    SymDiv(Box<SymExpr>, Box<SymExpr>),
    SymMod(Box<SymExpr>, Box<SymExpr>),
    AlignUp(Box<SymExpr>, i64),
    BitAnd(Box<SymExpr>, Box<SymExpr>),
    BitOr(Box<SymExpr>, Box<SymExpr>),
    BitXor(Box<SymExpr>, Box<SymExpr>),
    BitShl(Box<SymExpr>, Box<SymExpr>),
    BitShr(Box<SymExpr>, Box<SymExpr>),
    NarrowCast {
        expr: Box<SymExpr>,
        bits: u32,
        signed: bool,
        site: String,
    },
    UninterpretedLoad {
        tensor: String,
        index: Box<SymExpr>,
    },
    Ite {
        cond: Box<BoolExpr>,
        then_val: Box<SymExpr>,
        else_val: Box<SymExpr>,
    },
    UnknownVal(String),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BoolExpr {
    Lit(bool),
    Var(String),
    Cmp {
        op: CmpOp,
        lhs: Box<SymExpr>,
        rhs: Box<SymExpr>,
    },
    And(Box<BoolExpr>, Box<BoolExpr>),
    Or(Box<BoolExpr>, Box<BoolExpr>),
    Not(Box<BoolExpr>),
    Xor(Box<BoolExpr>, Box<BoolExpr>),
    UnknownPred(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueExpr {
    Input {
        tensor: String,
        byte_offset: SymExpr,
    },
    Var(String),
    Const(String),
    FromInt(SymExpr),
    Unary {
        op: String,
        arg: Box<ValueExpr>,
    },
    Binary {
        op: String,
        lhs: Box<ValueExpr>,
        rhs: Box<ValueExpr>,
        commutative: bool,
    },
    Select {
        cond: String,
        then_val: Box<ValueExpr>,
        else_val: Box<ValueExpr>,
    },
}

impl SymExpr {
    pub fn c(v: i64) -> SymExpr {
        SymExpr::Const(v)
    }

    pub fn v(name: &str) -> SymExpr {
        SymExpr::Var(name.to_string())
    }

    pub fn add(a: SymExpr, b: SymExpr) -> SymExpr {
        match (&a, &b) {
            (SymExpr::Const(0), _) => b,
            (_, SymExpr::Const(0)) => a,
            (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_add(*y)),
            _ => SymExpr::Add(Box::new(a), Box::new(b)),
        }
    }

    pub fn sub(a: SymExpr, b: SymExpr) -> SymExpr {
        if let Some(u) = a.first_unknown().or_else(|| b.first_unknown()) {
            return SymExpr::UnknownVal(u.to_string());
        }
        match (&a, &b) {
            (_, SymExpr::Const(0)) => a,
            (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_sub(*y)),
            _ if a == b => SymExpr::Const(0),
            _ => SymExpr::Sub(Box::new(a), Box::new(b)),
        }
    }

    pub fn mul(a: SymExpr, b: SymExpr) -> SymExpr {
        if let Some(u) = a.first_unknown().or_else(|| b.first_unknown()) {
            return SymExpr::UnknownVal(u.to_string());
        }
        match (&a, &b) {
            (SymExpr::Const(0), _) | (_, SymExpr::Const(0)) => SymExpr::Const(0),
            (SymExpr::Const(1), _) => b,
            (_, SymExpr::Const(1)) => a,
            (SymExpr::Const(x), SymExpr::Const(y)) => SymExpr::Const(x.saturating_mul(*y)),
            _ => SymExpr::Mul(Box::new(a), Box::new(b)),
        }
    }

    pub fn first_unknown(&self) -> Option<&str> {
        match self {
            SymExpr::UnknownVal(s) => Some(s.as_str()),
            SymExpr::Const(_) | SymExpr::Var(_) => None,
            SymExpr::Add(l, r)
            | SymExpr::Sub(l, r)
            | SymExpr::Mul(l, r)
            | SymExpr::SymDiv(l, r)
            | SymExpr::SymMod(l, r)
            | SymExpr::BitAnd(l, r)
            | SymExpr::BitOr(l, r)
            | SymExpr::BitXor(l, r)
            | SymExpr::BitShl(l, r)
            | SymExpr::BitShr(l, r) => l.first_unknown().or_else(|| r.first_unknown()),
            SymExpr::FloorDiv(n, _)
            | SymExpr::CeilDiv(n, _)
            | SymExpr::Mod(n, _)
            | SymExpr::AlignUp(n, _) => n.first_unknown(),
            SymExpr::NarrowCast { expr, .. } => expr.first_unknown(),
            SymExpr::UninterpretedLoad { index, .. } => index.first_unknown(),
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
            } => cond
                .first_unknown()
                .or_else(|| then_val.first_unknown())
                .or_else(|| else_val.first_unknown()),
        }
    }

    pub fn align_up(a: SymExpr, align: i64) -> SymExpr {
        if align <= 1 {
            return a;
        }
        if let SymExpr::Const(v) = a {
            let rem = v.rem_euclid(align);
            if rem == 0 {
                return SymExpr::Const(v);
            }
            return SymExpr::Const(v + (align - rem));
        }
        SymExpr::AlignUp(Box::new(a), align)
    }

    pub fn strip_narrow(&self) -> &SymExpr {
        match self {
            SymExpr::NarrowCast { expr, .. } => expr.strip_narrow(),
            other => other,
        }
    }
}

fn collect_affine_const_parts(
    expr: &SymExpr,
    sign: i64,
    terms: &mut Vec<SymExpr>,
    c_acc: &mut i64,
) {
    match expr.strip_narrow() {
        SymExpr::Const(v) => {
            *c_acc = c_acc.saturating_add(sign.saturating_mul(*v));
        }
        SymExpr::Add(l, r) => {
            collect_affine_const_parts(l, sign, terms, c_acc);
            collect_affine_const_parts(r, sign, terms, c_acc);
        }
        SymExpr::Sub(l, r) => {
            collect_affine_const_parts(l, sign, terms, c_acc);
            collect_affine_const_parts(r, -sign, terms, c_acc);
        }
        other => {
            if sign >= 0 {
                terms.push(other.clone());
            } else {
                terms.push(SymExpr::mul(SymExpr::Const(-1), other.clone()));
            }
        }
    }
}

pub fn split_affine_base_and_const(expr: &SymExpr) -> (SymExpr, i64) {
    let mut terms = Vec::new();
    let mut c_acc = 0i64;
    collect_affine_const_parts(expr, 1, &mut terms, &mut c_acc);
    if terms.is_empty() {
        return (SymExpr::Const(0), c_acc);
    }
    let mut iter = terms.into_iter();
    let first = match iter.next() {
        Some(f) => f,
        None => return (SymExpr::Const(0), c_acc),
    };
    let base = iter.fold(first, SymExpr::add);
    (base, c_acc)
}

fn collect_linear_monomials(
    expr: &SymExpr,
    coeff: i128,
    monos: &mut std::collections::BTreeMap<String, (SymExpr, i128)>,
    c_acc: &mut i128,
) -> Option<()> {
    match expr.strip_narrow() {
        SymExpr::Const(v) => {
            *c_acc = c_acc.checked_add(coeff.checked_mul(i128::from(*v))?)?;
            Some(())
        }
        SymExpr::Add(l, r) => {
            collect_linear_monomials(l, coeff, monos, c_acc)?;
            collect_linear_monomials(r, coeff, monos, c_acc)
        }
        SymExpr::Sub(l, r) => {
            collect_linear_monomials(l, coeff, monos, c_acc)?;
            collect_linear_monomials(r, coeff.checked_neg()?, monos, c_acc)
        }
        SymExpr::Mul(l, r) => match (l.strip_narrow(), r.strip_narrow()) {
            (SymExpr::Const(k), sub) | (sub, SymExpr::Const(k)) => {
                collect_linear_monomials(sub, coeff.checked_mul(i128::from(*k))?, monos, c_acc)
            }
            _ => {
                let stripped = expr.strip_narrow().clone();
                let key = format!("{:?}", stripped);
                let entry = monos.entry(key).or_insert((stripped, 0));
                entry.1 = entry.1.checked_add(coeff)?;
                Some(())
            }
        },
        other => {
            let stripped = other.clone();
            let key = format!("{:?}", stripped);
            let entry = monos.entry(key).or_insert((stripped, 0));
            entry.1 = entry.1.checked_add(coeff)?;
            Some(())
        }
    }
}

pub fn cancel_affine_difference(a: &SymExpr, b: &SymExpr) -> SymExpr {
    let mut monos = std::collections::BTreeMap::new();
    let mut c_acc = 0i128;
    if collect_linear_monomials(a, 1, &mut monos, &mut c_acc).is_none()
        || collect_linear_monomials(b, -1, &mut monos, &mut c_acc).is_none()
    {
        return SymExpr::sub(a.clone(), b.clone());
    }
    let Ok(c_i64) = i64::try_from(c_acc) else {
        return SymExpr::sub(a.clone(), b.clone());
    };
    let mut acc: Option<SymExpr> = None;
    for (_, (term_e, coeff)) in monos {
        if coeff == 0 {
            continue;
        }
        let Ok(k_i64) = i64::try_from(coeff) else {
            return SymExpr::sub(a.clone(), b.clone());
        };
        let piece = if k_i64 == 1 {
            term_e
        } else {
            SymExpr::mul(SymExpr::Const(k_i64), term_e)
        };
        acc = Some(match acc {
            None => piece,
            Some(prev) => SymExpr::add(prev, piece),
        });
    }
    match acc {
        None => SymExpr::Const(c_i64),
        Some(e) if c_i64 == 0 => e,
        Some(e) => SymExpr::add(e, SymExpr::Const(c_i64)),
    }
}

impl BoolExpr {
    pub fn cmp(op: CmpOp, lhs: SymExpr, rhs: SymExpr) -> BoolExpr {
        if let (SymExpr::Const(a), SymExpr::Const(b)) = (&lhs, &rhs) {
            let v = match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::Lt => a < b,
                CmpOp::Le => a <= b,
                CmpOp::Gt => a > b,
                CmpOp::Ge => a >= b,
            };
            return BoolExpr::Lit(v);
        }
        BoolExpr::Cmp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn and(a: BoolExpr, b: BoolExpr) -> BoolExpr {
        match (&a, &b) {
            (BoolExpr::Lit(false), _) | (_, BoolExpr::Lit(false)) => BoolExpr::Lit(false),
            (BoolExpr::Lit(true), _) => b,
            (_, BoolExpr::Lit(true)) => a,
            _ if a == b => a,
            _ => BoolExpr::And(Box::new(a), Box::new(b)),
        }
    }

    pub fn or(a: BoolExpr, b: BoolExpr) -> BoolExpr {
        match (&a, &b) {
            (BoolExpr::Lit(true), _) | (_, BoolExpr::Lit(true)) => BoolExpr::Lit(true),
            (BoolExpr::Lit(false), _) => b,
            (_, BoolExpr::Lit(false)) => a,
            _ if a == b => a,
            _ => BoolExpr::Or(Box::new(a), Box::new(b)),
        }
    }

    pub fn not(a: BoolExpr) -> BoolExpr {
        match a {
            BoolExpr::Lit(v) => BoolExpr::Lit(!v),
            BoolExpr::Not(inner) => *inner,
            BoolExpr::Cmp { op, lhs, rhs } => BoolExpr::Cmp {
                op: op.negate(),
                lhs,
                rhs,
            },
            other => BoolExpr::Not(Box::new(other)),
        }
    }

    pub fn first_unknown(&self) -> Option<&str> {
        match self {
            BoolExpr::UnknownPred(s) => Some(s.as_str()),
            BoolExpr::Lit(_) | BoolExpr::Var(_) => None,
            BoolExpr::Cmp { lhs, rhs, .. } => lhs.first_unknown().or_else(|| rhs.first_unknown()),
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
                l.first_unknown().or_else(|| r.first_unknown())
            }
            BoolExpr::Not(a) => a.first_unknown(),
        }
    }
}

pub fn collect_unknowns_sym(expr: &SymExpr, out: &mut Vec<String>) {
    match expr {
        SymExpr::UnknownVal(s) => {
            let msg = format!("Unsupported symbolic value in active slice: {}", s);
            if !out.contains(&msg) {
                out.push(msg);
            }
        }
        SymExpr::Const(_) | SymExpr::Var(_) => {}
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
            collect_unknowns_sym(l, out);
            collect_unknowns_sym(r, out);
        }
        SymExpr::FloorDiv(n, _)
        | SymExpr::CeilDiv(n, _)
        | SymExpr::Mod(n, _)
        | SymExpr::AlignUp(n, _) => {
            collect_unknowns_sym(n, out);
        }
        SymExpr::NarrowCast { expr: inner, .. } => collect_unknowns_sym(inner, out),
        SymExpr::UninterpretedLoad { index, .. } => collect_unknowns_sym(index, out),
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            collect_unknowns_bool(cond, out);
            collect_unknowns_sym(then_val, out);
            collect_unknowns_sym(else_val, out);
        }
    }
}

pub fn collect_unknowns_bool(bexpr: &BoolExpr, out: &mut Vec<String>) {
    match bexpr {
        BoolExpr::UnknownPred(s) => {
            let msg = format!("Unsupported predicate expression in active slice: {}", s);
            if !out.contains(&msg) {
                out.push(msg);
            }
        }
        BoolExpr::Lit(_) | BoolExpr::Var(_) => {}
        BoolExpr::Cmp { lhs, rhs, .. } => {
            collect_unknowns_sym(lhs, out);
            collect_unknowns_sym(rhs, out);
        }
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
            collect_unknowns_bool(l, out);
            collect_unknowns_bool(r, out);
        }
        BoolExpr::Not(a) => collect_unknowns_bool(a, out),
    }
}

pub fn collect_unknowns_val(val: &ValueExpr, out: &mut Vec<String>) {
    match val {
        ValueExpr::Input { byte_offset, .. } => collect_unknowns_sym(byte_offset, out),
        ValueExpr::FromInt(se) => collect_unknowns_sym(se, out),
        ValueExpr::Var(_) | ValueExpr::Const(_) => {}
        ValueExpr::Unary { arg, .. } => collect_unknowns_val(arg, out),
        ValueExpr::Binary { lhs, rhs, .. } => {
            collect_unknowns_val(lhs, out);
            collect_unknowns_val(rhs, out);
        }
        ValueExpr::Select {
            then_val, else_val, ..
        } => {
            collect_unknowns_val(then_val, out);
            collect_unknowns_val(else_val, out);
        }
    }
}

pub fn subst_sym(expr: &SymExpr, target: &str, replacement: &SymExpr) -> SymExpr {
    match expr {
        SymExpr::Const(v) => SymExpr::Const(*v),
        SymExpr::Var(n) => {
            if n == target {
                replacement.clone()
            } else {
                SymExpr::Var(n.clone())
            }
        }
        SymExpr::Add(l, r) => SymExpr::add(
            subst_sym(l, target, replacement),
            subst_sym(r, target, replacement),
        ),
        SymExpr::Sub(l, r) => SymExpr::sub(
            subst_sym(l, target, replacement),
            subst_sym(r, target, replacement),
        ),
        SymExpr::Mul(l, r) => SymExpr::mul(
            subst_sym(l, target, replacement),
            subst_sym(r, target, replacement),
        ),
        SymExpr::FloorDiv(n, d) => {
            SymExpr::FloorDiv(Box::new(subst_sym(n, target, replacement)), *d)
        }
        SymExpr::CeilDiv(n, d) => SymExpr::CeilDiv(Box::new(subst_sym(n, target, replacement)), *d),
        SymExpr::Mod(n, d) => SymExpr::Mod(Box::new(subst_sym(n, target, replacement)), *d),
        SymExpr::SymDiv(l, r) => SymExpr::SymDiv(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::SymMod(l, r) => SymExpr::SymMod(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::AlignUp(e, a) => SymExpr::align_up(subst_sym(e, target, replacement), *a),
        SymExpr::BitAnd(l, r) => SymExpr::BitAnd(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::BitOr(l, r) => SymExpr::BitOr(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::BitXor(l, r) => SymExpr::BitXor(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::BitShl(l, r) => SymExpr::BitShl(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::BitShr(l, r) => SymExpr::BitShr(
            Box::new(subst_sym(l, target, replacement)),
            Box::new(subst_sym(r, target, replacement)),
        ),
        SymExpr::NarrowCast {
            expr: inner,
            bits,
            signed,
            site,
        } => SymExpr::NarrowCast {
            expr: Box::new(subst_sym(inner, target, replacement)),
            bits: *bits,
            signed: *signed,
            site: site.clone(),
        },
        SymExpr::UninterpretedLoad { tensor, index } => SymExpr::UninterpretedLoad {
            tensor: tensor.clone(),
            index: Box::new(subst_sym(index, target, replacement)),
        },
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => SymExpr::Ite {
            cond: Box::new(subst_bool(cond, target, replacement)),
            then_val: Box::new(subst_sym(then_val, target, replacement)),
            else_val: Box::new(subst_sym(else_val, target, replacement)),
        },
        SymExpr::UnknownVal(s) => SymExpr::UnknownVal(s.clone()),
    }
}

pub fn subst_bool(bexpr: &BoolExpr, target: &str, replacement: &SymExpr) -> BoolExpr {
    match bexpr {
        BoolExpr::Lit(v) => BoolExpr::Lit(*v),
        BoolExpr::Var(n) => BoolExpr::Var(n.clone()),
        BoolExpr::Cmp { op, lhs, rhs } => BoolExpr::Cmp {
            op: *op,
            lhs: Box::new(subst_sym(lhs, target, replacement)),
            rhs: Box::new(subst_sym(rhs, target, replacement)),
        },
        BoolExpr::And(l, r) => BoolExpr::and(
            subst_bool(l, target, replacement),
            subst_bool(r, target, replacement),
        ),
        BoolExpr::Or(l, r) => BoolExpr::or(
            subst_bool(l, target, replacement),
            subst_bool(r, target, replacement),
        ),
        BoolExpr::Not(a) => BoolExpr::not(subst_bool(a, target, replacement)),
        BoolExpr::Xor(l, r) => BoolExpr::Xor(
            Box::new(subst_bool(l, target, replacement)),
            Box::new(subst_bool(r, target, replacement)),
        ),
        BoolExpr::UnknownPred(s) => BoolExpr::UnknownPred(s.clone()),
    }
}

pub fn collect_sym_vars(expr: &SymExpr, out: &mut BTreeSet<String>) {
    match expr {
        SymExpr::Const(_) | SymExpr::UnknownVal(_) => {}
        SymExpr::Var(n) => {
            out.insert(n.clone());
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
            collect_sym_vars(l, out);
            collect_sym_vars(r, out);
        }
        SymExpr::FloorDiv(n, _)
        | SymExpr::CeilDiv(n, _)
        | SymExpr::Mod(n, _)
        | SymExpr::AlignUp(n, _) => collect_sym_vars(n, out),
        SymExpr::NarrowCast { expr: inner, .. } => collect_sym_vars(inner, out),
        SymExpr::UninterpretedLoad { index, .. } => collect_sym_vars(index, out),
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            collect_bool_vars(cond, out);
            collect_sym_vars(then_val, out);
            collect_sym_vars(else_val, out);
        }
    }
}

pub fn collect_bool_vars(bexpr: &BoolExpr, out: &mut BTreeSet<String>) {
    match bexpr {
        BoolExpr::Lit(_) | BoolExpr::UnknownPred(_) => {}
        BoolExpr::Var(n) => {
            out.insert(n.clone());
        }
        BoolExpr::Cmp { lhs, rhs, .. } => {
            collect_sym_vars(lhs, out);
            collect_sym_vars(rhs, out);
        }
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
            collect_bool_vars(l, out);
            collect_bool_vars(r, out);
        }
        BoolExpr::Not(a) => collect_bool_vars(a, out),
    }
}

pub fn collect_sym_divisors(expr: &SymExpr, out: &mut BTreeSet<i64>) {
    match expr {
        SymExpr::FloorDiv(n, d) | SymExpr::CeilDiv(n, d) | SymExpr::Mod(n, d) => {
            if *d > 1 {
                out.insert(*d);
            }
            collect_sym_divisors(n, out);
        }
        SymExpr::AlignUp(e, a) => {
            if *a > 1 {
                out.insert(*a);
            }
            collect_sym_divisors(e, out);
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
            collect_sym_divisors(l, out);
            collect_sym_divisors(r, out);
        }
        SymExpr::NarrowCast { expr: inner, .. } => collect_sym_divisors(inner, out),
        SymExpr::UninterpretedLoad { index, .. } => collect_sym_divisors(index, out),
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            collect_bool_divisors(cond, out);
            collect_sym_divisors(then_val, out);
            collect_sym_divisors(else_val, out);
        }
        SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_) => {}
    }
}

pub fn collect_bool_divisors(bexpr: &BoolExpr, out: &mut BTreeSet<i64>) {
    match bexpr {
        BoolExpr::Cmp { lhs, rhs, .. } => {
            collect_sym_divisors(lhs, out);
            collect_sym_divisors(rhs, out);
        }
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
            collect_bool_divisors(l, out);
            collect_bool_divisors(r, out);
        }
        BoolExpr::Not(a) => collect_bool_divisors(a, out),
        BoolExpr::Lit(_) | BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => {}
    }
}

pub fn eval_const_sym(expr: &SymExpr) -> Option<i64> {
    match expr {
        SymExpr::Const(v) => Some(*v),
        SymExpr::Add(l, r) => Some(eval_const_sym(l)?.checked_add(eval_const_sym(r)?)?),
        SymExpr::Sub(l, r) => Some(eval_const_sym(l)?.checked_sub(eval_const_sym(r)?)?),
        SymExpr::Mul(l, r) => Some(eval_const_sym(l)?.checked_mul(eval_const_sym(r)?)?),
        SymExpr::FloorDiv(n, d) if *d > 0 => Some(eval_const_sym(n)?.div_euclid(*d)),
        SymExpr::CeilDiv(n, d) if *d > 0 => {
            let v = eval_const_sym(n)?;
            Some((v + d - 1).div_euclid(*d))
        }
        SymExpr::Mod(n, d) if *d > 0 => Some(eval_const_sym(n)?.rem_euclid(*d)),
        SymExpr::SymDiv(l, r) => {
            let rv = eval_const_sym(r)?;
            if rv > 0 {
                Some(eval_const_sym(l)?.div_euclid(rv))
            } else {
                None
            }
        }
        SymExpr::SymMod(l, r) => {
            let rv = eval_const_sym(r)?;
            if rv > 0 {
                Some(eval_const_sym(l)?.rem_euclid(rv))
            } else {
                None
            }
        }
        SymExpr::AlignUp(e, a) if *a > 0 => {
            let v = eval_const_sym(e)?;
            let rem = v.rem_euclid(*a);
            Some(if rem == 0 { v } else { v + (*a - rem) })
        }
        SymExpr::BitAnd(l, r) => Some(eval_const_sym(l)? & eval_const_sym(r)?),
        SymExpr::BitOr(l, r) => Some(eval_const_sym(l)? | eval_const_sym(r)?),
        SymExpr::BitXor(l, r) => Some(eval_const_sym(l)? ^ eval_const_sym(r)?),
        SymExpr::BitShl(l, r) => {
            let lv = eval_const_sym(l)?;
            let rv = eval_const_sym(r)?;
            if !(0..63).contains(&rv) {
                Some(0)
            } else {
                Some(lv.wrapping_shl(rv as u32))
            }
        }
        SymExpr::BitShr(l, r) => {
            let lv = eval_const_sym(l)?;
            let rv = eval_const_sym(r)?;
            if !(0..63).contains(&rv) {
                Some(0)
            } else if lv >= 0 {
                Some(lv >> (rv as u32))
            } else {
                None
            }
        }
        SymExpr::NarrowCast { expr: inner, .. } => eval_const_sym(inner),
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            if eval_const_bool(cond)? {
                eval_const_sym(then_val)
            } else {
                eval_const_sym(else_val)
            }
        }
        _ => None,
    }
}

pub fn eval_const_bool(bexpr: &BoolExpr) -> Option<bool> {
    match bexpr {
        BoolExpr::Lit(b) => Some(*b),
        BoolExpr::Var(_) => None,
        BoolExpr::Not(a) => Some(!eval_const_bool(a)?),
        BoolExpr::And(l, r) => {
            let lv = eval_const_bool(l);
            if lv == Some(false) {
                return Some(false);
            }
            let rv = eval_const_bool(r);
            if rv == Some(false) {
                return Some(false);
            }
            Some(lv? && rv?)
        }
        BoolExpr::Or(l, r) => {
            let lv = eval_const_bool(l);
            if lv == Some(true) {
                return Some(true);
            }
            let rv = eval_const_bool(r);
            if rv == Some(true) {
                return Some(true);
            }
            Some(lv? || rv?)
        }
        BoolExpr::Xor(l, r) => Some(eval_const_bool(l)? ^ eval_const_bool(r)?),
        BoolExpr::Cmp { op, lhs, rhs } => {
            let l = eval_const_sym(lhs)?;
            let r = eval_const_sym(rhs)?;
            Some(match op {
                CmpOp::Eq => l == r,
                CmpOp::Ne => l != r,
                CmpOp::Lt => l < r,
                CmpOp::Le => l <= r,
                CmpOp::Gt => l > r,
                CmpOp::Ge => l >= r,
            })
        }
        BoolExpr::UnknownPred(_) => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprTok {
    Int(i64),
    Ident(String),
    Plus,
    Minus,
    Star,
    FloorSlash,
    Percent,
    LParen,
    RParen,
    Comma,
}

fn tokenize_contract_expr(input: &str) -> Result<Vec<ExprTok>, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut toks = Vec::new();
    while pos < bytes.len() {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let s = std::str::from_utf8(&bytes[start..pos]).map_err(|_| "Bad UTF-8".to_string())?;
            let v = match s.parse::<i64>() {
                Ok(iv) => iv,
                Err(_) => s
                    .parse::<u64>()
                    .map(|uv| uv as i64)
                    .map_err(|_| format!("Invalid integer '{}' in contract expr", s))?,
            };
            toks.push(ExprTok::Int(v));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = pos;
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let s = std::str::from_utf8(&bytes[start..pos]).map_err(|_| "Bad UTF-8".to_string())?;
            toks.push(ExprTok::Ident(s.to_string()));
            continue;
        }
        match b {
            b'+' => {
                toks.push(ExprTok::Plus);
                pos += 1;
            }
            b'-' => {
                toks.push(ExprTok::Minus);
                pos += 1;
            }
            b'*' => {
                toks.push(ExprTok::Star);
                pos += 1;
            }
            b'%' => {
                toks.push(ExprTok::Percent);
                pos += 1;
            }
            b'(' => {
                toks.push(ExprTok::LParen);
                pos += 1;
            }
            b')' => {
                toks.push(ExprTok::RParen);
                pos += 1;
            }
            b',' => {
                toks.push(ExprTok::Comma);
                pos += 1;
            }
            b'/' => {
                if pos + 1 < bytes.len() && bytes[pos + 1] == b'/' {
                    toks.push(ExprTok::FloorSlash);
                    pos += 2;
                } else {
                    toks.push(ExprTok::FloorSlash);
                    pos += 1;
                }
            }
            _ => {
                return Err(format!(
                    "Unexpected character '{}' in contract expression '{}'",
                    b as char, input
                ))
            }
        }
    }
    Ok(toks)
}

struct ContractParser {
    toks: Vec<ExprTok>,
    pos: usize,
}

impl ContractParser {
    fn peek(&self) -> Option<&ExprTok> {
        self.toks.get(self.pos)
    }

    fn parse_add_sub(&mut self) -> Result<SymExpr, String> {
        let mut lhs = self.parse_mul_div()?;
        while let Some(tok) = self.peek() {
            match tok {
                ExprTok::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div()?;
                    lhs = SymExpr::add(lhs, rhs);
                }
                ExprTok::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div()?;
                    lhs = SymExpr::sub(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<SymExpr, String> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                ExprTok::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = SymExpr::mul(lhs, rhs);
                }
                ExprTok::FloorSlash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    match rhs {
                        SymExpr::Const(d) if d > 0 => {
                            lhs = SymExpr::FloorDiv(Box::new(lhs), d);
                        }
                        _ => {
                            return Err(
                                "Floor division requires positive constant divisor".to_string()
                            );
                        }
                    }
                }
                ExprTok::Percent => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    match rhs {
                        SymExpr::Const(d) if d > 0 => {
                            lhs = SymExpr::Mod(Box::new(lhs), d);
                        }
                        _ => {
                            return Err("Modulo requires positive constant divisor".to_string());
                        }
                    }
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<SymExpr, String> {
        if self.peek() == Some(&ExprTok::Minus) {
            self.pos += 1;
            let inner = self.parse_unary()?;
            if let SymExpr::Const(v) = inner {
                return Ok(SymExpr::Const(-v));
            }
            return Ok(SymExpr::sub(SymExpr::Const(0), inner));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<SymExpr, String> {
        let tok = self
            .peek()
            .cloned()
            .ok_or_else(|| "Unexpected end of contract expression".to_string())?;
        match tok {
            ExprTok::Int(v) => {
                self.pos += 1;
                Ok(SymExpr::Const(v))
            }
            ExprTok::LParen => {
                self.pos += 1;
                let inner = self.parse_add_sub()?;
                if self.peek() != Some(&ExprTok::RParen) {
                    return Err("Missing closing ')' in contract expression".to_string());
                }
                self.pos += 1;
                Ok(inner)
            }
            ExprTok::Ident(name) => {
                self.pos += 1;
                if self.peek() == Some(&ExprTok::LParen) {
                    self.pos += 1;
                    let arg0 = self.parse_add_sub()?;
                    if self.peek() != Some(&ExprTok::Comma) {
                        return Err(format!("Expected ',' in call to '{}'", name));
                    }
                    self.pos += 1;
                    let arg1 = self.parse_add_sub()?;
                    if self.peek() != Some(&ExprTok::RParen) {
                        return Err(format!("Expected ')' in call to '{}'", name));
                    }
                    self.pos += 1;
                    match name.as_str() {
                        "cdiv" => match arg1 {
                            SymExpr::Const(d) if d > 0 => Ok(SymExpr::CeilDiv(Box::new(arg0), d)),
                            _ => Err("cdiv requires positive constant divisor".to_string()),
                        },
                        "align_up" => match arg1 {
                            SymExpr::Const(a) if a > 0 => Ok(SymExpr::align_up(arg0, a)),
                            _ => Err("align_up requires positive constant alignment".to_string()),
                        },
                        "min" => Ok(SymExpr::Ite {
                            cond: Box::new(BoolExpr::Cmp {
                                op: CmpOp::Le,
                                lhs: Box::new(arg0.clone()),
                                rhs: Box::new(arg1.clone()),
                            }),
                            then_val: Box::new(arg0),
                            else_val: Box::new(arg1),
                        }),
                        "max" => Ok(SymExpr::Ite {
                            cond: Box::new(BoolExpr::Cmp {
                                op: CmpOp::Ge,
                                lhs: Box::new(arg0.clone()),
                                rhs: Box::new(arg1.clone()),
                            }),
                            then_val: Box::new(arg0),
                            else_val: Box::new(arg1),
                        }),
                        _ => Err(format!("Unsupported contract function '{}'", name)),
                    }
                } else {
                    Ok(SymExpr::Var(name))
                }
            }
            _ => Err(format!("Unexpected token {:?} in contract expression", tok)),
        }
    }
}

pub fn parse_contract_expr(input: &str) -> Result<SymExpr, String> {
    let toks = tokenize_contract_expr(input)?;
    let mut parser = ContractParser { toks, pos: 0 };
    let expr = parser.parse_add_sub()?;
    if parser.pos != parser.toks.len() {
        return Err(format!(
            "Trailing tokens in contract expression '{}'",
            input
        ));
    }
    Ok(expr)
}
