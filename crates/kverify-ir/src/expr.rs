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
            "==" | "eq" | "equ" | "oeq" | "ueq" => Ok(CmpOp::Eq),
            "!=" | "ne" | "neu" | "one" | "une" => Ok(CmpOp::Ne),
            "<" | "lt" | "ltu" | "slt" | "ult" | "lo" | "olt" | "ult_f" => Ok(CmpOp::Lt),
            "<=" | "le" | "leu" | "sle" | "ule" | "ls" | "ole" | "ule_f" => Ok(CmpOp::Le),
            ">" | "gt" | "gtu" | "sgt" | "ugt" | "hi" | "ogt" | "ugt_f" => Ok(CmpOp::Gt),
            ">=" | "ge" | "geu" | "sge" | "uge" | "hs" | "oge" | "uge_f" => Ok(CmpOp::Ge),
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
    SignedDiv(Box<SymExpr>, Box<SymExpr>),
    SignedRem(Box<SymExpr>, Box<SymExpr>),
    SymDiv(Box<SymExpr>, Box<SymExpr>),
    SymMod(Box<SymExpr>, Box<SymExpr>),
    AlignUp(Box<SymExpr>, i64),
    BitAnd(Box<SymExpr>, Box<SymExpr>),
    BitOr(Box<SymExpr>, Box<SymExpr>),
    BitXor(Box<SymExpr>, Box<SymExpr>),
    BitShl(Box<SymExpr>, Box<SymExpr>),
    BitShr(Box<SymExpr>, Box<SymExpr>),
    TruncBits {
        expr: Box<SymExpr>,
        bits: u32,
    },
    SignExt {
        expr: Box<SymExpr>,
        bits: u32,
    },
    ZeroExt {
        expr: Box<SymExpr>,
        bits: u32,
    },
    UninterpretedLoad {
        tensor: String,
        index: Box<SymExpr>,
        bits: u8,
        signed: bool,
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
    FpCmp {
        op: CmpOp,
        unordered_true: bool,
        lhs: Box<ValueExpr>,
        rhs: Box<ValueExpr>,
    },
    And(Box<BoolExpr>, Box<BoolExpr>),
    Or(Box<BoolExpr>, Box<BoolExpr>),
    Not(Box<BoolExpr>),
    Xor(Box<BoolExpr>, Box<BoolExpr>),
    UnknownPred(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReduceTopology {
    KnownBinaryTree,
    FixedUnknownImplTree,
    SerialLeftFold,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValueExpr {
    Input {
        tensor: String,
        byte_offset: SymExpr,
    },
    Var(String),
    F32(String),
    Bits {
        ty: String,
        width: u32,
        value: u64,
    },
    FromInt(SymExpr, u32, bool),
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
        cond_bool: Option<Box<BoolExpr>>,
        then_val: Box<ValueExpr>,
        else_val: Box<ValueExpr>,
    },
    Reduce {
        op: String,
        elem_count: i64,
        topology: ReduceTopology,
        arg: Box<ValueExpr>,
    },
}

impl ValueExpr {
    pub fn unary(self, op: &str) -> Self {
        Self::Unary {
            op: op.into(),
            arg: Box::new(self),
        }
    }
    pub fn integer_literal(text: &str, width: u32) -> Result<Self, String> {
        let clean = text.trim_end_matches('U');
        let n = match clean.strip_prefix("0x") {
            Some(h) => i128::from_str_radix(h, 16),
            None => clean.parse::<i128>(),
        }
        .map_err(|_| format!("Invalid integer literal {text}"))?;
        if !(1..=64).contains(&width) || n < -(1i128 << (width - 1)) || n >= 1i128 << width {
            return Err(format!("{text} outside i{width}"));
        }
        Ok(Self::Bits {
            ty: format!("I{width}"),
            width,
            value: n.rem_euclid(1i128 << width) as u64,
        })
    }

    pub fn int_to_f32(source: SymExpr, bits: u32, signed: bool) -> Self {
        let interpreted = if signed {
            SymExpr::sign_ext(source, bits)
        } else {
            SymExpr::zero_ext(source, bits)
        };
        Self::FromInt(interpreted, bits, signed)
    }

    pub fn extend_input(self, ty: &str) -> Self {
        match ty {
            "f16" | "half" => Self::Unary {
                op: "ext_f16".into(),
                arg: Box::new(self),
            },
            "bf16" | "bfloat" => Self::Unary {
                op: "ext_bf16".into(),
                arg: Box::new(self),
            },
            _ => self,
        }
    }
}

pub fn eval_trunc_bits_i128(val: i128, bits: u32) -> Option<i64> {
    if !(1..=64).contains(&bits) {
        return None;
    }
    let modulus = 1i128 << bits;
    let r = val.rem_euclid(modulus);
    i64::try_from(r).ok()
}

pub fn eval_sign_ext_i128(val: i128, bits: u32) -> Option<i64> {
    if bits == 0 || bits > 63 {
        if bits == 64 {
            return Some(val as i64);
        }
        return None;
    }
    let modulus = 1i128 << bits;
    let half = 1i128 << (bits - 1);
    let r = (val.rem_euclid(modulus) + half).rem_euclid(modulus) - half;
    i64::try_from(r).ok()
}

impl SymExpr {
    pub fn c(v: i64) -> SymExpr {
        SymExpr::Const(v)
    }

    pub fn eval_const_i64(&self) -> Option<i64> {
        eval_const_sym(self)
    }

    pub fn v(name: &str) -> SymExpr {
        SymExpr::Var(name.to_string())
    }

    pub fn shift_right(value: Self, shift: Self, bits: u32, signed: bool) -> Self {
        let Some(k) = shift
            .eval_const_i64()
            .filter(|k| (0..i64::from(bits)).contains(k))
        else {
            return Self::UnknownVal(format!("Unresolved or out-of-range i{bits} shift"));
        };
        let value = if signed {
            Self::sign_ext(value, bits)
        } else {
            Self::trunc_bits(value, bits)
        };
        let shifted = match k {
            0 => value,
            63 => Self::FloorDiv(Box::new(Self::FloorDiv(Box::new(value), 1i64 << 62)), 2),
            _ => Self::FloorDiv(Box::new(value), 1i64 << k),
        };
        shifted.eval_const_i64().map_or(shifted, Self::Const)
    }

    pub fn trunc_divmod(n: Self, d: Self, remainder: bool) -> Self {
        if let (Self::Const(a), Self::Const(b)) = (&n, &d) {
            let value = if remainder {
                a.checked_rem(*b)
            } else {
                a.checked_div(*b)
            };
            return value.map_or_else(
                || Self::UnknownVal("Undefined signed division".into()),
                Self::Const,
            );
        }
        if d == Self::Const(1) {
            return if remainder { Self::Const(0) } else { n };
        }
        if remainder {
            Self::SignedRem(Box::new(n), Box::new(d))
        } else {
            Self::SignedDiv(Box::new(n), Box::new(d))
        }
    }

    pub fn trunc_bits(expr: SymExpr, bits: u32) -> SymExpr {
        if let Some(u) = expr.first_unknown() {
            return SymExpr::UnknownVal(u.to_string());
        }
        if !(1..=64).contains(&bits) {
            return Self::UnknownVal(format!("Invalid integer width {bits}"));
        }
        if let SymExpr::Const(v) = expr {
            if let Some(folded) = eval_trunc_bits_i128(i128::from(v), bits) {
                return SymExpr::Const(folded);
            }
        }
        match expr {
            SymExpr::TruncBits {
                expr: inner,
                bits: inner_bits,
            }
            | SymExpr::ZeroExt {
                expr: inner,
                bits: inner_bits,
            } if inner_bits >= bits => SymExpr::TruncBits { expr: inner, bits },
            SymExpr::SignExt {
                expr: inner,
                bits: inner_bits,
            } if inner_bits >= bits => SymExpr::TruncBits { expr: inner, bits },
            other => SymExpr::TruncBits {
                expr: Box::new(other),
                bits,
            },
        }
    }

    pub fn zero_ext(expr: SymExpr, bits: u32) -> SymExpr {
        if let Some(u) = expr.first_unknown() {
            return SymExpr::UnknownVal(u.to_string());
        }
        if !(1..=64).contains(&bits) {
            return Self::UnknownVal(format!("Invalid integer width {bits}"));
        }
        if let SymExpr::Const(v) = expr {
            if let Some(folded) = eval_trunc_bits_i128(i128::from(v), bits) {
                return SymExpr::Const(folded);
            }
        }
        match expr {
            SymExpr::TruncBits {
                expr: inner,
                bits: inner_bits,
            }
            | SymExpr::ZeroExt {
                expr: inner,
                bits: inner_bits,
            } if inner_bits == bits => SymExpr::ZeroExt { expr: inner, bits },
            SymExpr::SignExt {
                expr: inner,
                bits: inner_bits,
            } if inner_bits == bits => SymExpr::ZeroExt { expr: inner, bits },
            other => SymExpr::ZeroExt {
                expr: Box::new(other),
                bits,
            },
        }
    }

    pub fn sign_ext(expr: SymExpr, bits: u32) -> SymExpr {
        if let Some(u) = expr.first_unknown() {
            return SymExpr::UnknownVal(u.to_string());
        }
        if !(1..=64).contains(&bits) {
            return Self::UnknownVal(format!("Invalid integer width {bits}"));
        }
        if let SymExpr::Const(v) = expr {
            if let Some(folded) = eval_sign_ext_i128(i128::from(v), bits) {
                return SymExpr::Const(folded);
            }
        }
        match expr {
            SymExpr::TruncBits {
                expr: inner,
                bits: inner_bits,
            }
            | SymExpr::ZeroExt {
                expr: inner,
                bits: inner_bits,
            }
            | SymExpr::SignExt {
                expr: inner,
                bits: inner_bits,
            } if inner_bits == bits => SymExpr::SignExt { expr: inner, bits },
            other => SymExpr::SignExt {
                expr: Box::new(other),
                bits,
            },
        }
    }

    pub fn add(a: SymExpr, b: SymExpr) -> SymExpr {
        if let Some(u) = a.first_unknown().or_else(|| b.first_unknown()) {
            return SymExpr::UnknownVal(u.to_string());
        }
        match (&a, &b) {
            (SymExpr::Const(0), _) => b,
            (_, SymExpr::Const(0)) => a,
            (SymExpr::Const(x), SymExpr::Const(y)) => match x.checked_add(*y) {
                Some(s) => SymExpr::Const(s),
                None => SymExpr::Add(Box::new(a), Box::new(b)),
            },
            _ => SymExpr::Add(Box::new(a), Box::new(b)),
        }
    }

    pub fn sub(a: SymExpr, b: SymExpr) -> SymExpr {
        if let Some(u) = a.first_unknown().or_else(|| b.first_unknown()) {
            return SymExpr::UnknownVal(u.to_string());
        }
        match (&a, &b) {
            (_, SymExpr::Const(0)) => a,
            (SymExpr::Const(x), SymExpr::Const(y)) => match x.checked_sub(*y) {
                Some(d) => SymExpr::Const(d),
                None => SymExpr::Sub(Box::new(a), Box::new(b)),
            },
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
            (SymExpr::Const(x), SymExpr::Const(y)) => match x.checked_mul(*y) {
                Some(p) => SymExpr::Const(p),
                None => SymExpr::Mul(Box::new(a), Box::new(b)),
            },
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
            | SymExpr::SignedDiv(l, r)
            | SymExpr::SignedRem(l, r)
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
            SymExpr::TruncBits { expr, .. }
            | SymExpr::SignExt { expr, .. }
            | SymExpr::ZeroExt { expr, .. } => expr.first_unknown(),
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
            if let Some(aligned) = v.checked_add(align - rem) {
                return SymExpr::Const(aligned);
            }
            return SymExpr::AlignUp(Box::new(SymExpr::Const(v)), align);
        }
        SymExpr::AlignUp(Box::new(a), align)
    }
}

fn collect_affine_const_parts(
    expr: &SymExpr,
    sign: i128,
    terms: &mut Vec<SymExpr>,
    c_acc: &mut i128,
) -> Option<()> {
    match expr {
        SymExpr::Const(v) => {
            let delta = sign.checked_mul(i128::from(*v))?;
            *c_acc = c_acc.checked_add(delta)?;
            Some(())
        }
        SymExpr::Add(l, r) => {
            collect_affine_const_parts(l, sign, terms, c_acc)?;
            collect_affine_const_parts(r, sign, terms, c_acc)
        }
        SymExpr::Sub(l, r) => {
            collect_affine_const_parts(l, sign, terms, c_acc)?;
            collect_affine_const_parts(r, sign.checked_neg()?, terms, c_acc)
        }
        other => {
            if sign >= 0 {
                terms.push(other.clone());
            } else {
                terms.push(SymExpr::mul(SymExpr::Const(-1), other.clone()));
            }
            Some(())
        }
    }
}

pub fn split_affine_base_and_const(expr: &SymExpr) -> (SymExpr, i64) {
    let mut terms = Vec::new();
    let mut c_acc = 0i128;
    if collect_affine_const_parts(expr, 1, &mut terms, &mut c_acc).is_none() {
        return (expr.clone(), 0);
    }
    let Ok(c_i64) = i64::try_from(c_acc) else {
        return (expr.clone(), 0);
    };
    if terms.is_empty() {
        return (SymExpr::Const(0), c_i64);
    }
    let mut iter = terms.into_iter();
    let first = match iter.next() {
        Some(f) => f,
        None => return (SymExpr::Const(0), c_i64),
    };
    let base = iter.fold(first, SymExpr::add);
    (base, c_i64)
}

fn collect_linear_monomials(
    expr: &SymExpr,
    coeff: i128,
    monos: &mut std::collections::BTreeMap<String, (SymExpr, i128)>,
    c_acc: &mut i128,
) -> Option<()> {
    match expr {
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
        SymExpr::Mul(l, r) => match (l.as_ref(), r.as_ref()) {
            (SymExpr::Const(k), sub) | (sub, SymExpr::Const(k)) => {
                collect_linear_monomials(sub, coeff.checked_mul(i128::from(*k))?, monos, c_acc)
            }
            _ => {
                let exact = expr.clone();
                let key = format!("{:?}", exact);
                let entry = monos.entry(key).or_insert((exact, 0));
                entry.1 = entry.1.checked_add(coeff)?;
                Some(())
            }
        },
        other => {
            let exact = other.clone();
            let key = format!("{:?}", exact);
            let entry = monos.entry(key).or_insert((exact, 0));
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
            BoolExpr::FpCmp { lhs, rhs, .. } => {
                first_unknown_val(lhs).or_else(|| first_unknown_val(rhs))
            }
            BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
                l.first_unknown().or_else(|| r.first_unknown())
            }
            BoolExpr::Not(a) => a.first_unknown(),
        }
    }
}

fn first_unknown_val(val: &ValueExpr) -> Option<&str> {
    match val {
        ValueExpr::Input { byte_offset, .. } => byte_offset.first_unknown(),
        ValueExpr::FromInt(se, ..) => se.first_unknown(),
        ValueExpr::Var(_) | ValueExpr::F32(_) | ValueExpr::Bits { .. } => None,
        ValueExpr::Unary { arg, .. } | ValueExpr::Reduce { arg, .. } => first_unknown_val(arg),
        ValueExpr::Binary { lhs, rhs, .. } => {
            first_unknown_val(lhs).or_else(|| first_unknown_val(rhs))
        }
        ValueExpr::Select {
            cond_bool,
            then_val,
            else_val,
            ..
        } => cond_bool
            .as_deref()
            .and_then(|b| b.first_unknown())
            .or_else(|| first_unknown_val(then_val))
            .or_else(|| first_unknown_val(else_val)),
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
        | SymExpr::SignedDiv(l, r)
        | SymExpr::SignedRem(l, r)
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
        SymExpr::TruncBits { expr: inner, .. }
        | SymExpr::SignExt { expr: inner, .. }
        | SymExpr::ZeroExt { expr: inner, .. } => collect_unknowns_sym(inner, out),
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
        BoolExpr::FpCmp { lhs, rhs, .. } => {
            collect_unknowns_val(lhs, out);
            collect_unknowns_val(rhs, out);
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
        ValueExpr::FromInt(se, ..) => collect_unknowns_sym(se, out),
        ValueExpr::Var(_) | ValueExpr::F32(_) | ValueExpr::Bits { .. } => {}
        ValueExpr::Unary { arg, .. } | ValueExpr::Reduce { arg, .. } => {
            collect_unknowns_val(arg, out);
        }
        ValueExpr::Binary { lhs, rhs, .. } => {
            collect_unknowns_val(lhs, out);
            collect_unknowns_val(rhs, out);
        }
        ValueExpr::Select {
            cond_bool,
            then_val,
            else_val,
            ..
        } => {
            if let Some(cb) = cond_bool {
                collect_unknowns_bool(cb, out);
            }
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
        SymExpr::SignedDiv(l, r) | SymExpr::SignedRem(l, r) => SymExpr::trunc_divmod(
            subst_sym(l, target, replacement),
            subst_sym(r, target, replacement),
            matches!(expr, SymExpr::SignedRem(..)),
        ),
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
        SymExpr::TruncBits { expr: inner, bits } => {
            SymExpr::trunc_bits(subst_sym(inner, target, replacement), *bits)
        }
        SymExpr::SignExt { expr: inner, bits } => {
            SymExpr::sign_ext(subst_sym(inner, target, replacement), *bits)
        }
        SymExpr::ZeroExt { expr: inner, bits } => {
            SymExpr::zero_ext(subst_sym(inner, target, replacement), *bits)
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

pub fn subst_val(val: &ValueExpr, target: &str, replacement: &SymExpr) -> ValueExpr {
    match val {
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => ValueExpr::Input {
            tensor: tensor.clone(),
            byte_offset: subst_sym(byte_offset, target, replacement),
        },
        ValueExpr::Var(r) => ValueExpr::Var(r.clone()),
        ValueExpr::F32(_) | ValueExpr::Bits { .. } => val.clone(),
        ValueExpr::FromInt(se, bits, signed) => {
            ValueExpr::FromInt(subst_sym(se, target, replacement), *bits, *signed)
        }
        ValueExpr::Unary { op, arg } => ValueExpr::Unary {
            op: op.clone(),
            arg: Box::new(subst_val(arg, target, replacement)),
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
            arg: Box::new(subst_val(arg, target, replacement)),
        },
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => ValueExpr::Binary {
            op: op.clone(),
            lhs: Box::new(subst_val(lhs, target, replacement)),
            rhs: Box::new(subst_val(rhs, target, replacement)),
            commutative: *commutative,
        },
        ValueExpr::Select {
            cond,
            cond_bool,
            then_val,
            else_val,
        } => ValueExpr::Select {
            cond: cond.clone(),
            cond_bool: cond_bool
                .as_ref()
                .map(|cb| Box::new(subst_bool(cb, target, replacement))),
            then_val: Box::new(subst_val(then_val, target, replacement)),
            else_val: Box::new(subst_val(else_val, target, replacement)),
        },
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
        BoolExpr::FpCmp {
            op,
            unordered_true,
            lhs,
            rhs,
        } => BoolExpr::FpCmp {
            op: *op,
            unordered_true: *unordered_true,
            lhs: Box::new(subst_val(lhs, target, replacement)),
            rhs: Box::new(subst_val(rhs, target, replacement)),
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
        | SymExpr::SignedDiv(l, r)
        | SymExpr::SignedRem(l, r)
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
        SymExpr::TruncBits { expr: inner, .. }
        | SymExpr::SignExt { expr: inner, .. }
        | SymExpr::ZeroExt { expr: inner, .. } => collect_sym_vars(inner, out),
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

pub fn collect_val_sym_vars(val: &ValueExpr, out: &mut BTreeSet<String>) {
    match val {
        ValueExpr::Input { byte_offset, .. } => collect_sym_vars(byte_offset, out),
        ValueExpr::FromInt(se, ..) => collect_sym_vars(se, out),
        ValueExpr::Var(v) => {
            out.insert(v.clone());
        }
        ValueExpr::F32(_) | ValueExpr::Bits { .. } => {}
        ValueExpr::Unary { arg, .. } | ValueExpr::Reduce { arg, .. } => {
            collect_val_sym_vars(arg, out);
        }
        ValueExpr::Binary { lhs, rhs, .. } => {
            collect_val_sym_vars(lhs, out);
            collect_val_sym_vars(rhs, out);
        }
        ValueExpr::Select {
            cond_bool,
            then_val,
            else_val,
            ..
        } => {
            if let Some(cb) = cond_bool {
                collect_bool_vars(cb, out);
            }
            collect_val_sym_vars(then_val, out);
            collect_val_sym_vars(else_val, out);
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
        BoolExpr::FpCmp { lhs, rhs, .. } => {
            collect_val_sym_vars(lhs, out);
            collect_val_sym_vars(rhs, out);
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
        | SymExpr::SignedDiv(l, r)
        | SymExpr::SignedRem(l, r)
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
        SymExpr::TruncBits { expr: inner, bits }
        | SymExpr::ZeroExt { expr: inner, bits }
        | SymExpr::SignExt { expr: inner, bits } => {
            if (1..=62).contains(bits) {
                out.insert(1i64 << *bits);
            }
            collect_sym_divisors(inner, out);
        }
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

pub fn collect_val_divisors(val: &ValueExpr, out: &mut BTreeSet<i64>) {
    match val {
        ValueExpr::Input { byte_offset, .. } => collect_sym_divisors(byte_offset, out),
        ValueExpr::FromInt(se, ..) => collect_sym_divisors(se, out),
        ValueExpr::Var(_) | ValueExpr::F32(_) | ValueExpr::Bits { .. } => {}
        ValueExpr::Unary { arg, .. } | ValueExpr::Reduce { arg, .. } => {
            collect_val_divisors(arg, out);
        }
        ValueExpr::Binary { lhs, rhs, .. } => {
            collect_val_divisors(lhs, out);
            collect_val_divisors(rhs, out);
        }
        ValueExpr::Select {
            cond_bool,
            then_val,
            else_val,
            ..
        } => {
            if let Some(cb) = cond_bool {
                collect_bool_divisors(cb, out);
            }
            collect_val_divisors(then_val, out);
            collect_val_divisors(else_val, out);
        }
    }
}

pub fn collect_bool_divisors(bexpr: &BoolExpr, out: &mut BTreeSet<i64>) {
    match bexpr {
        BoolExpr::Cmp { lhs, rhs, .. } => {
            collect_sym_divisors(lhs, out);
            collect_sym_divisors(rhs, out);
        }
        BoolExpr::FpCmp { lhs, rhs, .. } => {
            collect_val_divisors(lhs, out);
            collect_val_divisors(rhs, out);
        }
        BoolExpr::And(l, r) | BoolExpr::Or(l, r) | BoolExpr::Xor(l, r) => {
            collect_bool_divisors(l, out);
            collect_bool_divisors(r, out);
        }
        BoolExpr::Not(a) => collect_bool_divisors(a, out),
        BoolExpr::Lit(_) | BoolExpr::Var(_) | BoolExpr::UnknownPred(_) => {}
    }
}

pub fn eval_const_sym_i128(expr: &SymExpr) -> Option<i128> {
    match expr {
        SymExpr::Const(v) => Some(i128::from(*v)),
        SymExpr::Add(l, r) => eval_const_sym_i128(l)?.checked_add(eval_const_sym_i128(r)?),
        SymExpr::Sub(l, r) => eval_const_sym_i128(l)?.checked_sub(eval_const_sym_i128(r)?),
        SymExpr::Mul(l, r) => eval_const_sym_i128(l)?.checked_mul(eval_const_sym_i128(r)?),
        SymExpr::FloorDiv(n, d) if *d > 0 => {
            Some(eval_const_sym_i128(n)?.div_euclid(i128::from(*d)))
        }
        SymExpr::CeilDiv(n, d) if *d > 0 => {
            let v = eval_const_sym_i128(n)?;
            let di = i128::from(*d);
            Some((v.checked_add(di - 1)?).div_euclid(di))
        }
        SymExpr::Mod(n, d) if *d > 0 => Some(eval_const_sym_i128(n)?.rem_euclid(i128::from(*d))),
        SymExpr::SignedDiv(l, r) => eval_const_sym_i128(l)?.checked_div(eval_const_sym_i128(r)?),
        SymExpr::SignedRem(l, r) => eval_const_sym_i128(l)?.checked_rem(eval_const_sym_i128(r)?),
        SymExpr::SymDiv(l, r) => {
            let rv = eval_const_sym_i128(r)?;
            if rv > 0 {
                Some(eval_const_sym_i128(l)?.div_euclid(rv))
            } else {
                None
            }
        }
        SymExpr::SymMod(l, r) => {
            let rv = eval_const_sym_i128(r)?;
            if rv > 0 {
                Some(eval_const_sym_i128(l)?.rem_euclid(rv))
            } else {
                None
            }
        }
        SymExpr::AlignUp(e, a) if *a > 0 => {
            let v = eval_const_sym_i128(e)?;
            let ai = i128::from(*a);
            let rem = v.rem_euclid(ai);
            if rem == 0 {
                Some(v)
            } else {
                v.checked_add(ai - rem)
            }
        }
        SymExpr::BitAnd(l, r) => Some(eval_const_sym_i128(l)? & eval_const_sym_i128(r)?),
        SymExpr::BitOr(l, r) => Some(eval_const_sym_i128(l)? | eval_const_sym_i128(r)?),
        SymExpr::BitXor(l, r) => Some(eval_const_sym_i128(l)? ^ eval_const_sym_i128(r)?),
        SymExpr::BitShl(l, r) => {
            let lv = eval_const_sym_i128(l)?;
            let rv = eval_const_sym_i128(r)?;
            if !(0..63).contains(&rv) {
                Some(0)
            } else {
                lv.checked_shl(rv as u32)
            }
        }
        SymExpr::BitShr(l, r) => {
            let lv = eval_const_sym_i128(l)?;
            let rv = eval_const_sym_i128(r)?;
            if !(0..63).contains(&rv) {
                Some(0)
            } else if lv >= 0 {
                Some(lv >> (rv as u32))
            } else {
                None
            }
        }
        SymExpr::TruncBits { expr: inner, bits } | SymExpr::ZeroExt { expr: inner, bits } => {
            let v = eval_const_sym_i128(inner)?;
            if *bits == 0 || *bits > 64 {
                None
            } else if *bits == 64 {
                Some(v & i128::from(u64::MAX))
            } else {
                Some(v.rem_euclid(1i128 << *bits))
            }
        }
        SymExpr::SignExt { expr: inner, bits } => {
            let v = eval_const_sym_i128(inner)?;
            eval_sign_ext_i128(v, *bits).map(i128::from)
        }
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            if eval_const_bool(cond)? {
                eval_const_sym_i128(then_val)
            } else {
                eval_const_sym_i128(else_val)
            }
        }
        _ => None,
    }
}

pub fn eval_const_sym(expr: &SymExpr) -> Option<i64> {
    i64::try_from(eval_const_sym_i128(expr)?).ok()
}

pub fn eval_const_bool(bexpr: &BoolExpr) -> Option<bool> {
    match bexpr {
        BoolExpr::Lit(b) => Some(*b),
        BoolExpr::Var(_) | BoolExpr::FpCmp { .. } => None,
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
            let l = eval_const_sym_i128(lhs)?;
            let r = eval_const_sym_i128(rhs)?;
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

#[derive(logos::Logos, Debug, Clone, PartialEq, Eq)]
#[logos(skip r"[ \t\r\n]+")]
enum RawExprTok<'a> {
    #[regex(r"[0-9]+")]
    Int(&'a str),
    #[regex(r"[A-Za-z_][A-Za-z0-9_]*")]
    Ident(&'a str),
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[regex(r"\x2f\x2f?")]
    FloorSlash,
    #[token("%")]
    Percent,
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token(",")]
    Comma,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprTok {
    Int(u64),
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
    use logos::Logos;
    let mut lex = RawExprTok::lexer(input);
    let mut toks = Vec::new();
    while let Some(res) = lex.next() {
        let raw = res.map_err(|()| {
            format!(
                "Unexpected token '{}' in contract expression '{}'",
                lex.slice(),
                input
            )
        })?;
        let tok = match raw {
            RawExprTok::Int(s) => {
                let uv = s
                    .parse::<u64>()
                    .map_err(|_| format!("Invalid integer '{}' in contract expr", s))?;
                ExprTok::Int(uv)
            }
            RawExprTok::Ident(s) => ExprTok::Ident(s.to_string()),
            RawExprTok::Plus => ExprTok::Plus,
            RawExprTok::Minus => ExprTok::Minus,
            RawExprTok::Star => ExprTok::Star,
            RawExprTok::FloorSlash => ExprTok::FloorSlash,
            RawExprTok::Percent => ExprTok::Percent,
            RawExprTok::LParen => ExprTok::LParen,
            RawExprTok::RParen => ExprTok::RParen,
            RawExprTok::Comma => ExprTok::Comma,
        };
        toks.push(tok);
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
            if let Some(ExprTok::Int(uv)) = self.peek().cloned() {
                self.pos += 1;
                let min_mag = 1u64 << 63;
                return if uv == min_mag {
                    Ok(SymExpr::Const(i64::MIN))
                } else if uv < min_mag {
                    Ok(SymExpr::Const(-(uv as i64)))
                } else {
                    Err(format!(
                        "Integer literal '-{}' overflows signed 64-bit contract range",
                        uv
                    ))
                };
            }
            let inner = self.parse_unary()?;
            if let SymExpr::Const(v) = inner {
                return v.checked_neg().map(SymExpr::Const).ok_or_else(|| {
                    "Negated integer constant overflows signed 64-bit contract range".to_string()
                });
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
            ExprTok::Int(uv) => {
                self.pos += 1;
                let v = i64::try_from(uv).map_err(|_| {
                    format!(
                        "Integer literal '{}' overflows signed 64-bit contract range",
                        uv
                    )
                })?;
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
