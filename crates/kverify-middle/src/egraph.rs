use std::collections::BTreeMap;

use egg::{
    define_language, rewrite, AstSize, Extractor, Id, Language, RecExpr, Rewrite, Runner, Symbol,
};
use kverify_ir::expr::SymExpr;

define_language! {
    pub enum IndexLang {
        Num(i64),
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "signeddiv" = SignedDiv([Id; 2]),
        "signedrem" = SignedRem([Id; 2]),
        "sdiv" = SymDiv([Id; 2]),
        "smod" = SymMod([Id; 2]),
        "fdiv" = FloorDiv([Id; 2]),
        "cdiv" = CeilDiv([Id; 2]),
        "fmod" = Mod([Id; 2]),
        "algn" = AlignUp([Id; 2]),
        "band" = BitAnd([Id; 2]),
        "bor" = BitOr([Id; 2]),
        "bxor" = BitXor([Id; 2]),
        "bshl" = BitShl([Id; 2]),
        "bshr" = BitShr([Id; 2]),
        Sym(Symbol),
    }
}

fn index_rules() -> Vec<Rewrite<IndexLang, ()>> {
    vec![
        rewrite!("add-zero-r"; "(+ ?a 0)" => "?a"),
        rewrite!("add-zero-l"; "(+ 0 ?a)" => "?a"),
        rewrite!("sub-zero"; "(- ?a 0)" => "?a"),
        rewrite!("sub-self"; "(- ?a ?a)" => "0"),
        rewrite!("add-sub-cancel"; "(- (+ ?a ?b) ?b)" => "?a"),
        rewrite!("add-sub-cancel-l"; "(- (+ ?b ?a) ?b)" => "?a"),
        rewrite!("sub-add-cancel"; "(+ (- ?a ?b) ?b)" => "?a"),
        rewrite!("mul-one-r"; "(* ?a 1)" => "?a"),
        rewrite!("mul-one-l"; "(* 1 ?a)" => "?a"),
        rewrite!("mul-zero-r"; "(* ?a 0)" => "0"),
        rewrite!("mul-zero-l"; "(* 0 ?a)" => "0"),
        rewrite!("euclid-fdiv-reconstruct"; "(+ (* (fdiv ?x ?d) ?d) (fmod ?x ?d))" => "?x"),
        rewrite!("euclid-fdiv-reconstruct-c"; "(+ (* ?d (fdiv ?x ?d)) (fmod ?x ?d))" => "?x"),
        rewrite!("euclid-sdiv-reconstruct"; "(+ (* (sdiv ?x ?d) ?d) (smod ?x ?d))" => "?x"),
        rewrite!("euclid-sdiv-reconstruct-c"; "(+ (* ?d (sdiv ?x ?d)) (smod ?x ?d))" => "?x"),
        rewrite!("euclid-fmod-sub"; "(- ?x (* (fdiv ?x ?d) ?d))" => "(fmod ?x ?d)"),
        rewrite!("euclid-smod-sub"; "(- ?x (* (sdiv ?x ?d) ?d))" => "(smod ?x ?d)"),
        rewrite!("bxor-zero-r"; "(bxor ?a 0)" => "?a"),
        rewrite!("bxor-zero-l"; "(bxor 0 ?a)" => "?a"),
        rewrite!("bxor-self"; "(bxor ?a ?a)" => "0"),
        rewrite!("bor-zero-r"; "(bor ?a 0)" => "?a"),
        rewrite!("bor-zero-l"; "(bor 0 ?a)" => "?a"),
        rewrite!("bor-self"; "(bor ?a ?a)" => "?a"),
        rewrite!("band-zero-r"; "(band ?a 0)" => "0"),
        rewrite!("band-zero-l"; "(band 0 ?a)" => "0"),
        rewrite!("band-self"; "(band ?a ?a)" => "?a"),
        rewrite!("bshl-zero"; "(bshl ?a 0)" => "?a"),
        rewrite!("bshr-zero"; "(bshr ?a 0)" => "?a"),
        rewrite!("not-neg1-shl"; "(- -1 (bshl -1 ?s))" => "(- (bshl 1 ?s) 1)"),
    ]
}

fn lower_to_recexpr(
    expr: &SymExpr,
    rec: &mut RecExpr<IndexLang>,
    opaque: &mut BTreeMap<String, SymExpr>,
) -> Id {
    match expr {
        SymExpr::Const(v) => rec.add(IndexLang::Num(*v)),
        SymExpr::Var(s) => rec.add(IndexLang::Sym(Symbol::from(s.as_str()))),
        SymExpr::Add(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::Add([a, b]))
        }
        SymExpr::Sub(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::Sub([a, b]))
        }
        SymExpr::Mul(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::Mul([a, b]))
        }
        SymExpr::SignedDiv(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::SignedDiv([a, b]))
        }
        SymExpr::SignedRem(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::SignedRem([a, b]))
        }
        SymExpr::SymDiv(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::SymDiv([a, b]))
        }
        SymExpr::SymMod(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::SymMod([a, b]))
        }
        SymExpr::FloorDiv(n, d) => {
            let a = lower_to_recexpr(n, rec, opaque);
            let b = rec.add(IndexLang::Num(*d));
            rec.add(IndexLang::FloorDiv([a, b]))
        }
        SymExpr::CeilDiv(n, d) => {
            let a = lower_to_recexpr(n, rec, opaque);
            let b = rec.add(IndexLang::Num(*d));
            rec.add(IndexLang::CeilDiv([a, b]))
        }
        SymExpr::Mod(n, d) => {
            let a = lower_to_recexpr(n, rec, opaque);
            let b = rec.add(IndexLang::Num(*d));
            rec.add(IndexLang::Mod([a, b]))
        }
        SymExpr::AlignUp(n, d) => {
            let a = lower_to_recexpr(n, rec, opaque);
            let b = rec.add(IndexLang::Num(*d));
            rec.add(IndexLang::AlignUp([a, b]))
        }
        SymExpr::BitAnd(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::BitAnd([a, b]))
        }
        SymExpr::BitOr(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::BitOr([a, b]))
        }
        SymExpr::BitXor(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::BitXor([a, b]))
        }
        SymExpr::BitShl(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::BitShl([a, b]))
        }
        SymExpr::BitShr(l, r) => {
            let a = lower_to_recexpr(l, rec, opaque);
            let b = lower_to_recexpr(r, rec, opaque);
            rec.add(IndexLang::BitShr([a, b]))
        }
        SymExpr::TruncBits { expr: inner, bits } => {
            let simplified_inner = simplify_sym_via_egraph(inner);
            let key = format!("__opaque_eg_{}", opaque.len());
            opaque.insert(key.clone(), SymExpr::trunc_bits(simplified_inner, *bits));
            rec.add(IndexLang::Sym(Symbol::from(key.as_str())))
        }
        SymExpr::SignExt { expr: inner, bits } => {
            let simplified_inner = simplify_sym_via_egraph(inner);
            let key = format!("__opaque_eg_{}", opaque.len());
            opaque.insert(key.clone(), SymExpr::sign_ext(simplified_inner, *bits));
            rec.add(IndexLang::Sym(Symbol::from(key.as_str())))
        }
        SymExpr::ZeroExt { expr: inner, bits } => {
            let simplified_inner = simplify_sym_via_egraph(inner);
            let key = format!("__opaque_eg_{}", opaque.len());
            opaque.insert(key.clone(), SymExpr::zero_ext(simplified_inner, *bits));
            rec.add(IndexLang::Sym(Symbol::from(key.as_str())))
        }
        SymExpr::Ite {
            cond,
            then_val,
            else_val,
        } => {
            let st = simplify_sym_via_egraph(then_val);
            let se = simplify_sym_via_egraph(else_val);
            let key = format!("__opaque_eg_{}", opaque.len());
            opaque.insert(
                key.clone(),
                SymExpr::Ite {
                    cond: cond.clone(),
                    then_val: Box::new(st),
                    else_val: Box::new(se),
                },
            );
            rec.add(IndexLang::Sym(Symbol::from(key.as_str())))
        }
        SymExpr::UninterpretedLoad { .. } | SymExpr::UnknownVal(_) => {
            let key = format!("__opaque_eg_{}", opaque.len());
            opaque.insert(key.clone(), expr.clone());
            rec.add(IndexLang::Sym(Symbol::from(key.as_str())))
        }
    }
}

fn lift_from_recexpr(
    rec: &RecExpr<IndexLang>,
    id: Id,
    opaque: &BTreeMap<String, SymExpr>,
) -> SymExpr {
    let nodes = rec.as_ref();
    let idx = usize::from(id);
    match &nodes[idx] {
        IndexLang::Num(v) => SymExpr::Const(*v),
        IndexLang::Sym(s) => {
            let name = s.as_str();
            match opaque.get(name) {
                Some(orig) => orig.clone(),
                None => SymExpr::Var(name.to_string()),
            }
        }
        IndexLang::Add([a, b]) => SymExpr::add(
            lift_from_recexpr(rec, *a, opaque),
            lift_from_recexpr(rec, *b, opaque),
        ),
        IndexLang::Sub([a, b]) => SymExpr::sub(
            lift_from_recexpr(rec, *a, opaque),
            lift_from_recexpr(rec, *b, opaque),
        ),
        IndexLang::Mul([a, b]) => SymExpr::mul(
            lift_from_recexpr(rec, *a, opaque),
            lift_from_recexpr(rec, *b, opaque),
        ),
        IndexLang::SignedDiv([a, b]) => SymExpr::SignedDiv(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::SignedRem([a, b]) => SymExpr::SignedRem(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::SymDiv([a, b]) => SymExpr::SymDiv(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::SymMod([a, b]) => SymExpr::SymMod(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::FloorDiv([a, b]) => {
            let na = lift_from_recexpr(rec, *a, opaque);
            match lift_from_recexpr(rec, *b, opaque) {
                SymExpr::Const(d) if d > 0 => SymExpr::FloorDiv(Box::new(na), d),
                other => SymExpr::SymDiv(Box::new(na), Box::new(other)),
            }
        }
        IndexLang::CeilDiv([a, b]) => {
            let na = lift_from_recexpr(rec, *a, opaque);
            match lift_from_recexpr(rec, *b, opaque) {
                SymExpr::Const(d) if d > 0 => SymExpr::CeilDiv(Box::new(na), d),
                other => SymExpr::SymDiv(Box::new(na), Box::new(other)),
            }
        }
        IndexLang::Mod([a, b]) => {
            let na = lift_from_recexpr(rec, *a, opaque);
            match lift_from_recexpr(rec, *b, opaque) {
                SymExpr::Const(d) if d > 0 => SymExpr::Mod(Box::new(na), d),
                other => SymExpr::SymMod(Box::new(na), Box::new(other)),
            }
        }
        IndexLang::AlignUp([a, b]) => {
            let na = lift_from_recexpr(rec, *a, opaque);
            match lift_from_recexpr(rec, *b, opaque) {
                SymExpr::Const(d) if d > 0 => SymExpr::align_up(na, d),
                _ => na,
            }
        }
        IndexLang::BitAnd([a, b]) => SymExpr::BitAnd(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::BitOr([a, b]) => SymExpr::BitOr(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::BitXor([a, b]) => SymExpr::BitXor(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::BitShl([a, b]) => SymExpr::BitShl(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
        IndexLang::BitShr([a, b]) => SymExpr::BitShr(
            Box::new(lift_from_recexpr(rec, *a, opaque)),
            Box::new(lift_from_recexpr(rec, *b, opaque)),
        ),
    }
}

pub fn simplify_sym_via_egraph(expr: &SymExpr) -> SymExpr {
    if matches!(
        expr,
        SymExpr::Const(_) | SymExpr::Var(_) | SymExpr::UnknownVal(_)
    ) {
        return expr.clone();
    }
    let mut rec = RecExpr::default();
    let mut opaque = BTreeMap::new();
    let root = lower_to_recexpr(expr, &mut rec, &mut opaque);
    if rec.as_ref().len() <= 1 || rec.as_ref()[usize::from(root)].is_leaf() {
        return lift_from_recexpr(&rec, root, &opaque);
    }
    let rules = index_rules();
    let runner = Runner::default()
        .with_iter_limit(6)
        .with_node_limit(512)
        .with_time_limit(std::time::Duration::from_secs(3600))
        .with_expr(&rec)
        .run(&rules);
    let extractor = Extractor::new(&runner.egraph, AstSize);
    let (_, best) = extractor.find_best(runner.roots[0]);
    let best_root = Id::from(best.as_ref().len() - 1);
    lift_from_recexpr(&best, best_root, &opaque)
}
