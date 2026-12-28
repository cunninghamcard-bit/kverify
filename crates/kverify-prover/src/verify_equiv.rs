use std::collections::BTreeMap;

use egg::{define_language, rewrite, Id, RecExpr, Rewrite, Runner, Symbol};
use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::Finding;
use kverify_ir::cfg::MemKind;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr, ValueExpr};
use kverify_middle::model::{AnalyzedKernel, LoweredMemOp};

use crate::smt::{SatOutcome, SmtContext, Z3Process};

define_language! {
    enum ValEquivLang {
        "c_add" = CommAdd([Id; 2]),
        "c_mul" = CommMul([Id; 2]),
        "c_max" = CommMax([Id; 2]),
        "c_min" = CommMin([Id; 2]),
        "un" = Unary([Id; 2]),
        "bin" = Binary([Id; 3]),
        "sel" = Select([Id; 3]),
        Atom(Symbol),
    }
}

fn val_equiv_rules() -> Vec<Rewrite<ValEquivLang, ()>> {
    vec![
        rewrite!("comm-add"; "(c_add ?a ?b)" => "(c_add ?b ?a)"),
        rewrite!("assoc-add"; "(c_add (c_add ?a ?b) ?c)" => "(c_add ?a (c_add ?b ?c))"),
        rewrite!("comm-mul"; "(c_mul ?a ?b)" => "(c_mul ?b ?a)"),
        rewrite!("assoc-mul"; "(c_mul (c_mul ?a ?b) ?c)" => "(c_mul ?a (c_mul ?b ?c))"),
        rewrite!("comm-max"; "(c_max ?a ?b)" => "(c_max ?b ?a)"),
        rewrite!("comm-min"; "(c_min ?a ?b)" => "(c_min ?b ?a)"),
        rewrite!("sel-same"; "(sel ?p ?a ?a)" => "?a"),
    ]
}

fn lower_val_to_egraph(
    v: Option<&ValueExpr>,
    buffer_origin: &BTreeMap<String, ValueExpr>,
    rec: &mut RecExpr<ValEquivLang>,
    depth: usize,
) -> Option<Id> {
    if depth > 32 {
        return None;
    }
    let expr = v?;
    match expr {
        ValueExpr::Const(lit) => {
            let sym = Symbol::from(format!("C:{}", lit).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Var(reg) => {
            let sym = Symbol::from(format!("V:{}", reg).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let scoped_key = format!("{}@{:?}", tensor, byte_offset);
            if let Some(orig) = buffer_origin.get(&scoped_key) {
                return lower_val_to_egraph(Some(orig), buffer_origin, rec, depth + 1);
            }
            if let Some(orig) = buffer_origin.get(tensor) {
                return lower_val_to_egraph(Some(orig), buffer_origin, rec, depth + 1);
            }
            let sym = Symbol::from(format!("IN:{}", tensor).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::FromInt(se) => {
            let sym = Symbol::from(format!("I2F:{:?}", se).as_str());
            Some(rec.add(ValEquivLang::Atom(sym)))
        }
        ValueExpr::Unary { op, arg } => {
            let inner = lower_val_to_egraph(Some(arg), buffer_origin, rec, depth + 1)?;
            if op == "copy" {
                return Some(inner);
            }
            let op_id = rec.add(ValEquivLang::Atom(Symbol::from(op.as_str())));
            Some(rec.add(ValEquivLang::Unary([op_id, inner])))
        }
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => {
            let l_id = lower_val_to_egraph(Some(lhs), buffer_origin, rec, depth + 1)?;
            let r_id = lower_val_to_egraph(Some(rhs), buffer_origin, rec, depth + 1)?;
            if *commutative {
                let low = op.to_ascii_lowercase();
                if low.contains("add") {
                    return Some(rec.add(ValEquivLang::CommAdd([l_id, r_id])));
                }
                if low.contains("mul") {
                    return Some(rec.add(ValEquivLang::CommMul([l_id, r_id])));
                }
                if low.contains("max") {
                    return Some(rec.add(ValEquivLang::CommMax([l_id, r_id])));
                }
                if low.contains("min") {
                    return Some(rec.add(ValEquivLang::CommMin([l_id, r_id])));
                }
                let mut pair = [l_id, r_id];
                if rec[pair[0]].to_string() > rec[pair[1]].to_string() {
                    pair.swap(0, 1);
                }
                let op_id = rec.add(ValEquivLang::Atom(Symbol::from(op.as_str())));
                return Some(rec.add(ValEquivLang::Binary([op_id, pair[0], pair[1]])));
            }
            let op_id = rec.add(ValEquivLang::Atom(Symbol::from(op.as_str())));
            Some(rec.add(ValEquivLang::Binary([op_id, l_id, r_id])))
        }
        ValueExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let c_id = rec.add(ValEquivLang::Atom(Symbol::from(cond.as_str())));
            let t_id = lower_val_to_egraph(Some(then_val), buffer_origin, rec, depth + 1)?;
            let e_id = lower_val_to_egraph(Some(else_val), buffer_origin, rec, depth + 1)?;
            Some(rec.add(ValEquivLang::Select([c_id, t_id, e_id])))
        }
    }
}

fn extract_gm_writes<'a>(
    kernel: &'a AnalyzedKernel,
) -> (Vec<&'a LoweredMemOp>, BTreeMap<String, ValueExpr>) {
    let mut origin: BTreeMap<String, ValueExpr> = BTreeMap::new();
    let mut gm_writes = Vec::new();
    for mop in &kernel.mem_ops {
        if mop.kind == MemKind::Write && mop.space != "gm" {
            if let Some(ref ve) = mop.value_expr {
                let scoped_key = format!("{}@{:?}", mop.buffer, mop.logical_lo);
                origin.insert(scoped_key, ve.clone());
                if !mop.buffer.ends_with("_raw") {
                    origin.insert(mop.buffer.clone(), ve.clone());
                }
            }
        } else if mop.kind == MemKind::Write && mop.space == "gm" {
            gm_writes.push(mop);
        }
    }
    (gm_writes, origin)
}

pub fn verify_schedule_isomorphism(
    base_k: &AnalyzedKernel,
    cand_k: &AnalyzedKernel,
    contract: &KernelContract,
    arch: &HardwareSpec,
    z3: &mut Z3Process,
) -> (Vec<Finding>, Vec<String>) {
    let mut findings = Vec::new();
    let mut unknowns = Vec::new();

    let (base_writes, base_origin) = extract_gm_writes(base_k);
    let (cand_writes, cand_origin) = extract_gm_writes(cand_k);

    if base_writes.len() != cand_writes.len() {
        findings.push(Finding {
            category: "equivalence".to_string(),
            rule_id: "GM_WRITE_COUNT_MISMATCH".to_string(),
            message: format!(
                "Baseline has {} GM writes vs candidate {}",
                base_writes.len(),
                cand_writes.len()
            ),
            witness: BTreeMap::new(),
        });
        return (findings, unknowns);
    }

    let rules = val_equiv_rules();

    for (idx, (b_op, c_op)) in base_writes.into_iter().zip(cand_writes).enumerate() {
        if b_op.buffer != c_op.buffer {
            findings.push(Finding {
                category: "equivalence".to_string(),
                rule_id: "GM_TARGET_BUFFER_MISMATCH".to_string(),
                message: format!(
                    "Write #{} targets '{}' vs '{}'",
                    idx, b_op.buffer, c_op.buffer
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        let mut b_rec = RecExpr::default();
        let mut c_rec = RecExpr::default();
        let b_root = lower_val_to_egraph(b_op.value_expr.as_ref(), &base_origin, &mut b_rec, 0);
        let c_root = lower_val_to_egraph(c_op.value_expr.as_ref(), &cand_origin, &mut c_rec, 0);
        if b_root.is_none() || c_root.is_none() {
            unknowns.push(format!(
                "Missing lifted uninterpreted value DAG on write #{}",
                idx
            ));
            continue;
        }

        let runner = Runner::default()
            .with_iter_limit(8)
            .with_node_limit(2048)
            .with_expr(&b_rec)
            .with_expr(&c_rec)
            .run(&rules);
        let eq = runner.egraph.find(runner.roots[0]) == runner.egraph.find(runner.roots[1]);
        if !eq {
            findings.push(Finding {
                category: "equivalence".to_string(),
                rule_id: "ARITHMETIC_TERM_MISMATCH".to_string(),
                message: format!(
                    "Uninterpreted FP expression mismatch: {} != {}",
                    b_rec, c_rec
                ),
                witness: BTreeMap::new(),
            });
            continue;
        }

        let res_iso: Result<(), String> = (|| {
            let mut ctx = SmtContext::new(contract)?;
            ctx.bind_exec_domain(arch, base_k, &b_op.active_loops)?;
            let trip_b_e = match base_k.loops.first() {
                Some(lp) => lp.trip_count.clone(),
                None => SymExpr::Const(1),
            };
            let trip_c_e = match cand_k.loops.first() {
                Some(lp) => lp.trip_count.clone(),
                None => SymExpr::Const(1),
            };
            let diff = BoolExpr::or(
                BoolExpr::cmp(CmpOp::Ne, trip_b_e, trip_c_e),
                BoolExpr::or(
                    BoolExpr::cmp(
                        CmpOp::Ne,
                        b_op.logical_lo.clone(),
                        c_op.logical_lo.clone(),
                    ),
                    BoolExpr::cmp(
                        CmpOp::Ne,
                        b_op.logical_hi.clone(),
                        c_op.logical_hi.clone(),
                    ),
                ),
            );
            match ctx.check_single(z3, &BoolExpr::Lit(true), &diff, &["block_idx", "step"])? {
                SatOutcome::Unsat => {}
                SatOutcome::Unknown(r) => {
                    unknowns.push(format!(
                        "Inconclusive index isomorphism check on write #{}: {}",
                        idx, r
                    ));
                }
                SatOutcome::Sat(witness) => {
                    findings.push(Finding {
                        category: "equivalence".to_string(),
                        rule_id: "LOGICAL_SLICE_INDEX_MISMATCH".to_string(),
                        message: format!(
                            "Baseline and candidate logical output slices diverge on '{}'",
                            b_op.buffer
                        ),
                        witness,
                    });
                }
            }
            Ok(())
        })();
        if let Err(e) = res_iso {
            unknowns.push(e);
        }
    }

    (findings, unknowns)
}
