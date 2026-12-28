use std::collections::BTreeMap;

use kverify_core::arch::HardwareSpec;
use kverify_core::contract::KernelContract;
use kverify_core::report::Finding;
use kverify_ir::cfg::MemKind;
use kverify_ir::expr::{SymExpr, ValueExpr};
use kverify_middle::model::{AnalyzedKernel, LoweredMemOp};

use crate::smt::{SatOutcome, SmtContext, Z3Process};

fn canonical_val_sig(
    v: Option<&ValueExpr>,
    buffer_origin: &BTreeMap<String, ValueExpr>,
    depth: usize,
) -> Option<String> {
    if depth > 32 {
        return None;
    }
    let expr = v?;
    match expr {
        ValueExpr::Const(lit) => Some(format!("C({})", lit)),
        ValueExpr::Var(reg) => Some(format!("V({})", reg)),
        ValueExpr::Input {
            tensor,
            byte_offset,
        } => {
            let scoped_key = format!("{}@{:?}", tensor, byte_offset);
            if let Some(orig) = buffer_origin.get(&scoped_key) {
                return canonical_val_sig(Some(orig), buffer_origin, depth + 1);
            }
            if let Some(orig) = buffer_origin.get(tensor) {
                return canonical_val_sig(Some(orig), buffer_origin, depth + 1);
            }
            Some(format!("IN({})", tensor))
        }
        ValueExpr::Unary { op, arg } => {
            let inner = canonical_val_sig(Some(arg), buffer_origin, depth + 1)?;
            Some(format!("{}({})", op, inner))
        }
        ValueExpr::Binary {
            op,
            lhs,
            rhs,
            commutative,
        } => {
            let mut ls = canonical_val_sig(Some(lhs), buffer_origin, depth + 1)?;
            let mut rs = canonical_val_sig(Some(rhs), buffer_origin, depth + 1)?;
            if *commutative && ls > rs {
                std::mem::swap(&mut ls, &mut rs);
            }
            Some(format!("{}({},{})", op, ls, rs))
        }
        ValueExpr::FromInt(se) => Some(format!("I2F({:?})", se)),
        ValueExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            let ts = canonical_val_sig(Some(then_val), buffer_origin, depth + 1)?;
            let es = canonical_val_sig(Some(else_val), buffer_origin, depth + 1)?;
            Some(format!("SEL({},{},{})", cond, ts, es))
        }
    }
}

fn extract_gm_writes(kernel: &AnalyzedKernel) -> Vec<(&LoweredMemOp, Option<String>)> {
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
            gm_writes.push((mop, canonical_val_sig(mop.value_expr.as_ref(), &origin, 0)));
        }
    }
    gm_writes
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

    let base_writes = extract_gm_writes(base_k);
    let cand_writes = extract_gm_writes(cand_k);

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

    for (idx, ((b_op, b_sig), (c_op, c_sig))) in
        base_writes.into_iter().zip(cand_writes).enumerate()
    {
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
        let (bs, cs) = match (b_sig, c_sig) {
            (Some(b), Some(c)) => (b, c),
            _ => {
                unknowns.push(format!(
                    "Missing lifted uninterpreted value DAG on write #{}",
                    idx
                ));
                continue;
            }
        };
        if bs != cs {
            findings.push(Finding {
                category: "equivalence".to_string(),
                rule_id: "ARITHMETIC_TERM_MISMATCH".to_string(),
                message: format!("Uninterpreted FP expression mismatch: {} != {}", bs, cs),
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
            let trip_b = ctx.lower_sym(&trip_b_e)?;
            let trip_c = ctx.lower_sym(&trip_c_e)?;
            let blo = ctx.lower_sym(&b_op.logical_lo)?;
            let bhi = ctx.lower_sym(&b_op.logical_hi)?;
            let clo = ctx.lower_sym(&c_op.logical_lo)?;
            let chi = ctx.lower_sym(&c_op.logical_hi)?;

            let diff = format!(
                "(or (not (= {} {})) (not (= {} {})) (not (= {} {})))",
                trip_b, trip_c, blo, clo, bhi, chi
            );
            match ctx.check_sat(z3, &[diff], &["block_idx", "step"])? {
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
