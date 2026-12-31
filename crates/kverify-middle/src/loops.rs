use std::collections::{BTreeMap, BTreeSet, VecDeque};

use kverify_ir::cfg::{BlockId, CfgProgram};
use kverify_ir::dom::DominatorTree;
use kverify_ir::expr::{BoolExpr, CmpOp, SymExpr};

#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub pre_test: bool,
    pub latches: Vec<BlockId>,
    pub body_blocks: BTreeSet<BlockId>,
    pub parent: Option<usize>,
    pub depth: usize,
    pub iv_name: String,
    pub hint_lower: Option<SymExpr>,
    pub hint_upper: Option<SymExpr>,
    pub hint_step: Option<SymExpr>,
}

#[derive(Debug, Clone)]
pub struct LoopForest {
    pub loops: Vec<NaturalLoop>,
    pub block_loops: BTreeMap<BlockId, Vec<usize>>,
}

impl NaturalLoop {
    pub fn exit_index(&self, trip: &SymExpr) -> SymExpr {
        if self.pre_test {
            match trip {
                SymExpr::Const(c) => SymExpr::Const((*c).max(0)),
                SymExpr::ZeroExt { .. } | SymExpr::TruncBits { .. } => trip.clone(),
                SymExpr::Mod(_, m) if *m > 0 => trip.clone(),
                _ => SymExpr::Ite {
                    cond: Box::new(BoolExpr::Cmp {
                        op: CmpOp::Le,
                        lhs: Box::new(trip.clone()),
                        rhs: Box::new(SymExpr::Const(0)),
                    }),
                    then_val: Box::new(SymExpr::Const(0)),
                    else_val: Box::new(trip.clone()),
                },
            }
        } else {
            SymExpr::sub(trip.clone(), SymExpr::Const(1))
        }
    }
}

impl LoopForest {
    pub fn is_back_edge(&self, src: BlockId, dst: BlockId) -> bool {
        self.loops
            .iter()
            .any(|lp| lp.header == dst && lp.latches.contains(&src))
    }

    pub fn innermost_loop(&self, bb: BlockId) -> Option<usize> {
        self.block_loops.get(&bb).and_then(|v| v.last().copied())
    }
}

pub fn analyze_loops(prog: &CfgProgram, dom: &DominatorTree) -> LoopForest {
    let mut header_map: BTreeMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = BTreeMap::new();

    for b in &prog.blocks {
        if !dom.reachable[b.id] {
            continue;
        }
        for &succ in &b.succs {
            if dom.dominates(succ, b.id) {
                let mut body = BTreeSet::new();
                body.insert(succ);
                if b.id != succ {
                    let mut q = VecDeque::new();
                    body.insert(b.id);
                    q.push_back(b.id);
                    while let Some(cur) = q.pop_front() {
                        for &pred in &prog.blocks[cur].preds {
                            if dom.reachable[pred] && !body.contains(&pred) {
                                body.insert(pred);
                                q.push_back(pred);
                            }
                        }
                    }
                }
                let entry = header_map
                    .entry(succ)
                    .or_insert_with(|| (Vec::new(), BTreeSet::new()));
                if !entry.0.contains(&b.id) {
                    entry.0.push(b.id);
                }
                for blk in body {
                    entry.1.insert(blk);
                }
            }
        }
    }

    for hint in &prog.structured_loops {
        let entry = header_map
            .entry(hint.header)
            .or_insert_with(|| (Vec::new(), BTreeSet::new()));
        for &blk in &hint.body_blocks {
            entry.1.insert(blk);
        }
    }

    let mut raw_loops: Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> = header_map
        .into_iter()
        .map(|(h, (latches, body))| (h, latches, body))
        .collect();

    raw_loops.sort_by(|a, b| b.2.len().cmp(&a.2.len()).then_with(|| a.0.cmp(&b.0)));

    let mut loops: Vec<NaturalLoop> = Vec::with_capacity(raw_loops.len());
    for (idx, (header, latches, body_blocks)) in raw_loops.into_iter().enumerate() {
        let mut parent: Option<usize> = None;
        for p_idx in 0..idx {
            if loops[p_idx].body_blocks.contains(&header) {
                parent = Some(p_idx);
            }
        }
        let depth = match parent {
            Some(p) => loops[p].depth + 1,
            None => 0,
        };
        let matching_hint = prog.structured_loops.iter().find(|h| h.header == header);
        let iv_name = match matching_hint {
            Some(h) => h.iv_var.clone(),
            None => {
                if idx == 0 {
                    "step".to_string()
                } else {
                    format!("step_{}", prog.blocks.len() + idx)
                }
            }
        };
        let pre_test = !latches.contains(&header)
            && prog.blocks[header]
                .succs
                .iter()
                .any(|s| !body_blocks.contains(s));
        loops.push(NaturalLoop {
            pre_test,
            header,
            latches,
            body_blocks,
            parent,
            depth,
            iv_name,
            hint_lower: matching_hint.map(|h| h.lower_bound.clone()),
            hint_upper: matching_hint.map(|h| h.upper_bound.clone()),
            hint_step: matching_hint.map(|h| h.step.clone()),
        });
    }

    let mut block_loops: BTreeMap<BlockId, Vec<usize>> = BTreeMap::new();
    for (idx, lp) in loops.iter().enumerate() {
        for &bb in &lp.body_blocks {
            block_loops.entry(bb).or_insert_with(Vec::new).push(idx);
        }
    }

    LoopForest { loops, block_loops }
}
