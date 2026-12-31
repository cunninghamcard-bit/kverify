use std::collections::{BTreeMap, BTreeSet, VecDeque};

use kverify_core::report::SliceStats;
use kverify_ir::cfg::{BlockId, CfgInst, CfgProgram, Terminator};
use kverify_ir::dom::PostDominatorTree;
use kverify_ir::expr::collect_bool_vars;

use crate::loops::LoopForest;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefSite {
    Phi(BlockId, usize),
    Inst(BlockId, usize),
}

pub fn slice_cone_of_influence(
    prog: &CfgProgram,
    pdom: &PostDominatorTree,
    loops: &LoopForest,
    keep_value_exprs: bool,
) -> (CfgProgram, SliceStats) {
    let mut def_map: BTreeMap<String, Vec<DefSite>> = BTreeMap::new();
    let mut total_insts = 0usize;

    for b in &prog.blocks {
        for (p_idx, phi) in b.phis.iter().enumerate() {
            def_map
                .entry(phi.dst.clone())
                .or_insert_with(Vec::new)
                .push(DefSite::Phi(b.id, p_idx));
        }
        for (i_idx, inst) in b.insts.iter().enumerate() {
            total_insts += 1;
            if let Some(dst) = inst.def_reg() {
                def_map
                    .entry(dst.to_string())
                    .or_insert_with(Vec::new)
                    .push(DefSite::Inst(b.id, i_idx));
            }
        }
    }

    let mut live_phis: BTreeSet<(BlockId, usize)> = BTreeSet::new();
    let mut live_insts: BTreeSet<(BlockId, usize)> = BTreeSet::new();
    let mut live_blocks: BTreeSet<BlockId> = BTreeSet::new();
    let mut reg_queue: VecDeque<String> = VecDeque::new();
    let mut block_queue: VecDeque<BlockId> = VecDeque::new();
    let mut seen_regs: BTreeSet<String> = BTreeSet::new();

    for b in &prog.blocks {
        for (i_idx, inst) in b.insts.iter().enumerate() {
            let is_root = inst.is_verification_root()
                || (keep_value_exprs && matches!(inst, CfgInst::AssignVal { .. }));
            if is_root {
                live_insts.insert((b.id, i_idx));
                if live_blocks.insert(b.id) {
                    block_queue.push_back(b.id);
                }
                for u in inst.use_regs_for_mode(keep_value_exprs) {
                    if seen_regs.insert(u.clone()) {
                        reg_queue.push_back(u);
                    }
                }
            }
        }
    }

    for lp in &loops.loops {
        if live_blocks.insert(lp.header) {
            block_queue.push_back(lp.header);
        }
        for &latch in &lp.latches {
            if live_blocks.insert(latch) {
                block_queue.push_back(latch);
            }
            if let Terminator::Branch {
                cond_reg,
                cond_expr,
                ..
            } = &prog.blocks[latch].term
            {
                if let Some(cr) = cond_reg {
                    if seen_regs.insert(cr.clone()) {
                        reg_queue.push_back(cr.clone());
                    }
                }
                let mut cvars = BTreeSet::new();
                collect_bool_vars(cond_expr, &mut cvars);
                for v in cvars {
                    if seen_regs.insert(v.clone()) {
                        reg_queue.push_back(v);
                    }
                }
            }
        }
    }

    while !reg_queue.is_empty() || !block_queue.is_empty() {
        while let Some(bb) = block_queue.pop_front() {
            if let Some(controllers) = pdom.control_dep_parents.get(&bb) {
                for &ctrl in controllers {
                    if live_blocks.insert(ctrl) {
                        block_queue.push_back(ctrl);
                    }
                    if let Terminator::Branch {
                        cond_reg,
                        cond_expr,
                        ..
                    } = &prog.blocks[ctrl].term
                    {
                        if let Some(cr) = cond_reg {
                            if seen_regs.insert(cr.clone()) {
                                reg_queue.push_back(cr.clone());
                            }
                        }
                        let mut cvars = BTreeSet::new();
                        collect_bool_vars(cond_expr, &mut cvars);
                        for v in cvars {
                            if seen_regs.insert(v.clone()) {
                                reg_queue.push_back(v);
                            }
                        }
                    }
                }
            }
        }

        while let Some(reg) = reg_queue.pop_front() {
            for &site in def_map.get(&reg).into_iter().flatten() {
                match site {
                    DefSite::Phi(bb, p_idx) => {
                        if live_phis.insert((bb, p_idx)) {
                            if live_blocks.insert(bb) {
                                block_queue.push_back(bb);
                            }
                            for (pred_bb, inc_reg) in &prog.blocks[bb].phis[p_idx].incoming {
                                if live_blocks.insert(*pred_bb) {
                                    block_queue.push_back(*pred_bb);
                                }
                                if seen_regs.insert(inc_reg.clone()) {
                                    reg_queue.push_back(inc_reg.clone());
                                }
                            }
                        }
                    }
                    DefSite::Inst(bb, i_idx) => {
                        if live_insts.insert((bb, i_idx)) {
                            if live_blocks.insert(bb) {
                                block_queue.push_back(bb);
                            }
                            for u in
                                prog.blocks[bb].insts[i_idx].use_regs_for_mode(keep_value_exprs)
                            {
                                if seen_regs.insert(u.clone()) {
                                    reg_queue.push_back(u);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut sliced = prog.clone();
    let mut retained_insts = 0usize;
    let mut pruned_compute_insts = 0usize;

    for b in &mut sliced.blocks {
        let mut new_phis = Vec::new();
        for (p_idx, phi) in b.phis.iter().enumerate() {
            if live_phis.contains(&(b.id, p_idx)) {
                new_phis.push(phi.clone());
            }
        }
        b.phis = new_phis;

        let mut new_insts = Vec::new();
        for (i_idx, inst) in b.insts.iter().enumerate() {
            if live_insts.contains(&(b.id, i_idx)) {
                retained_insts += 1;
                new_insts.push(inst.clone());
            } else {
                pruned_compute_insts += 1;
            }
        }
        b.insts = new_insts;
    }

    let stats = SliceStats {
        total_insts,
        retained_insts,
        pruned_compute_insts,
    };
    (sliced, stats)
}
