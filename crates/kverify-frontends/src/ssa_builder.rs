use std::collections::{BTreeMap, BTreeSet, VecDeque};

use kverify_ir::cfg::{BlockId, PhiNode};
use kverify_ir::dom::{compute_dominators_from_adj, DominatorTree};

#[derive(Debug, Clone)]
pub struct RawStmt {
    pub payload_id: usize,
    pub pred_reg: Option<(String, bool)>,
    pub defs: Vec<String>,
    pub uses: Vec<String>,
    pub is_spin_poll: bool,
    pub is_data_mem_or_mma: bool,
}

#[derive(Debug, Clone)]
pub enum RawTerm {
    Jump(BlockId),
    Branch {
        cond_reg: String,
        negated: bool,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return,
}

impl RawTerm {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            RawTerm::Jump(t) => vec![*t],
            RawTerm::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb == else_bb {
                    vec![*then_bb]
                } else {
                    vec![*then_bb, *else_bb]
                }
            }
            RawTerm::Return => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawBlock {
    pub id: BlockId,
    pub label: String,
    pub stmts: Vec<RawStmt>,
    pub term: RawTerm,
}

#[derive(Debug, Clone)]
pub struct SsaStmt {
    pub payload_id: usize,
    pub pred_reg: Option<(String, bool)>,
    pub def_map: BTreeMap<String, String>,
    pub use_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct SsaBlock {
    pub id: BlockId,
    pub label: String,
    pub phis: Vec<PhiNode>,
    pub stmts: Vec<SsaStmt>,
    pub term: RawTerm,
}

fn build_adj(blocks: &[RawBlock]) -> (Vec<Vec<BlockId>>, Vec<Vec<BlockId>>) {
    let n = blocks.len();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for b in blocks {
        let s = b.term.successors();
        for &dst in &s {
            if dst < n {
                succs[b.id].push(dst);
                if !preds[dst].contains(&b.id) {
                    preds[dst].push(b.id);
                }
            }
        }
    }
    (succs, preds)
}

pub fn collapse_spin_wait_loops(blocks: &mut [RawBlock]) {
    let n = blocks.len();
    if n == 0 {
        return;
    }
    let (succs, preds) = build_adj(blocks);
    let dom = compute_dominators_from_adj(n, 0, &succs, &preds);

    let mut spin_loops: Vec<(BlockId, BTreeSet<BlockId>)> = Vec::new();
    for b in 0..n {
        if !dom.reachable[b] {
            continue;
        }
        for &s in &succs[b] {
            if dom.dominates(s, b) {
                let mut body = BTreeSet::new();
                body.insert(s);
                if b != s {
                    let mut q = VecDeque::new();
                    body.insert(b);
                    q.push_back(b);
                    while let Some(cur) = q.pop_front() {
                        for &p in &preds[cur] {
                            if dom.reachable[p] && !body.contains(&p) {
                                body.insert(p);
                                q.push_back(p);
                            }
                        }
                    }
                }
                let mut has_poll = false;
                let mut has_mem = false;
                for &blk in &body {
                    for st in &blocks[blk].stmts {
                        if st.is_spin_poll {
                            has_poll = true;
                        }
                        if st.is_data_mem_or_mma {
                            has_mem = true;
                        }
                    }
                }
                if has_poll && !has_mem {
                    spin_loops.push((s, body));
                }
            }
        }
    }

    for (header, body) in spin_loops {
        let mut exits = BTreeSet::new();
        for &blk in &body {
            for dst in blocks[blk].term.successors() {
                if !body.contains(&dst) {
                    exits.insert(dst);
                }
            }
        }
        if exits.len() == 1 {
            if let Some(&exit_bb) = exits.iter().next() {
                blocks[header].term = RawTerm::Jump(exit_bb);
                for &blk in &body {
                    if blk != header {
                        blocks[blk].stmts.clear();
                        blocks[blk].term = RawTerm::Jump(exit_bb);
                    }
                }
            }
        }
    }
}

struct RenameCtx<'a> {
    raw_blocks: &'a [RawBlock],
    succs: &'a [Vec<BlockId>],
    dom: &'a DominatorTree,
    phi_vars: Vec<Vec<String>>,
    ssa_blocks: Vec<SsaBlock>,
    counters: BTreeMap<String, usize>,
    stacks: BTreeMap<String, Vec<String>>,
}

impl<'a> RenameCtx<'a> {
    fn fresh_version(&mut self, var: &str) -> String {
        let cnt = match self.counters.get(var) {
            Some(c) => *c,
            None => 0,
        };
        self.counters.insert(var.to_string(), cnt + 1);
        let ssa_name = format!("{}__ssa{}", var, cnt);
        self.stacks
            .entry(var.to_string())
            .or_insert_with(Vec::new)
            .push(ssa_name.clone());
        ssa_name
    }

    fn current_version(&self, var: &str) -> String {
        match self.stacks.get(var).and_then(|s| s.last()) {
            Some(top) => top.clone(),
            None => var.to_string(),
        }
    }

    fn pop_version(&mut self, var: &str) {
        if let Some(st) = self.stacks.get_mut(var) {
            let _ = st.pop();
        }
    }

    fn rename_block(&mut self, b: BlockId) {
        let mut pushed: Vec<String> = Vec::new();

        let pvars = self.phi_vars[b].clone();
        for pv in pvars {
            let dst_ssa = self.fresh_version(&pv);
            pushed.push(pv);
            self.ssa_blocks[b].phis.push(PhiNode {
                dst: dst_ssa,
                incoming: Vec::new(),
            });
        }

        let mut renamed_stmts = Vec::with_capacity(self.raw_blocks[b].stmts.len());
        for st in &self.raw_blocks[b].stmts {
            let renamed_pred = st
                .pred_reg
                .as_ref()
                .map(|(pr, neg)| (self.current_version(pr), *neg));
            let mut use_map = BTreeMap::new();
            for u in &st.uses {
                use_map.insert(u.clone(), self.current_version(u));
            }
            let mut def_map = BTreeMap::new();
            for d in &st.defs {
                let d_ssa = self.fresh_version(d);
                pushed.push(d.clone());
                def_map.insert(d.clone(), d_ssa);
            }
            renamed_stmts.push(SsaStmt {
                payload_id: st.payload_id,
                pred_reg: renamed_pred,
                def_map,
                use_map,
            });
        }
        self.ssa_blocks[b].stmts = renamed_stmts;

        self.ssa_blocks[b].term = match &self.raw_blocks[b].term {
            RawTerm::Jump(t) => RawTerm::Jump(*t),
            RawTerm::Return => RawTerm::Return,
            RawTerm::Branch {
                cond_reg,
                negated,
                then_bb,
                else_bb,
            } => RawTerm::Branch {
                cond_reg: self.current_version(cond_reg),
                negated: *negated,
                then_bb: *then_bb,
                else_bb: *else_bb,
            },
        };

        let out_succs = self.succs[b].clone();
        for s in out_succs {
            let s_pvars = self.phi_vars[s].clone();
            for (idx, pv) in s_pvars.iter().enumerate() {
                let cur_v = self.current_version(pv);
                if idx < self.ssa_blocks[s].phis.len() {
                    self.ssa_blocks[s].phis[idx].incoming.push((b, cur_v));
                }
            }
        }

        let dom_children = self.dom.children[b].clone();
        for child in dom_children {
            self.rename_block(child);
        }

        for pv in pushed.into_iter().rev() {
            self.pop_version(&pv);
        }
    }
}

struct PendingIncomingFixup<'a> {
    raw_blocks: &'a [RawBlock],
}

impl<'a> PendingIncomingFixup<'a> {
    fn populate_late_phis(
        &self,
        succs: &[Vec<BlockId>],
        dom: &DominatorTree,
        phi_vars: &[Vec<String>],
        ssa_blocks: &mut [SsaBlock],
    ) {
        let mut def_out_at_end: Vec<BTreeMap<String, String>> =
            vec![BTreeMap::new(); self.raw_blocks.len()];
        for &b in &dom.rpo {
            let mut env = match dom.idom[b] {
                Some(p) if p != b => def_out_at_end[p].clone(),
                _ => BTreeMap::new(),
            };
            for (idx, pv) in phi_vars[b].iter().enumerate() {
                if idx < ssa_blocks[b].phis.len() {
                    env.insert(pv.clone(), ssa_blocks[b].phis[idx].dst.clone());
                }
            }
            for (raw_st, ssa_st) in self.raw_blocks[b].stmts.iter().zip(&ssa_blocks[b].stmts) {
                for d in &raw_st.defs {
                    if let Some(d_ssa) = ssa_st.def_map.get(d) {
                        env.insert(d.clone(), d_ssa.clone());
                    }
                }
            }
            def_out_at_end[b] = env;
        }

        for b in 0..self.raw_blocks.len() {
            if !dom.reachable[b] {
                continue;
            }
            for &s in &succs[b] {
                for (idx, pv) in phi_vars[s].iter().enumerate() {
                    if idx < ssa_blocks[s].phis.len() {
                        let already = ssa_blocks[s].phis[idx]
                            .incoming
                            .iter()
                            .any(|(pred_id, _)| *pred_id == b);
                        if !already {
                            let val = match def_out_at_end[b].get(pv) {
                                Some(v) => v.clone(),
                                None => pv.clone(),
                            };
                            ssa_blocks[s].phis[idx].incoming.push((b, val));
                        }
                    }
                }
            }
        }
    }
}

pub fn build_cytron_ssa(mut raw_blocks: Vec<RawBlock>) -> Vec<SsaBlock> {
    collapse_spin_wait_loops(&mut raw_blocks);
    let n = raw_blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let (succs, preds) = build_adj(&raw_blocks);
    let dom = compute_dominators_from_adj(n, 0, &succs, &preds);

    let mut var_def_blocks: BTreeMap<String, BTreeSet<BlockId>> = BTreeMap::new();
    for b in &raw_blocks {
        if !dom.reachable[b.id] {
            continue;
        }
        for st in &b.stmts {
            for d in &st.defs {
                var_def_blocks
                    .entry(d.clone())
                    .or_insert_with(BTreeSet::new)
                    .insert(b.id);
            }
        }
    }

    let mut phi_sets: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    for (var, def_bbs) in &var_def_blocks {
        let mut work: VecDeque<BlockId> = def_bbs.iter().copied().collect();
        let mut ever_worked: BTreeSet<BlockId> = def_bbs.clone();
        let mut has_phi: BTreeSet<BlockId> = BTreeSet::new();
        while let Some(x) = work.pop_front() {
            for &y in &dom.frontier[x] {
                if has_phi.insert(y) {
                    phi_sets[y].insert(var.clone());
                    if ever_worked.insert(y) {
                        work.push_back(y);
                    }
                }
            }
        }
    }

    let phi_vars: Vec<Vec<String>> = phi_sets
        .into_iter()
        .map(|s| s.into_iter().collect())
        .collect();

    let ssa_blocks: Vec<SsaBlock> = raw_blocks
        .iter()
        .map(|b| SsaBlock {
            id: b.id,
            label: b.label.clone(),
            phis: Vec::new(),
            stmts: Vec::new(),
            term: b.term.clone(),
        })
        .collect();

    let mut ctx = RenameCtx {
        raw_blocks: &raw_blocks,
        succs: &succs,
        dom: &dom,
        phi_vars: phi_vars.clone(),
        ssa_blocks,
        counters: BTreeMap::new(),
        stacks: BTreeMap::new(),
    };
    ctx.rename_block(0);

    let fixup = PendingIncomingFixup {
        raw_blocks: &raw_blocks,
    };
    fixup.populate_late_phis(&succs, &dom, &phi_vars, &mut ctx.ssa_blocks);

    ctx.ssa_blocks
}
