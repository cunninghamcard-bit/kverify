use std::collections::{BTreeMap, BTreeSet};

use petgraph::algo::dominators::simple_fast;
use petgraph::graphmap::DiGraphMap;
use petgraph::visit::DfsPostOrder;

use crate::cfg::{BlockId, CfgProgram};

#[derive(Debug, Clone)]
pub struct DominatorTree {
    pub num_blocks: usize,
    pub reachable: Vec<bool>,
    pub rpo: Vec<BlockId>,
    pub idom: Vec<Option<BlockId>>,
    pub children: Vec<Vec<BlockId>>,
    pub frontier: Vec<BTreeSet<BlockId>>,
}

impl DominatorTree {
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if a >= self.num_blocks || b >= self.num_blocks || !self.reachable[a] || !self.reachable[b]
        {
            return false;
        }
        let mut cur = Some(b);
        while let Some(node) = cur {
            if node == a {
                return true;
            }
            let next = self.idom[node];
            if next == Some(node) {
                break;
            }
            cur = next;
        }
        false
    }
}

pub fn compute_dominators_from_adj(
    num_blocks: usize,
    entry: BlockId,
    succs: &[Vec<BlockId>],
    preds: &[Vec<BlockId>],
) -> DominatorTree {
    let mut graph = DiGraphMap::<BlockId, ()>::new();
    for u in 0..num_blocks {
        graph.add_node(u);
        for &v in &succs[u] {
            if v < num_blocks {
                graph.add_edge(u, v, ());
            }
        }
    }

    let mut reachable = vec![false; num_blocks];
    let mut post = Vec::new();
    if entry < num_blocks {
        let mut dfs = DfsPostOrder::new(&graph, entry);
        while let Some(nx) = dfs.next(&graph) {
            reachable[nx] = true;
            post.push(nx);
        }
    }
    let mut rpo = post;
    rpo.reverse();

    let mut idom: Vec<Option<BlockId>> = vec![None; num_blocks];
    if entry < num_blocks {
        let doms = simple_fast(&graph, entry);
        idom[entry] = Some(entry);
        for &b in &rpo {
            if b != entry {
                idom[b] = doms.immediate_dominator(b);
            }
        }
    }

    let mut children = vec![Vec::new(); num_blocks];
    for b in 0..num_blocks {
        if b != entry {
            if let Some(p) = idom[b] {
                if p != b {
                    children[p].push(b);
                }
            }
        }
    }

    let mut frontier = vec![BTreeSet::new(); num_blocks];
    for b in 0..num_blocks {
        if !reachable[b] || preds[b].len() < 2 {
            continue;
        }
        let target_idom = idom[b];
        for &p in &preds[b] {
            if p >= num_blocks || !reachable[p] {
                continue;
            }
            let mut runner = Some(p);
            while let Some(r) = runner {
                if Some(r) == target_idom {
                    break;
                }
                frontier[r].insert(b);
                let nxt = idom[r];
                if nxt == Some(r) {
                    break;
                }
                runner = nxt;
            }
        }
    }

    DominatorTree {
        num_blocks,
        reachable,
        rpo,
        idom,
        children,
        frontier,
    }
}

pub fn compute_dominators(prog: &CfgProgram) -> DominatorTree {
    let n = prog.blocks.len();
    let succs: Vec<Vec<BlockId>> = prog.blocks.iter().map(|b| b.succs.clone()).collect();
    let preds: Vec<Vec<BlockId>> = prog.blocks.iter().map(|b| b.preds.clone()).collect();
    compute_dominators_from_adj(n, prog.entry, &succs, &preds)
}

#[derive(Debug, Clone)]
pub struct PostDominatorTree {
    pub virtual_exit: BlockId,
    pub dom: DominatorTree,
    pub control_dep_parents: BTreeMap<BlockId, BTreeSet<BlockId>>,
}

impl PostDominatorTree {
    pub fn post_dominates(&self, a: BlockId, b: BlockId) -> bool {
        self.dom.dominates(a, b)
    }
}

pub fn compute_post_dominators(prog: &CfgProgram) -> PostDominatorTree {
    let n = prog.blocks.len();
    let v_exit = n;
    let total = n + 1;
    let mut rev_succs = vec![Vec::new(); total];
    let mut rev_preds = vec![Vec::new(); total];

    let mut has_exit = false;
    for b in &prog.blocks {
        if b.succs.is_empty() {
            has_exit = true;
            rev_succs[v_exit].push(b.id);
            rev_preds[b.id].push(v_exit);
        }
        for &s in &b.succs {
            if s < n {
                rev_succs[s].push(b.id);
                rev_preds[b.id].push(s);
            }
        }
    }
    if !has_exit && n > 0 {
        rev_succs[v_exit].push(n - 1);
        rev_preds[n - 1].push(v_exit);
    }

    let pdom = compute_dominators_from_adj(total, v_exit, &rev_succs, &rev_preds);

    let mut cdg: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for b in 0..n {
        for &controller in &pdom.frontier[b] {
            if controller < n {
                cdg.entry(b)
                    .or_insert_with(BTreeSet::new)
                    .insert(controller);
            }
        }
    }

    PostDominatorTree {
        virtual_exit: v_exit,
        dom: pdom,
        control_dep_parents: cdg,
    }
}
