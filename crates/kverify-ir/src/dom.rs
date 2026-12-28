use std::collections::{BTreeMap, BTreeSet};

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
        if !self.reachable[a] || !self.reachable[b] {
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

fn dfs_postorder(
    u: BlockId,
    adj: &[Vec<BlockId>],
    visited: &mut [bool],
    post: &mut Vec<BlockId>,
) {
    visited[u] = true;
    for &v in &adj[u] {
        if !visited[v] {
            dfs_postorder(v, adj, visited, post);
        }
    }
    post.push(u);
}

fn intersect_dom(
    mut b1: BlockId,
    mut b2: BlockId,
    idom: &[Option<BlockId>],
    rpo_pos: &[usize],
) -> BlockId {
    while b1 != b2 {
        while rpo_pos[b1] > rpo_pos[b2] {
            match idom[b1] {
                Some(p) => b1 = p,
                None => break,
            }
        }
        while rpo_pos[b2] > rpo_pos[b1] {
            match idom[b2] {
                Some(p) => b2 = p,
                None => break,
            }
        }
    }
    b1
}

pub fn compute_dominators_from_adj(
    num_blocks: usize,
    entry: BlockId,
    succs: &[Vec<BlockId>],
    preds: &[Vec<BlockId>],
) -> DominatorTree {
    let mut visited = vec![false; num_blocks];
    let mut post = Vec::new();
    if entry < num_blocks {
        dfs_postorder(entry, succs, &mut visited, &mut post);
    }
    let mut rpo = post;
    rpo.reverse();

    let mut rpo_pos = vec![usize::MAX; num_blocks];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = idx;
    }

    let mut idom: Vec<Option<BlockId>> = vec![None; num_blocks];
    if entry < num_blocks {
        idom[entry] = Some(entry);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<BlockId> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect_dom(p, cur, &idom, &rpo_pos),
                    });
                }
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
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
        if !visited[b] || preds[b].len() < 2 {
            continue;
        }
        let target_idom = idom[b];
        for &p in &preds[b] {
            if !visited[p] {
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
        reachable: visited,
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
                cdg.entry(b).or_insert_with(BTreeSet::new).insert(controller);
            }
        }
    }

    PostDominatorTree {
        virtual_exit: v_exit,
        dom: pdom,
        control_dep_parents: cdg,
    }
}
