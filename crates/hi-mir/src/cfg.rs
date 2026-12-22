//! Control-flow graph analysis (RPO, Cooper-Harvey-Kennedy dominators with O(1)
//! interval dominance, natural loops, iterated dominance frontier), CFG
//! simplification, if-conversion, tail-recursion + associative-accumulator loop
//! conversion, block congruence cross-jumping (`cfg_egraph`), and Pettis-Hansen
//! basic-block layout.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use smallvec::SmallVec;

use crate::ops::{
    for_each_term_use_mut, for_each_use, for_each_use_mut, is_commutative, is_speculatable,
    max_vreg,
};
use crate::types::{Block, Cond, Function, Inst, Opcode, PhiArg, Report, Term, TermKind, Value};

/// Natural loop discovered by a back-edge `latch -> header` where `header` dominates `latch`.
#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: usize,
    pub latches: Vec<usize>,
    pub blocks: Vec<usize>,
    pub block_set: DetHashSet<usize>,
}

/// Complete CFG analysis for a [`Function`].
#[derive(Debug, Clone)]
pub struct CfgInfo {
    pub index: DetHashMap<String, usize>,
    pub pred: Vec<Vec<usize>>,
    pub succ: Vec<Vec<usize>>,
    pub rpo: Vec<usize>,
    /// RPO position (`usize::MAX` if unreachable).
    pub order: Vec<usize>,
    /// Immediate dominator (`usize::MAX` for entry or unreachable).
    pub idom: Vec<usize>,
    pub dom_children: Vec<Vec<usize>>,
    pub dom_in: Vec<u32>,
    pub dom_out: Vec<u32>,
    pub loops: Vec<NaturalLoop>,
    pub loop_depth: Vec<u32>,
}

impl CfgInfo {
    /// Builds full CFG, RPO, dominators, and natural loops.
    pub fn analyze(func: &Function) -> Self {
        let mut c = Self::reachable(func);
        c.compute_dominators();
        c.compute_loops();
        c
    }

    /// Builds CFG edges and RPO reachability only (no dominators/loops).
    pub fn reachable(func: &Function) -> Self {
        let n = func.blocks.len();
        let mut index = det_map();
        for (i, b) in func.blocks.iter().enumerate() {
            index.insert(b.label.clone(), i);
        }
        let mut pred = vec![Vec::new(); n];
        let mut succ = vec![Vec::new(); n];
        for (i, b) in func.blocks.iter().enumerate() {
            for lbl in b.term.successors() {
                if let Some(&s) = index.get(lbl) {
                    if !succ[i].contains(&s) {
                        succ[i].push(s);
                    }
                    if !pred[s].contains(&i) {
                        pred[s].push(i);
                    }
                }
            }
        }
        let mut c = Self {
            index,
            pred,
            succ,
            rpo: Vec::with_capacity(n),
            order: vec![usize::MAX; n],
            idom: vec![usize::MAX; n],
            dom_children: vec![Vec::new(); n],
            dom_in: vec![0; n],
            dom_out: vec![0; n],
            loops: Vec::new(),
            loop_depth: vec![0; n],
        };
        if n > 0 {
            c.compute_rpo();
        }
        c
    }

    #[inline]
    pub fn is_reachable(&self, b: usize) -> bool {
        b < self.order.len() && self.order[b] != usize::MAX
    }

    /// O(1) dominance check: does block `a` dominate block `b`?
    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        if !self.is_reachable(a) || !self.is_reachable(b) {
            return false;
        }
        self.dom_in[a] <= self.dom_in[b] && self.dom_out[b] <= self.dom_out[a]
    }

    /// True if CFG has no back-edges in RPO.
    pub fn is_acyclic(&self) -> bool {
        for (pos, &b) in self.rpo.iter().enumerate() {
            for &s in &self.succ[b] {
                if self.order[s] <= pos {
                    return false;
                }
            }
        }
        true
    }

    fn compute_rpo(&mut self) {
        let n = self.succ.len();
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;
        while let Some((u, next_i)) = stack.last_mut() {
            let u_val = *u;
            if *next_i < self.succ[u_val].len() {
                let v = self.succ[u_val][*next_i];
                *next_i += 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(u_val);
                stack.pop();
            }
        }
        post.reverse();
        for (pos, &b) in post.iter().enumerate() {
            self.order[b] = pos;
        }
        self.rpo = post;
    }

    pub fn compute_dominators(&mut self) {
        if self.rpo.is_empty() {
            return;
        }
        let n = self.succ.len();
        self.idom.fill(usize::MAX);
        self.idom[0] = 0;

        let mut changed = true;
        while changed {
            changed = false;
            for &b in self.rpo.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &p in &self.pred[b] {
                    if !self.is_reachable(p) || self.idom[p] == usize::MAX {
                        continue;
                    }
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        self.intersect(p, new_idom)
                    };
                }
                if new_idom != usize::MAX && self.idom[b] != new_idom {
                    self.idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        for children in &mut self.dom_children {
            children.clear();
        }
        for &b in self.rpo.iter().skip(1) {
            let d = self.idom[b];
            if d != usize::MAX && d != b {
                self.dom_children[d].push(b);
            }
        }

        // Compute DFS entry/exit timestamps on dominator tree for O(1) dominance queries.
        let mut timer = 1u32;
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        self.dom_in = vec![0; n];
        self.dom_out = vec![0; n];
        self.dom_in[0] = 1;
        while let Some((u, idx)) = stack.last_mut() {
            let u_val = *u;
            if *idx < self.dom_children[u_val].len() {
                let child = self.dom_children[u_val][*idx];
                *idx += 1;
                timer += 1;
                self.dom_in[child] = timer;
                stack.push((child, 0));
            } else {
                timer += 1;
                self.dom_out[u_val] = timer;
                stack.pop();
            }
        }
    }

    fn intersect(&self, mut b1: usize, mut b2: usize) -> usize {
        while b1 != b2 {
            while self.order[b1] > self.order[b2] {
                b1 = self.idom[b1];
            }
            while self.order[b2] > self.order[b1] {
                b2 = self.idom[b2];
            }
        }
        b1
    }

    fn compute_loops(&mut self) {
        self.loops.clear();
        self.loop_depth.fill(0);
        let mut by_header: DetHashMap<usize, Vec<usize>> = det_map();
        for &u in &self.rpo {
            for &h in &self.succ[u] {
                if self.dominates(h, u) {
                    by_header.entry(h).or_default().push(u);
                }
            }
        }
        let mut headers: Vec<usize> = by_header.keys().copied().collect();
        headers.sort_by_key(|&h| self.order[h]);
        for h in headers {
            let latches = by_header.remove(&h).unwrap_or_default();
            let mut set = det_set();
            set.insert(h);
            let mut work = Vec::new();
            for &l in &latches {
                if set.insert(l) {
                    work.push(l);
                }
            }
            while let Some(curr) = work.pop() {
                for &p in &self.pred[curr] {
                    if self.is_reachable(p) && set.insert(p) {
                        work.push(p);
                    }
                }
            }
            let mut blocks: Vec<usize> = set.iter().copied().collect();
            blocks.sort_by_key(|&b| self.order[b]);
            for &b in &blocks {
                self.loop_depth[b] += 1;
            }
            self.loops.push(NaturalLoop {
                header: h,
                latches,
                blocks,
                block_set: set,
            });
        }
    }

    /// Computes dominance frontiers for all reachable blocks.
    pub fn dominance_frontiers(&self) -> Vec<Vec<usize>> {
        let n = self.succ.len();
        let mut df = vec![Vec::new(); n];
        for &b in &self.rpo {
            let preds: Vec<usize> = self.pred[b]
                .iter()
                .copied()
                .filter(|&p| self.is_reachable(p))
                .collect();
            if preds.len() < 2 {
                continue;
            }
            let stop = self.idom[b];
            for p in preds {
                let mut runner = p;
                while runner != usize::MAX && runner != stop {
                    if !df[runner].contains(&b) {
                        df[runner].push(b);
                    }
                    if runner == self.idom[runner] {
                        break;
                    }
                    runner = self.idom[runner];
                }
            }
        }
        df
    }

    /// Computes the iterated dominance frontier of `defs`.
    pub fn iterated_dominance_frontier(&self, defs: &[usize]) -> Vec<usize> {
        let df = self.dominance_frontiers();
        let mut in_idf = det_set();
        let mut in_work = det_set();
        let mut work = Vec::new();
        for &d in defs {
            if self.is_reachable(d) && in_work.insert(d) {
                work.push(d);
            }
        }
        while let Some(x) = work.pop() {
            for &y in &df[x] {
                if in_idf.insert(y) && in_work.insert(y) {
                    work.push(y);
                }
            }
        }
        let mut out: Vec<usize> = in_idf.into_iter().collect();
        out.sort_by_key(|&b| self.order[b]);
        out
    }
}

/// Removes unreachable basic blocks and prunes phi entries for removed predecessors.
pub fn remove_unreachable_blocks(func: &mut Function) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::reachable(func);
    if cfg.rpo.len() == func.blocks.len() {
        return false;
    }
    let mut kept_labels = det_set();
    let mut new_blocks = Vec::with_capacity(cfg.rpo.len());
    for (i, b) in func.blocks.drain(..).enumerate() {
        if cfg.is_reachable(i) {
            kept_labels.insert(b.label.clone());
            new_blocks.push(b);
        }
    }
    for b in &mut new_blocks {
        for inst in &mut b.insts {
            if inst.op == Opcode::Phi
                && let Some(phi) = inst.phi.as_deref_mut()
            {
                phi.retain(|arg| kept_labels.contains(&arg.pred));
            }
        }
    }
    func.blocks = new_blocks;
    true
}

/// Simplifies CFG: constant branch folding, identical-target elimination,
/// trivial phi simplification, single-predecessor block merging, and jump
/// threading through empty blocks.
pub fn simplify_cfg(func: &mut Function, rep: &mut Report) -> bool {
    let mut any = false;
    loop {
        let mut changed = false;

        // 1. Fold constant conditional branches and identical-target branches.
        for b in &mut func.blocks {
            if b.term.kind == TermKind::If {
                if b.term.then_label == b.term.else_label {
                    b.term = Term::branch(b.term.then_label.clone());
                    rep.branches_folded += 1;
                    changed = true;
                    continue;
                }
                let decided = match (b.term.cmp, b.term.a, b.term.b) {
                    (Cond::NZ, Value::Imm(a), _) => Some(a != 0),
                    (cmp, Value::Imm(a), Value::Imm(bv)) => Some(cmp.holds(a, bv)),
                    (cmp, a, bv) if a == bv && cmp != Cond::NZ => match cmp {
                        Cond::Eq | Cond::Le | Cond::Ge => Some(true),
                        Cond::Ne | Cond::Lt | Cond::Gt => Some(false),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(take_then) = decided {
                    let target = if take_then {
                        b.term.then_label.clone()
                    } else {
                        b.term.else_label.clone()
                    };
                    b.term = Term::branch(target);
                    rep.branches_folded += 1;
                    changed = true;
                }
            }
        }

        // 2. Remove unreachable blocks.
        if remove_unreachable_blocks(func) {
            changed = true;
        }

        // 3. Simplify trivial phis (single predecessor or all incoming identical / self).
        let cfg = CfgInfo::reachable(func);
        let block_labels: Vec<String> = func.blocks.iter().map(|b| b.label.clone()).collect();
        let mut replacements: DetHashMap<u32, Value> = det_map();
        for (bi, b) in func.blocks.iter_mut().enumerate() {
            let live_preds: DetHashSet<&str> = cfg.pred[bi]
                .iter()
                .map(|&p| block_labels[p].as_str())
                .collect();
            let mut keep_idx = Vec::with_capacity(b.insts.len());
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.op != Opcode::Phi {
                    keep_idx.push(ii);
                    continue;
                }
                let dst_v = inst.dst;
                let mut unique: Option<Value> = None;
                let mut trivial = true;
                for arg in inst.phi_args() {
                    if !live_preds.contains(arg.pred.as_str()) {
                        continue;
                    }
                    if arg.value == dst_v {
                        continue;
                    }
                    match unique {
                        None => unique = Some(arg.value),
                        Some(u) if u == arg.value => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial
                    && let (Value::VReg(did), Some(rep_val)) = (dst_v, unique)
                {
                    replacements.insert(did, rep_val);
                    changed = true;
                } else {
                    keep_idx.push(ii);
                }
            }
            if keep_idx.len() != b.insts.len() {
                let old = std::mem::take(&mut b.insts);
                let keep_set: DetHashSet<usize> = keep_idx.into_iter().collect();
                b.insts = old
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| keep_set.contains(i))
                    .map(|(_, inst)| inst)
                    .collect();
            }
        }
        if !replacements.is_empty() {
            apply_vreg_subst(func, &replacements);
        }

        // 4. Prune phi args for non-predecessors.
        let cfg = CfgInfo::reachable(func);
        let pred_labels: Vec<DetHashSet<String>> = (0..func.blocks.len())
            .map(|bi| {
                cfg.pred[bi]
                    .iter()
                    .map(|&p| func.blocks[p].label.clone())
                    .collect()
            })
            .collect();
        for (bi, b) in func.blocks.iter_mut().enumerate() {
            for inst in &mut b.insts {
                if inst.op == Opcode::Phi
                    && let Some(phi) = inst.phi.as_deref_mut()
                {
                    let before = phi.len();
                    phi.retain(|a| pred_labels[bi].contains(&a.pred));
                    if phi.len() != before {
                        changed = true;
                    }
                }
            }
        }

        // 5. Bypass empty unconditional-branch trampoline blocks (`p -> empty -> target`) when safe.
        let cfg = CfgInfo::reachable(func);
        let mut bypassed = false;
        for ei in 1..func.blocks.len() {
            if !func.blocks[ei].insts.is_empty() || func.blocks[ei].term.kind != TermKind::Branch {
                continue;
            }
            let e_lbl = func.blocks[ei].label.clone();
            let t_lbl = func.blocks[ei].term.then_label.clone();
            if e_lbl == t_lbl {
                continue;
            }
            let Some(&ti) = cfg.index.get(&t_lbl) else {
                continue;
            };
            // Only bypass if target has no phis (or single pred `ei` and we rewrite preds cleanly).
            let target_has_phis = func.blocks[ti].insts.iter().any(|i| i.op == Opcode::Phi);
            if target_has_phis {
                continue;
            }
            let mut did_redirect = false;
            for pi in 0..func.blocks.len() {
                if pi == ei {
                    continue;
                }
                let term = &mut func.blocks[pi].term;
                match term.kind {
                    TermKind::Branch if term.then_label == e_lbl => {
                        term.then_label = t_lbl.clone();
                        did_redirect = true;
                    }
                    TermKind::If => {
                        if term.then_label == e_lbl && term.else_label != t_lbl {
                            term.then_label = t_lbl.clone();
                            did_redirect = true;
                        }
                        if term.else_label == e_lbl && term.then_label != t_lbl {
                            term.else_label = t_lbl.clone();
                            did_redirect = true;
                        }
                    }
                    _ => {}
                }
            }
            if did_redirect {
                remove_unreachable_blocks(func);
                rep.blocks_merged += 1;
                changed = true;
                bypassed = true;
                break;
            }
        }
        if bypassed {
            any = true;
            continue;
        }

        // 5b. Jump-threading: if block `bi` has phis and ends in `if.cmp phi_dst, #imm`,
        //     and predecessor `p` passes a constant making the branch statically known,
        //     redirect `p` directly to the chosen successor when that successor has no phis!
        let cfg = CfgInfo::reachable(func);
        let mut threaded = false;
        for bi in 1..func.blocks.len() {
            if func.blocks[bi].term.kind != TermKind::If {
                continue;
            }
            // Only thread through single-phi blocks whose phi value is used solely by `bi`'s branch!
            if func.blocks[bi].insts.len() != 1 || func.blocks[bi].insts[0].op != Opcode::Phi {
                continue;
            }
            let term = func.blocks[bi].term.clone();
            let Value::VReg(cond_id) = term.a else {
                continue;
            };
            let phi = &func.blocks[bi].insts[0];
            if phi.dst != Value::VReg(cond_id) {
                continue;
            }
            let cond_escapes = func.blocks.iter().enumerate().any(|(oi, ob)| {
                let mut used = false;
                for inst in &ob.insts {
                    for_each_use(inst, |v| {
                        if v == Value::VReg(cond_id) {
                            used = true;
                        }
                    });
                }
                if oi != bi {
                    crate::ops::for_each_term_use(&ob.term, |v| {
                        if v == Value::VReg(cond_id) {
                            used = true;
                        }
                    });
                }
                used
            });
            if cond_escapes {
                continue;
            }
            let b_lbl = func.blocks[bi].label.clone();
            let mut threaded_pred: Option<(usize, String, String)> = None;
            for arg in phi.phi_args() {
                let Value::Imm(av) = arg.value else {
                    continue;
                };
                let decided = match (term.cmp, term.b) {
                    (Cond::NZ, _) => Some(av != 0),
                    (cmp, Value::Imm(bv)) => Some(cmp.holds(av, bv)),
                    _ => None,
                };
                let Some(take_then) = decided else {
                    continue;
                };
                let dest_lbl = if take_then {
                    &term.then_label
                } else {
                    &term.else_label
                };
                let Some(&di) = cfg.index.get(dest_lbl) else {
                    continue;
                };
                if func.blocks[di].insts.iter().any(|i| i.op == Opcode::Phi) {
                    continue;
                }
                if let Some(&pi) = cfg.index.get(&arg.pred)
                    && pi != bi
                    && func.blocks[pi].term.kind == TermKind::Branch
                    && func.blocks[pi].term.then_label == b_lbl
                {
                    threaded_pred = Some((pi, arg.pred.clone(), dest_lbl.clone()));
                    break;
                }
            }
            if let Some((pi, pred_lbl, dest_lbl)) = threaded_pred {
                func.blocks[pi].term.then_label = dest_lbl;
                if let Some(pargs) = func.blocks[bi].insts[0].phi.as_deref_mut() {
                    pargs.retain(|a| a.pred != pred_lbl);
                }
                rep.branches_folded += 1;
                changed = true;
                threaded = true;
                break;
            }
        }
        if threaded {
            any = true;
            continue;
        }

        // 6. Merge block `a -> b` when `a` branches unconditionally to `b`, `b` has only `a` as predecessor, and `b != entry`.
        let cfg = CfgInfo::reachable(func);
        let mut merged = false;
        for ai in 0..func.blocks.len() {
            if func.blocks[ai].term.kind != TermKind::Branch {
                continue;
            }
            let Some(&bi) = cfg.index.get(&func.blocks[ai].term.then_label) else {
                continue;
            };
            if bi == 0 || bi == ai || cfg.pred[bi].len() != 1 || cfg.pred[bi][0] != ai {
                continue;
            }
            // Don't merge if `bi` still has phis (they'd be trivial and caught above, but be safe).
            if func.blocks[bi].insts.iter().any(|i| i.op == Opcode::Phi) {
                continue;
            }
            let b_label = func.blocks[bi].label.clone();
            let a_label = func.blocks[ai].label.clone();
            let b_insts = std::mem::take(&mut func.blocks[bi].insts);
            let b_term = std::mem::take(&mut func.blocks[bi].term);
            let b_hot = func.blocks[bi].hot;
            func.blocks[ai].insts.extend(b_insts);
            func.blocks[ai].term = b_term;
            func.blocks[ai].hot |= b_hot;
            // Rewrite phi predecessor labels pointing to `b_label` -> `a_label`.
            for blk in &mut func.blocks {
                for inst in &mut blk.insts {
                    if inst.op == Opcode::Phi
                        && let Some(phi) = inst.phi.as_deref_mut()
                    {
                        for arg in phi.iter_mut() {
                            if arg.pred == b_label {
                                arg.pred = a_label.clone();
                            }
                        }
                    }
                }
            }
            func.blocks.remove(bi);
            rep.blocks_merged += 1;
            changed = true;
            merged = true;
            break;
        }
        if merged {
            any = true;
            continue;
        }

        if !changed {
            break;
        }
        any = true;
    }
    any
}

/// Replaces every use of a VReg in `subst` transitively across `func`.
pub fn apply_vreg_subst(func: &mut Function, subst: &DetHashMap<u32, Value>) {
    let resolve = |mut v: Value| -> Value {
        let mut steps = 0;
        while let Value::VReg(id) = v {
            if let Some(&next) = subst.get(&id)
                && next != v
                && steps < 64
            {
                v = next;
                steps += 1;
            } else {
                break;
            }
        }
        v
    };
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            for_each_use_mut(inst, |v| *v = resolve(*v));
        }
        for_each_term_use_mut(&mut b.term, |v| *v = resolve(*v));
    }
}

/// If-conversion: turns small diamonds, triangles (`if c { arm } -> join`),
/// return diamonds (`if c { ret a } else { ret b }`), loop-latch branches, and
/// constant-time secret-tainted branches (`ct-branchless`) into branch-free
/// `Opcode::Select`.
pub fn if_convert(func: &mut Function, rep: &mut Report) -> bool {
    let is_ct = !func.facts.secret.is_empty();
    let max_arm_insts = if is_ct { 16 } else { 3 };
    // Compute VRegs holding binary64 Float values (Select is integer-class only).
    let mut float_regs: DetHashSet<u32> = det_set();
    for b in &func.blocks {
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst {
                let is_fp = match inst.op {
                    Opcode::FAdd
                    | Opcode::FSub
                    | Opcode::FMul
                    | Opcode::FDiv
                    | Opcode::FSqrt
                    | Opcode::IntToFloat => true,
                    Opcode::LoadParam => {
                        inst.b
                            .as_imm()
                            .and_then(|idx| func.params.get(idx as usize))
                            == Some(&crate::types::Class::Float)
                    }
                    _ => false,
                };
                if is_fp {
                    float_regs.insert(id);
                }
            }
        }
    }
    loop {
        let mut grew = false;
        for b in &func.blocks {
            for inst in &b.insts {
                if let Value::VReg(id) = inst.dst
                    && !float_regs.contains(&id)
                {
                    let fp = match inst.op {
                        Opcode::Mov => matches!(inst.a, Value::VReg(a) if float_regs.contains(&a)),
                        Opcode::Phi => inst
                            .phi_args()
                            .iter()
                            .any(|a| matches!(a.value, Value::VReg(v) if float_regs.contains(&v))),
                        _ => false,
                    };
                    if fp {
                        float_regs.insert(id);
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    let is_fp_val = |v: Value| matches!(v, Value::VReg(id) if float_regs.contains(&id));

    let mut changed = false;
    loop {
        let cfg = CfgInfo::reachable(func);
        let mut did = false;
        for head_i in 0..func.blocks.len() {
            if func.blocks[head_i].term.kind != TermKind::If {
                continue;
            }
            let head_lbl = func.blocks[head_i].label.clone();
            let then_lbl = func.blocks[head_i].term.then_label.clone();
            let else_lbl = func.blocks[head_i].term.else_label.clone();
            let (Some(&ti), Some(&ei)) = (cfg.index.get(&then_lbl), cfg.index.get(&else_lbl))
            else {
                continue;
            };
            if ti == 0 || ei == 0 || ti == ei || ti == head_i || ei == head_i {
                continue;
            }
            let arm_ok = |blocks: &[Block], idx: usize| {
                let b = &blocks[idx];
                (!b.cold || is_ct)
                    && b.insts.len() <= max_arm_insts
                    && b.insts.iter().all(|i| i.op != Opcode::Phi && is_speculatable(i))
            };

            // Case 1: Return diamond `if c { arm1; ret v1 } else { arm2; ret v2 }` -> `Select; ret`!
            if func.result != crate::types::Class::Float
                && cfg.pred[ti].len() == 1
                && cfg.pred[ei].len() == 1
                && func.blocks[ti].term.kind == TermKind::Return
                && func.blocks[ei].term.kind == TermKind::Return
                && !is_fp_val(func.blocks[ti].term.value)
                && !is_fp_val(func.blocks[ei].term.value)
                && arm_ok(&func.blocks, ti)
                && arm_ok(&func.blocks, ei)
            {
                let cmp = func.blocks[head_i].term.cmp;
                let ca = func.blocks[head_i].term.a;
                let cb = func.blocks[head_i].term.b;
                let tv = func.blocks[ti].term.value;
                let ev = func.blocks[ei].term.value;
                let then_insts = std::mem::take(&mut func.blocks[ti].insts);
                let else_insts = std::mem::take(&mut func.blocks[ei].insts);
                func.blocks[head_i].insts.extend(then_insts);
                func.blocks[head_i].insts.extend(else_insts);
                let sel_dst = Value::VReg(max_vreg(func) + 1);
                func.blocks[head_i].insts.push(Inst {
                    op: Opcode::Select,
                    cmp,
                    dst: sel_dst,
                    a: ca,
                    b: cb,
                    c: tv,
                    d: ev,
                    ..Inst::default()
                });
                func.blocks[head_i].term = Term::ret(sel_dst);
                rep.blocks_merged += 2;
                if is_ct {
                    rep.ct_branches_converted += 1;
                }
                did = true;
                changed = true;
                break;
            }

            // Case 2: Triangle `if c { arm -> join } else -> join` (either polarity)!
            for (arm_is_then, arm_i, join_i, arm_lbl) in [
                (true, ti, ei, then_lbl.clone()),
                (false, ei, ti, else_lbl.clone()),
            ] {
                if cfg.pred[arm_i].len() == 1
                    && func.blocks[arm_i].term.kind == TermKind::Branch
                    && func.blocks[arm_i].term.then_label == func.blocks[join_i].label
                    && cfg.pred[join_i].len() == 2
                    && cfg.pred[join_i].contains(&head_i)
                    && cfg.pred[join_i].contains(&arm_i)
                    && !cfg.dominates(join_i, head_i)
                    && arm_ok(&func.blocks, arm_i)
                {
                    let phi_count = func.blocks[join_i]
                        .insts
                        .iter()
                        .take_while(|i| i.op == Opcode::Phi)
                        .count();
                    if phi_count == 0 && !func.blocks[arm_i].insts.is_empty() {
                        continue;
                    }
                    if func.blocks[join_i].insts[..phi_count].iter().any(|i| {
                        is_fp_val(i.dst) || i.phi_args().iter().any(|a| is_fp_val(a.value))
                    }) {
                        continue;
                    }
                    let cmp = func.blocks[head_i].term.cmp;
                    let ca = func.blocks[head_i].term.a;
                    let cb = func.blocks[head_i].term.b;
                    let join_lbl = func.blocks[join_i].label.clone();
                    let arm_insts = std::mem::take(&mut func.blocks[arm_i].insts);
                    func.blocks[head_i].insts.extend(arm_insts);
                    let mut selects = Vec::with_capacity(phi_count);
                    let arm_lbl_s = arm_lbl.clone();
                    let head_lbl_s = head_lbl.clone();
                    for inst in func.blocks[join_i].insts.drain(..phi_count) {
                        let mut av = Value::None;
                        let mut hv = Value::None;
                        for arg in inst.phi_args() {
                            if arg.pred == arm_lbl_s {
                                av = arg.value;
                            } else if arg.pred == head_lbl_s {
                                hv = arg.value;
                            }
                        }
                        let (c_val, d_val) = if arm_is_then { (av, hv) } else { (hv, av) };
                        selects.push(Inst {
                            op: Opcode::Select,
                            cmp,
                            dst: inst.dst,
                            a: ca,
                            b: cb,
                            c: c_val,
                            d: d_val,
                            ..Inst::default()
                        });
                    }
                    func.blocks[head_i].insts.extend(selects);
                    func.blocks[head_i].term = Term::branch(join_lbl);
                    rep.blocks_merged += 1;
                    if is_ct {
                        rep.ct_branches_converted += 1;
                    }
                    did = true;
                    changed = true;
                    break;
                }
            }
            if did {
                break;
            }

            // Case 3: Classic diamond `if c { then -> join } else { else -> join }`
            if cfg.pred[ti].len() != 1 || cfg.pred[ei].len() != 1 {
                continue;
            }
            if func.blocks[ti].term.kind != TermKind::Branch
                || func.blocks[ei].term.kind != TermKind::Branch
            {
                continue;
            }
            let join_lbl = func.blocks[ti].term.then_label.clone();
            if func.blocks[ei].term.then_label != join_lbl {
                continue;
            }
            let Some(&ji) = cfg.index.get(&join_lbl) else {
                continue;
            };
            if ji == head_i || ji == ti || ji == ei {
                continue;
            }
            if !arm_ok(&func.blocks, ti) || !arm_ok(&func.blocks, ei) {
                continue;
            }
            let phi_count = func.blocks[ji]
                .insts
                .iter()
                .take_while(|i| i.op == Opcode::Phi)
                .count();
            if phi_count == 0
                && (!func.blocks[ti].insts.is_empty() || !func.blocks[ei].insts.is_empty())
            {
                continue;
            }
            if func.blocks[ji].insts[..phi_count].iter().any(|i| {
                is_fp_val(i.dst) || i.phi_args().iter().any(|a| is_fp_val(a.value))
            }) {
                continue;
            }

            let cmp = func.blocks[head_i].term.cmp;
            let ca = func.blocks[head_i].term.a;
            let cb = func.blocks[head_i].term.b;
            let then_insts = std::mem::take(&mut func.blocks[ti].insts);
            let else_insts = std::mem::take(&mut func.blocks[ei].insts);
            func.blocks[head_i].insts.extend(then_insts);
            func.blocks[head_i].insts.extend(else_insts);

            if cfg.pred[ji].len() == 2 {
                // Full diamond merge: replace join phis with Select directly.
                let mut selects = Vec::with_capacity(phi_count);
                for inst in func.blocks[ji].insts.drain(..phi_count) {
                    let mut tv = Value::None;
                    let mut ev = Value::None;
                    for arg in inst.phi_args() {
                        if arg.pred == then_lbl {
                            tv = arg.value;
                        } else if arg.pred == else_lbl {
                            ev = arg.value;
                        }
                    }
                    selects.push(Inst {
                        op: Opcode::Select,
                        cmp,
                        dst: inst.dst,
                        a: ca,
                        b: cb,
                        c: tv,
                        d: ev,
                        ..Inst::default()
                    });
                }
                func.blocks[head_i].insts.extend(selects);
            } else {
                // Loop-latch / multi-pred join: merge `then` and `else` incoming args into one `head` arg via Select!
                let mut selects = Vec::with_capacity(phi_count);
                for (next_reg, inst) in
                    (max_vreg(func) + 1..).zip(func.blocks[ji].insts[..phi_count].iter_mut())
                {
                    let mut tv = Value::None;
                    let mut ev = Value::None;
                    for arg in inst.phi_args() {
                        if arg.pred == then_lbl {
                            tv = arg.value;
                        } else if arg.pred == else_lbl {
                            ev = arg.value;
                        }
                    }
                    let sel = Value::VReg(next_reg);
                    selects.push(Inst {
                        op: Opcode::Select,
                        cmp,
                        dst: sel,
                        a: ca,
                        b: cb,
                        c: tv,
                        d: ev,
                        ..Inst::default()
                    });
                    let phi = inst.phi_args_mut();
                    phi.retain(|a| a.pred != then_lbl && a.pred != else_lbl);
                    phi.push(PhiArg {
                        pred: head_lbl.clone(),
                        value: sel,
                    });
                }
                func.blocks[head_i].insts.extend(selects);
            }
            func.blocks[head_i].term = Term::branch(join_lbl);
            rep.blocks_merged += 2;
            if is_ct {
                rep.ct_branches_converted += 1;
            }
            did = true;
            changed = true;
            break;
        }
        if !did {
            break;
        }
        remove_unreachable_blocks(func);
    }
    if changed {
        simplify_cfg(func, rep);
    }
    changed
}

/// Duplicates tiny phi-only return join blocks (`block join: r = phi [...]; ret r`)
/// back into each unconditional predecessor so tail-recursive calls and accumulator
/// updates sit directly in return blocks (enabling TRE and vectorization!).
pub fn duplicate_phi_returns(func: &mut Function) -> bool {
    let mut changed = false;
    loop {
        let cfg = CfgInfo::reachable(func);
        let mut did = false;
        for ji in 1..func.blocks.len() {
            if func.blocks[ji].term.kind != TermKind::Return {
                continue;
            }
            if func.blocks[ji].insts.iter().any(|i| i.op != Opcode::Phi) {
                continue;
            }
            let join_label = func.blocks[ji].label.clone();
            let ret_val = func.blocks[ji].term.value;
            let ret_phi = func.blocks[ji]
                .insts
                .iter()
                .find(|i| i.dst == ret_val)
                .cloned();

            // Redirect every predecessor that branches unconditionally to `join_label`
            // (used by `eliminate_tail_recursion` to expose both direct and accumulator tail calls).
            let branch_preds: Vec<usize> = cfg.pred[ji]
                .iter()
                .copied()
                .filter(|&p| {
                    p != ji
                        && func.blocks[p].term.kind == TermKind::Branch
                        && func.blocks[p].term.then_label == join_label
                })
                .collect();
            if branch_preds.is_empty() {
                continue;
            }

            let mut redirected_labels = det_set();
            for p in branch_preds {
                let p_lbl = func.blocks[p].label.clone();
                let val_for_p = if let Some(ref phi) = ret_phi {
                    phi.phi_args()
                        .iter()
                        .find(|a| a.pred == p_lbl)
                        .map(|a| a.value)
                        .unwrap_or(ret_val)
                } else {
                    ret_val
                };
                func.blocks[p].term = Term::ret(val_for_p);
                redirected_labels.insert(p_lbl);
            }
            // Prune redirected predecessors from phis in `join` in case any `TermIf` pred remains.
            for inst in &mut func.blocks[ji].insts {
                if let Some(phi) = inst.phi.as_deref_mut() {
                    phi.retain(|a| !redirected_labels.contains(&a.pred));
                }
            }
            remove_unreachable_blocks(func);
            did = true;
            changed = true;
            break;
        }
        if !did {
            break;
        }
    }
    changed
}

/// Tail-recursion elimination (including associative-commutative accumulator
/// conversion for `op(x, self(...))` such as `sum` and `mix` in `array_reduce`!).
///
/// Transforms direct self-recursive calls in tail position (or followed only
/// by an associative-commutative wrapping op `+`, `*`, `^`, `|`, `&` with a
/// loop-independent operand and `ret`) into a loop back to a fresh loop header.
pub fn eliminate_tail_recursion(func: &mut Function, rep: &mut Report) -> bool {
    if func.blocks.is_empty() || func.c.is_some() {
        return false;
    }
    let has_self_call = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == Opcode::Call && i.target == func.name));
    if !has_self_call {
        return false;
    }
    let mut work = func.clone();
    let transformed = eliminate_tail_recursion_inner(&mut work, rep);
    if transformed {
        *func = work;
    }
    transformed
}

fn eliminate_tail_recursion_inner(func: &mut Function, rep: &mut Report) -> bool {
    duplicate_phi_returns(func);

    // Collect parameter registers from entry block's LoadParam prefix.
    let mut param_regs: Vec<(usize, Value)> = Vec::new();
    let mut param_end = 0usize;
    for (ii, inst) in func.blocks[0].insts.iter().enumerate() {
        if inst.op == Opcode::LoadParam {
            if let Value::Imm(idx) = inst.b {
                param_regs.push((idx as usize, inst.dst));
            }
            param_end = ii + 1;
        } else {
            break;
        }
    }
    if param_regs.len() != func.params.len() {
        return false;
    }
    // Map param index -> entry VReg.
    let mut param_vregs = vec![Value::None; func.params.len()];
    for &(idx, v) in &param_regs {
        if idx < param_vregs.len() {
            param_vregs[idx] = v;
        }
    }
    if param_vregs.iter().any(|v| !v.is_vreg()) {
        return false;
    }

    // Inspect all return blocks for direct tail-recursive calls or
    // associative-commutative accumulator tail-recursive calls.
    #[derive(Clone)]
    enum TailSite {
        Direct {
            block_idx: usize,
            call_idx: usize,
            args: SmallVec<[Value; 4]>,
        },
        Accum {
            block_idx: usize,
            call_idx: usize,
            comb_idx: usize,
            op: Opcode,
            other: Value,
            args: SmallVec<[Value; 4]>,
        },
    }

    let mut sites: Vec<TailSite> = Vec::new();
    let mut accum_op: Option<Opcode> = None;
    let mut has_direct = false;

    for (bi, b) in func.blocks.iter().enumerate() {
        if b.term.kind != TermKind::Return {
            continue;
        }
        let ret_val = b.term.value;
        // Case 1: last instruction is `ret_val = call self(args...)` (possibly followed by a mov).
        if let Some(last_i) = b.insts.len().checked_sub(1) {
            let last = &b.insts[last_i];
            if last.op == Opcode::Call
                && last.target == func.name
                && last.dst == ret_val
                && last.args.len() == func.params.len()
            {
                has_direct = true;
                sites.push(TailSite::Direct {
                    block_idx: bi,
                    call_idx: last_i,
                    args: last.args.clone(),
                });
                continue;
            }
            // Case 2: `c = call self(args...)` followed immediately by `r = op(x, c)` or `op(c, x)` and `ret r`.
            if last_i >= 1
                && last.dst == ret_val
                && matches!(
                    last.op,
                    Opcode::Add | Opcode::Mul | Opcode::Xor | Opcode::Or | Opcode::And
                )
            {
                let prev = &b.insts[last_i - 1];
                if prev.op == Opcode::Call
                    && prev.target == func.name
                    && prev.args.len() == func.params.len()
                    && prev.dst.is_vreg()
                    && (last.a == prev.dst || last.b == prev.dst)
                    && last.a != last.b
                {
                    let other = if last.a == prev.dst { last.b } else { last.a };
                    // Ensure `prev.dst` is not used anywhere else.
                    let mut extra_uses = 0usize;
                    for blk in &func.blocks {
                        for inst in &blk.insts {
                            for_each_use(inst, |v| {
                                if v == prev.dst {
                                    extra_uses += 1;
                                }
                            });
                        }
                        crate::ops::for_each_term_use(&blk.term, |v| {
                            if v == prev.dst {
                                extra_uses += 1;
                            }
                        });
                    }
                    if extra_uses == 1 {
                        if let Some(existing) = accum_op {
                            if existing != last.op {
                                return false;
                            }
                        } else {
                            accum_op = Some(last.op);
                        }
                        sites.push(TailSite::Accum {
                            block_idx: bi,
                            call_idx: last_i - 1,
                            comb_idx: last_i,
                            op: last.op,
                            other,
                            args: prev.args.clone(),
                        });
                    }
                }
            }
        }
    }

    if sites.is_empty() {
        return false;
    }
    // Don't mix direct tail calls and accumulator tail calls in the same pass.
    if has_direct && accum_op.is_some() {
        return false;
    }

    // Do not apply TRE if any region is open across the tail call.
    if func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == Opcode::RegionEnter))
    {
        return false;
    }

    let mut next_reg = max_vreg(func) + 1;
    let mut fresh_reg = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };

    // Split entry block after LoadParam into `entry` -> `tail_loop`.
    let mut used_labels: DetHashSet<String> = func.blocks.iter().map(|b| b.label.clone()).collect();
    let mut header_label = "tail_loop".to_owned();
    let mut suffix = 1usize;
    while used_labels.contains(&header_label) {
        header_label = format!("tail_loop{suffix}");
        suffix += 1;
    }
    used_labels.insert(header_label.clone());

    let entry_label = func.blocks[0].label.clone();
    let body_insts: Vec<Inst> = func.blocks[0].insts.drain(param_end..).collect();
    let body_term = std::mem::replace(&mut func.blocks[0].term, Term::branch(header_label.clone()));

    // Allocate loop phis for every parameter.
    let mut phi_regs = Vec::with_capacity(func.params.len());
    let mut param_subst: DetHashMap<u32, Value> = det_map();
    for &pv in &param_vregs {
        let pr = fresh_reg();
        phi_regs.push(pr);
        if let Value::VReg(id) = pv {
            param_subst.insert(id, pr);
        }
    }

    // Optional accumulator phi for associative-commutative tail recursion.
    let accum_identity = accum_op.map(|op| match op {
        Opcode::Add | Opcode::Xor | Opcode::Or => 0u64,
        Opcode::Mul => 1u64,
        Opcode::And => u64::MAX,
        _ => 0u64,
    });
    let accum_phi_reg = accum_op.map(|_| fresh_reg());

    // Build header block (inserted at index 1).
    let mut header = Block::new(header_label.clone());
    for (pi, &pr) in phi_regs.iter().enumerate() {
        header.insts.push(Inst::phi(
            pr,
            vec![PhiArg {
                pred: entry_label.clone(),
                value: param_vregs[pi],
            }],
        ));
    }
    if let (Some(acc_reg), Some(ident)) = (accum_phi_reg, accum_identity) {
        header.insts.push(Inst::phi(
            acc_reg,
            vec![PhiArg {
                pred: entry_label.clone(),
                value: Value::Imm(ident),
            }],
        ));
    }
    header.insts.extend(body_insts);
    header.term = body_term;

    // Rewrite any existing phi args referencing `entry_label` in other blocks to `header_label`.
    for b in func.blocks.iter_mut().skip(1) {
        for inst in &mut b.insts {
            if inst.op == Opcode::Phi
                && let Some(phi) = inst.phi.as_deref_mut()
            {
                for arg in phi.iter_mut() {
                    if arg.pred == entry_label {
                        arg.pred = header_label.clone();
                    }
                }
            }
        }
    }

    func.blocks.insert(1, header);

    // Replace uses of original param VRegs in blocks[1..] with their phi VRegs.
    for b in func.blocks.iter_mut().skip(1) {
        for inst in &mut b.insts {
            if inst.op == Opcode::Phi {
                if let Some(phi) = inst.phi.as_deref_mut() {
                    for arg in phi.iter_mut() {
                        if arg.pred != entry_label
                            && let Value::VReg(id) = arg.value
                            && let Some(&rep_v) = param_subst.get(&id)
                        {
                            arg.value = rep_v;
                        }
                    }
                }
                continue;
            }
            for_each_use_mut(inst, |v| {
                if let Value::VReg(id) = *v
                    && let Some(&rep_v) = param_subst.get(&id)
                {
                    *v = rep_v;
                }
            });
        }
        for_each_term_use_mut(&mut b.term, |v| {
            if let Value::VReg(id) = *v
                && let Some(&rep_v) = param_subst.get(&id)
            {
                *v = rep_v;
            }
        });
    }

    // Rewrite every tail site (adjusted by +1 because we inserted header at index 1;
    // original block 0's body moved to index 1).
    let site_blocks: DetHashSet<usize> = sites
        .iter()
        .map(|s| match s {
            TailSite::Direct { block_idx, .. } | TailSite::Accum { block_idx, .. } => {
                *block_idx + 1
            }
        })
        .collect();

    let mut latch_args: Vec<(String, SmallVec<[Value; 4]>, Option<Value>)> = Vec::new();
    for site in &sites {
        match site {
            TailSite::Direct {
                block_idx,
                call_idx,
                args,
            } => {
                let bi = *block_idx + 1;
                let adj_call_idx = if *block_idx == 0 {
                    // Header has phi_regs.len() phis before body_insts, and param_end LoadParams were removed.
                    *call_idx - param_end + phi_regs.len()
                } else {
                    *call_idx
                };
                let mapped_args: SmallVec<[Value; 4]> = args
                    .iter()
                    .map(|&v| {
                        if let Value::VReg(id) = v {
                            param_subst.get(&id).copied().unwrap_or(v)
                        } else {
                            v
                        }
                    })
                    .collect();
                func.blocks[bi].insts.remove(adj_call_idx);
                func.blocks[bi].term = Term::branch(header_label.clone());
                latch_args.push((func.blocks[bi].label.clone(), mapped_args, None));
            }
            TailSite::Accum {
                block_idx,
                call_idx,
                comb_idx,
                op,
                other,
                args,
            } => {
                let bi = *block_idx + 1;
                let delta = if *block_idx == 0 {
                    let phi_n = phi_regs.len() + 1;
                    phi_n as isize - param_end as isize
                } else {
                    0
                };
                let adj_call = (*call_idx as isize + delta) as usize;
                let adj_comb = (*comb_idx as isize + delta) as usize;
                let mapped_args: SmallVec<[Value; 4]> = args
                    .iter()
                    .map(|&v| {
                        if let Value::VReg(id) = v {
                            param_subst.get(&id).copied().unwrap_or(v)
                        } else {
                            v
                        }
                    })
                    .collect();
                let mapped_other = if let Value::VReg(id) = *other {
                    param_subst.get(&id).copied().unwrap_or(*other)
                } else {
                    *other
                };
                // Remove comb and call, emit `next_acc = op(acc_phi, mapped_other)`.
                func.blocks[bi].insts.remove(adj_comb);
                func.blocks[bi].insts.remove(adj_call);
                let next_acc = fresh_reg();
                func.blocks[bi].insts.push(Inst::new(
                    *op,
                    next_acc,
                    accum_phi_reg.unwrap(),
                    mapped_other,
                ));
                func.blocks[bi].term = Term::branch(header_label.clone());
                latch_args.push((func.blocks[bi].label.clone(), mapped_args, Some(next_acc)));
            }
        }
    }

    // Wire latch incoming edges into header phis.
    for (pred_lbl, args, acc_next) in latch_args {
        for (pi, &av) in args.iter().enumerate() {
            func.blocks[1].insts[pi].phi_args_mut().push(PhiArg {
                pred: pred_lbl.clone(),
                value: av,
            });
        }
        if let Some(av) = acc_next {
            func.blocks[1].insts[phi_regs.len()]
                .phi_args_mut()
                .push(PhiArg {
                    pred: pred_lbl,
                    value: av,
                });
        }
    }

    // For accumulator mode, every remaining non-tail `ret v` must return `op(acc_phi, v)`
    // (or just `acc_phi` if `v == identity`).
    if let (Some(op), Some(acc_reg), Some(ident)) = (accum_op, accum_phi_reg, accum_identity) {
        for (bi, b) in func.blocks.iter_mut().enumerate() {
            if bi == 0 || site_blocks.contains(&bi) || b.term.kind != TermKind::Return {
                continue;
            }
            if b.term.value == Value::Imm(ident) {
                b.term.value = acc_reg;
            } else {
                let combined = fresh_reg();
                let orig = b.term.value;
                b.insts.push(Inst::new(op, combined, acc_reg, orig));
                b.term.value = combined;
            }
        }
    }

    rep.tail_calls_eliminated += sites.len();
    rep.loops_created += 1;
    true
}

/// Continuation-e-class CFG congruence & cross-jumping (`cfg_egraph`):
/// iteratively computes congruence classes of non-entry basic blocks whose
/// alpha-normalized instruction sequences and continuation targets agree
/// (and whose definitions do not escape the block), merging equivalent tails
/// to fixpoint.
pub fn cfg_egraph(func: &mut Function, rep: &mut Report) -> bool {
    if func.blocks.len() <= 2 {
        return false;
    }

    // Identify blocks that have phis or whose defined VRegs are used outside the block.
    let mut def_block: DetHashMap<u32, usize> = det_map();
    for (bi, b) in func.blocks.iter().enumerate() {
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst {
                def_block.insert(id, bi);
            }
        }
    }
    let mut escapes_block = vec![false; func.blocks.len()];
    for (bi, b) in func.blocks.iter().enumerate() {
        for inst in &b.insts {
            for_each_use(inst, |v| {
                if let Value::VReg(id) = v
                    && let Some(&db) = def_block.get(&id)
                    && db != bi
                {
                    escapes_block[db] = true;
                }
            });
        }
        crate::ops::for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v
                && let Some(&db) = def_block.get(&id)
                && db != bi
            {
                escapes_block[db] = true;
            }
        });
    }

    let has_phis: DetHashSet<String> = func
        .blocks
        .iter()
        .filter(|b| b.insts.iter().any(|i| i.op == Opcode::Phi))
        .map(|b| b.label.clone())
        .collect();

    // Continuation e-class map: block label -> canonical representative label.
    let mut class_of: DetHashMap<String, String> = func
        .blocks
        .iter()
        .map(|b| (b.label.clone(), b.label.clone()))
        .collect();

    let mut any_merged = false;
    for _round in 0..8 {
        let mut sig_to_canon: DetHashMap<String, String> = det_map();
        let mut round_changed = false;

        for (bi, b) in func.blocks.iter().enumerate() {
            if bi == 0 || escapes_block[bi] || has_phis.contains(&b.label) {
                continue;
            }
            // Don't merge blocks that feed into a phi-bearing successor (phi pred names differ).
            if b.term.successors().iter().any(|s| has_phis.contains(*s)) {
                continue;
            }
            // Alpha-normalize local VRegs defined within `b` so structurally identical
            // multi-instruction tails unify cleanly!
            let mut local_id: DetHashMap<u32, usize> = det_map();
            let fmt_val = |v: Value, locals: &DetHashMap<u32, usize>| -> String {
                match v {
                    Value::VReg(id) => {
                        if let Some(&li) = locals.get(&id) {
                            format!("L{li}")
                        } else {
                            format!("v{id}")
                        }
                    }
                    other => other.to_string(),
                }
            };
            let mut key = String::with_capacity(64 + b.insts.len() * 24);
            key.push_str(if b.cold { "C|" } else { "W|" });
            for inst in &b.insts {
                key.push_str(inst.op.as_str());
                key.push('.');
                key.push_str(inst.cmp.as_str());
                key.push('(');
                key.push_str(&fmt_val(inst.a, &local_id));
                key.push(',');
                key.push_str(&fmt_val(inst.b, &local_id));
                key.push(',');
                key.push_str(&fmt_val(inst.c, &local_id));
                key.push(',');
                key.push_str(&fmt_val(inst.d, &local_id));
                if !inst.target.is_empty() {
                    key.push('@');
                    key.push_str(&inst.target);
                }
                for &av in &inst.args {
                    key.push(',');
                    key.push_str(&fmt_val(av, &local_id));
                }
                key.push_str(");");
                if let Value::VReg(did) = inst.dst {
                    let next = local_id.len();
                    local_id.insert(did, next);
                }
            }
            let canon_lbl = |l: &str| -> String {
                class_of.get(l).cloned().unwrap_or_else(|| l.to_owned())
            };
            key.push_str(&format!(
                "{:?}:{}:{}:{}:{}:{}",
                b.term.kind,
                b.term.cmp.as_str(),
                fmt_val(b.term.a, &local_id),
                fmt_val(b.term.b, &local_id),
                fmt_val(b.term.value, &local_id),
                match b.term.kind {
                    TermKind::Branch => canon_lbl(&b.term.then_label),
                    TermKind::If => format!(
                        "{}|{}",
                        canon_lbl(&b.term.then_label),
                        canon_lbl(&b.term.else_label)
                    ),
                    _ => String::new(),
                }
            ));

            if let Some(canon) = sig_to_canon.get(&key) {
                let cur = class_of.get(&b.label).cloned().unwrap_or_default();
                if &cur != canon {
                    class_of.insert(b.label.clone(), canon.clone());
                    round_changed = true;
                }
            } else {
                sig_to_canon.insert(key, b.label.clone());
            }
        }
        if !round_changed {
            break;
        }
        any_merged = true;
    }

    if !any_merged {
        return false;
    }

    let mut changed = false;
    let mut merged_count = 0usize;
    for (k, v) in &class_of {
        if k != v {
            merged_count += 1;
        }
    }
    for b in &mut func.blocks {
        match b.term.kind {
            TermKind::Branch => {
                if let Some(c) = class_of.get(&b.term.then_label)
                    && c != &b.term.then_label
                {
                    b.term.then_label = c.clone();
                    changed = true;
                }
            }
            TermKind::If => {
                if let Some(c) = class_of.get(&b.term.then_label)
                    && c != &b.term.then_label
                {
                    b.term.then_label = c.clone();
                    changed = true;
                }
                if let Some(c) = class_of.get(&b.term.else_label)
                    && c != &b.term.else_label
                {
                    b.term.else_label = c.clone();
                    changed = true;
                }
            }
            TermKind::Return | TermKind::Exit => {}
        }
    }
    if changed {
        remove_unreachable_blocks(func);
        rep.blocks_cross_jumped += merged_count;
        rep.cfg_saturations += 1;
    }
    changed
}

/// Pettis-Hansen hot/cold basic-block layout: keeps entry block at index 0,
/// chains hot and non-cold fallthrough successors contiguously, and sinks cold
/// blocks to the tail of the function.
pub fn layout_blocks(func: &mut Function, rep: &mut Report) {
    if func.blocks.len() <= 2 {
        return;
    }
    let cfg = CfgInfo::analyze(func);
    let n = func.blocks.len();
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);

    // Greedy trace construction prioritizing hot blocks, loop interiors, and non-cold fallthroughs.
    let trace_from = |start: usize, placed: &mut [bool], order: &mut Vec<usize>| {
        let mut cur = start;
        loop {
            if placed[cur] {
                break;
            }
            placed[cur] = true;
            order.push(cur);
            // Pick best unplaced non-cold successor (prefer hot, then same/deeper loop, then fallthrough/else).
            let mut best: Option<(i32, usize)> = None;
            for &s in &cfg.succ[cur] {
                if placed[s] || func.blocks[s].cold {
                    continue;
                }
                let mut score = 0i32;
                if func.blocks[s].hot {
                    score += 100;
                }
                if cfg.loop_depth[s] >= cfg.loop_depth[cur] && cfg.loop_depth[s] > 0 {
                    score += 20;
                }
                if func.blocks[cur].term.kind == TermKind::If
                    && func.blocks[s].label == func.blocks[cur].term.then_label
                {
                    score += 5;
                }
                if best.is_none_or(|(bs, _)| score > bs) {
                    best = Some((score, s));
                }
            }
            if let Some((_, next)) = best {
                cur = next;
            } else {
                break;
            }
        }
    };

    // 1. Entry block first.
    trace_from(0, &mut placed, &mut order);

    // 2. Remaining hot blocks in RPO order.
    for &b in &cfg.rpo {
        if !placed[b] && func.blocks[b].hot && !func.blocks[b].cold {
            trace_from(b, &mut placed, &mut order);
        }
    }

    // 3. Remaining non-cold blocks in RPO order.
    for &b in &cfg.rpo {
        if !placed[b] && !func.blocks[b].cold {
            trace_from(b, &mut placed, &mut order);
        }
    }

    // 4. Cold blocks at the end in RPO order.
    for &b in &cfg.rpo {
        if !placed[b] {
            placed[b] = true;
            order.push(b);
        }
    }

    // 5. Any remaining blocks (shouldn't happen after unreachable removal).
    for (i, is_placed) in placed.iter().enumerate() {
        if !*is_placed {
            order.push(i);
        }
    }

    let moved = order.iter().enumerate().any(|(i, &o)| i != o);
    if moved {
        let mut old: Vec<Option<Block>> = func.blocks.drain(..).map(Some).collect();
        func.blocks = order
            .into_iter()
            .map(|i| old[i].take().expect("block placed once"))
            .collect();
        rep.blocks_reordered += 1;
    }
}

/// Checks if a binary opcode is associative and commutative (for helper queries).
pub const fn is_assoc_comm(op: Opcode) -> bool {
    is_commutative(op)
        && matches!(
            op,
            Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
        )
}
