//! Induction-variable rules (`introduce_mus`, `match_mus`) and full e-class
//! member bisimulation (`EclassBisim`, `member_bisimilar`) with descending
//! cycle soundness (`LoopMove`).

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};

use crate::bisim::{LoopMove, STAY};
use crate::graph::{VgOp, commuted_pair};
use crate::loops::Variance;
use crate::prover::{PNode, Prover};
use crate::table::ClassMembers;

/// Maximum `mu` partners matched against one introduced induction variable.
const MAX_MU_PARTNERS: usize = 4;

/// Maximum member pairs compared by `match_mus` / `member_bisimilar`.
const MATCH_STEPS: isize = 1 << 15;

#[derive(Clone, Copy, Debug)]
struct HeadedSpan {
    lo: usize,
    hi: usize,
    mask: u64,
}

/// Full e-class bisimulation search over all class members, assuming a pair on
/// the current recursion path related only when the cycle back to it descends.
pub(crate) struct EclassBisim<'a> {
    p: &'a Prover,
    members: &'a ClassMembers,
    path: Vec<(u32, u32)>,
    into: Vec<LoopMove>,
    on_path: Vec<u32>,
    path_at: DetHashMap<(u32, u32), usize>,
    pub(crate) related: Vec<(u32, u32)>,
    failed: DetHashSet<(u32, u32)>,
    pub(crate) steps: isize,
    headed: DetHashMap<u32, HeadedSpan>,
    head_arena: Vec<u32>,
}

impl<'a> EclassBisim<'a> {
    pub fn new(p: &'a Prover, members: &'a ClassMembers, steps: isize) -> Self {
        Self {
            p,
            members,
            path: Vec::new(),
            into: Vec::new(),
            on_path: vec![0; p.nodes.len()],
            path_at: det_map(),
            related: Vec::new(),
            failed: det_set(),
            steps,
            headed: det_map(),
            head_arena: Vec::new(),
        }
    }

    fn by_header(&mut self, y: u32) -> (usize, usize, u64) {
        if let Some(&s) = self.headed.get(&y) {
            return (s.lo, s.hi, s.mask);
        }
        let lo = self.head_arena.len();
        let mut mask = 0u64;
        let mut link = self.members.first(y);
        while link != 0 {
            let m = link - 1;
            if !self.p.nodes[m as usize].kids.is_empty() {
                self.head_arena.push(m);
                mask |= 1u64 << (self.p.header_hashes[m as usize] & 63);
            }
            link = self.members.next[m as usize];
        }
        let hi = self.head_arena.len();
        let hh = &self.p.header_hashes;
        self.head_arena[lo..hi].sort_unstable_by(|&a, &b| {
            hh[a as usize].cmp(&hh[b as usize]).then_with(|| a.cmp(&b))
        });
        self.headed.insert(y, HeadedSpan { lo, hi, mask });
        (lo, hi, mask)
    }

    pub fn equal(&mut self, x: u32, y: u32) -> bool {
        self.path.clear();
        self.into.clear();
        self.related.clear();
        if self.on_path.len() < self.p.nodes.len() {
            self.on_path.resize(self.p.nodes.len(), 0);
        }
        self.match_pair(x, y, STAY)
    }

    fn match_pair(&mut self, x: u32, y: u32, e: LoopMove) -> bool {
        let mut x = self.p.find(x);
        let mut y = self.p.find(y);
        if x == y {
            return true;
        }
        if y < x {
            std::mem::swap(&mut x, &mut y);
        }
        let key = (x, y);
        if self.on_path[x as usize] > 0
            && self.on_path[y as usize] > 0
            && let Some(&at) = self.path_at.get(&key)
        {
            let mut cycle = e;
            for &into in &self.into[at + 1..] {
                cycle = cycle.then(into);
            }
            return cycle.descends();
        }
        if self.failed.contains(&key) {
            return false;
        }

        let at = self.path.len();
        let mark = self.related.len();
        self.path.push(key);
        self.into.push(e);
        self.on_path[x as usize] += 1;
        self.on_path[y as usize] += 1;
        self.path_at.insert(key, at);

        let mut matched = false;
        let (ylo, yhi, mask) = self.by_header(y);
        if ylo < yhi {
            let mut lx = self.members.first(x);
            'outer: while lx != 0 {
                let mx = lx - 1;
                let hx = self.p.header_hashes[mx as usize];
                if ((mask >> (hx & 63)) & 1) != 0 {
                    let nx = &self.p.nodes[mx as usize];
                    if !nx.kids.is_empty() {
                        let start = ylo
                            + self.head_arena[ylo..yhi]
                                .partition_point(|&m| self.p.header_hashes[m as usize] < hx);
                        let mut k = start;
                        while k < yhi {
                            let my = self.head_arena[k];
                            if self.p.header_hashes[my as usize] != hx {
                                break;
                            }
                            let ny = &self.p.nodes[my as usize];
                            if nx.op == ny.op
                                && nx.imm == ny.imm
                                && nx.text == ny.text
                                && nx.kids.len() == ny.kids.len()
                            {
                                self.steps -= 1;
                                if self.steps < 0 {
                                    break 'outer;
                                }
                                if self.operands(nx, ny) {
                                    self.related.push(key);
                                    matched = true;
                                    break 'outer;
                                }
                                self.related.truncate(mark);
                            }
                            k += 1;
                        }
                    }
                }
                lx = self.members.next[mx as usize];
            }
        }

        self.path.truncate(at);
        self.into.truncate(at);
        self.on_path[x as usize] -= 1;
        self.on_path[y as usize] -= 1;
        self.path_at.remove(&key);

        if !matched && self.steps >= 0 {
            self.failed.insert(key);
        }
        matched
    }

    fn operands(&mut self, nx: &PNode, ny: &PNode) -> bool {
        let comm = commuted_pair(nx.op, nx.kids.len());
        let mark = self.related.len();
        let try_order = |this: &mut Self, swap: bool| -> bool {
            for k in 0..nx.kids.len() {
                let j = match comm {
                    Some(c) if swap && k == c => c + 1,
                    Some(c) if swap && k == c + 1 => c,
                    _ => k,
                };
                if !this.match_pair(nx.kids[k], ny.kids[j], LoopMove::of(nx, k)) {
                    this.related.truncate(mark);
                    return false;
                }
            }
            true
        };
        try_order(self, false) || (comm.is_some() && try_order(self, true))
    }
}

impl Prover {
    /// Applies mu introduction to loop-variant values of the input graph and
    /// matches them with existing mus starting at the same initial value.
    pub(crate) fn introduce_mus(&mut self, n: u32, variance: &mut Variance) -> bool {
        let mut inits: DetHashMap<u64, DetHashMap<u32, Vec<u32>>> = det_map();
        let mut init_ops: DetHashMap<u64, DetHashSet<VgOp>> = det_map();
        let mut depths: Vec<u64> = Vec::new();

        for i in 0..n {
            let nd = &self.nodes[i as usize];
            if nd.op != VgOp::Mu || nd.kids.len() != 2 || nd.is_world() {
                continue;
            }
            let d = nd.imm;
            let r = self.find(nd.kids[0]);
            if !inits.contains_key(&d) {
                inits.insert(d, det_map());
                init_ops.insert(d, det_set());
                depths.push(d);
            }
            let set = inits.get_mut(&d).unwrap();
            let entry = set.entry(r).or_default();
            if entry.is_empty() {
                let ops = init_ops.get_mut(&d).unwrap();
                let mut link = self.classes.first(r);
                while link != 0 {
                    let m = link - 1;
                    ops.insert(self.nodes[m as usize].op);
                    link = self.classes.next[m as usize];
                }
            }
            entry.push(i);
        }
        if depths.is_empty() {
            return false;
        }

        let mut changed = false;
        for i in 0..n.min(self.graph) {
            let (op, arity) = {
                let nd = &self.nodes[i as usize];
                (nd.op, nd.kids.len())
            };
            if arity == 0
                || !(op.is_pure_node(arity) || matches!(op, VgOp::Load | VgOp::LoadB))
            {
                continue;
            }
            let mut innermost: Option<u64> = None;
            for &dd in &depths {
                if innermost.is_none_or(|cur| dd > cur) && variance.is_variant(&self.nodes, dd, i) {
                    innermost = Some(dd);
                }
            }
            let Some(d) = innermost else {
                continue;
            };
            if !init_ops[&d].contains(&op) {
                continue;
            }
            if self
                .loop_work
                .unfold_memo
                .get(&d)
                .is_some_and(|m| m.introduced.contains_key(&i))
            {
                continue;
            }

            let mut memo = self.loop_work.unfold_memo.remove(&d).unwrap_or_default();
            let s = self.unfold_sigma(d, i, &mut memo, variance);
            let Some(s) = s else {
                self.loop_work.unfold_memo.insert(d, memo);
                continue;
            };
            let sr = self.find(s);
            let others = inits[&d].get(&sr);
            if others.is_none_or(|o| o.is_empty()) {
                self.loop_work.unfold_memo.insert(d, memo);
                continue;
            }
            let nx_opt = self.unfold_next(d, i, &mut memo, variance);
            let Some(mut nx) = nx_opt else {
                self.loop_work.unfold_memo.insert(d, memo);
                continue;
            };
            if matches!(op, VgOp::Add | VgOp::Sub | VgOp::Mul | VgOp::Shl) {
                let Some(delta) = self.add_node(VgOp::Sub, 0, None, &[nx, i]) else {
                    self.loop_work.unfold_memo.insert(d, memo);
                    return changed;
                };
                let Some(sum) = self.add_node(VgOp::Add, 0, None, &[i, delta]) else {
                    self.loop_work.unfold_memo.insert(d, memo);
                    return changed;
                };
                nx = sum;
            }
            let Some(m) = self.add_node(VgOp::Mu, d, None, &[s, nx]) else {
                self.loop_work.unfold_memo.insert(d, memo);
                return changed;
            };
            memo.introduced.insert(i, m);
            for &o in others.unwrap().iter().take(MAX_MU_PARTNERS) {
                memo.pairs.push((i, o));
            }
            memo.fresh = true;
            self.loop_work.unfold_memo.insert(d, memo);
            changed = self.union(i, m) || changed;
        }

        self.match_mus(&depths) || changed
    }

    fn match_mus(&mut self, depths: &[u64]) -> bool {
        let mut changed = false;
        let mut remaining_steps = MATCH_STEPS;

        for &d in depths {
            let skip = match self.loop_work.unfold_memo.get(&d) {
                None => true,
                Some(m) => m.pairs.is_empty() || (!m.fresh && m.matched_at == self.unions),
            };
            if skip {
                continue;
            }
            let mut memo = self.loop_work.unfold_memo.remove(&d).unwrap();
            let old_pairs = std::mem::take(&mut memo.pairs);
            let mut live = Vec::with_capacity(old_pairs.len());
            let mut to_union: Vec<(u32, u32)> = Vec::new();

            {
                let mut bisim = EclassBisim::new(self, &self.classes, remaining_steps);
                for (px, py) in old_pairs {
                    let x = self.find(px);
                    let y = self.find(py);
                    if x == y {
                        continue;
                    }
                    if bisim.steps > 0 && bisim.equal(x, y) {
                        to_union.extend_from_slice(&bisim.related);
                        continue;
                    }
                    live.push((px, py));
                }
                remaining_steps = bisim.steps;
            }

            for (u, v) in to_union {
                changed = self.union(u, v) || changed;
            }
            memo.pairs = live;
            memo.fresh = false;
            memo.matched_at = self.unions;
            self.loop_work.unfold_memo.insert(d, memo);
        }
        changed
    }

    /// Decides whether classes `a` and `b` are related by `EclassBisim` over
    /// the final classes within `MATCH_STEPS` member comparisons.
    pub(crate) fn member_bisimilar(&self, a: u32, b: u32) -> bool {
        let n = self.nodes.len();
        let mut members = ClassMembers::default();
        members.reset(n);
        for i in (0..n).rev() {
            let r = self.find(i as u32) as usize;
            members.next[i] = members.heads[r];
            members.heads[r] = (i as u32) + 1;
        }
        let mut bs = EclassBisim::new(self, &members, MATCH_STEPS);
        bs.equal(a, b)
    }
}
