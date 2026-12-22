//! Gamma rules: condition decomposition, arm assumption propagation,
//! operation factoring, identity factoring, atom ordering (in ordered retry),
//! boolean normalization, De Morgan, `same_operands`, and associative-commutative
//! `and`/`or` chain flattening.

use hi_base::{SmallVec, Sym};

use crate::graph::{SYM_W, VgOp};
use crate::prover::{PNode, Prover};
use crate::ranges::RangeWork;
use crate::table::{IdTable, append_union_sorted, union_sorted};

/// Maximum members of one class considered by factoring rules.
const GAMMA_MEMBERS: usize = 16;

/// Maximum leaves collected in one flattened `and`/`or` chain.
const AC_LEAVES: usize = 32;

const ASSUME_VISITING: i32 = -1;

#[inline]
fn assume_key(x: u32, c: u32, holds: bool) -> u64 {
    ((x as u64) << 32) | ((c as u64) << 1) | u64::from(holds)
}

#[inline]
pub(crate) fn world_operand(op: VgOp, arity: usize, k: usize) -> bool {
    k == 0
        && !op.is_pure_node(arity)
        && op != VgOp::CallV
        && op != VgOp::Proj
        && !op.is_structural()
}

#[inline]
pub(crate) fn gamma_world(op: VgOp, arity: usize, k: usize) -> Option<Sym> {
    if world_operand(op, arity, k) {
        Some(*SYM_W)
    } else {
        None
    }
}

#[inline]
fn same_head(a: &PNode, b: &PNode) -> bool {
    a.op == b.op && a.imm == b.imm && a.text == b.text && a.kids.len() == b.kids.len()
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Span {
    pub lo: u32,
    pub hi: u32,
    pub done: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CondForm {
    pub op: VgOp,
    pub x: u32,
    pub y: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ChainLeaves {
    pub lo: u32,
    pub hi: u32,
    pub ok: bool,
    pub set: bool,
}

/// Reusable per-round memos for gamma, boolean, proposition, and choice rules.
#[derive(Clone, Debug, Default)]
pub(crate) struct GammaWork {
    size: usize,
    bools: Vec<u8>, // 1 known 0/1, 2 not, 3 in progress, 0 unknown
    heads: Vec<Span>,
    head_arena: Vec<u32>,
    assumed: IdTable,
    assume_exhausted: bool,
    forms: Vec<Span>,
    form_arena: Vec<CondForm>,
    gamma_of: Vec<i32>, // m+1, -1 none, 0 unknown
    atoms: Vec<u8>,     // 1 atom, 2 not, 0 unknown
    tops: Vec<i32>,     // root+1, -1 none, 0 unknown
    negated_of: Vec<i32>,
    negated_at: Vec<u32>,
    pub(crate) partner_spans: Vec<Span>,
    pub(crate) flip_at: Vec<u32>,
    pub(crate) flip_arena: Vec<u32>,
    pub(crate) flip_epoch: u32,
    pub(crate) conj_spans: Vec<Span>,
    pub(crate) conj_at: Vec<u32>,
    pub(crate) conj_arena: Vec<(u32, u32)>,
    pub(crate) conj_keys: Vec<u64>,
    pub(crate) conj_seen: Vec<bool>,
    chains: [Vec<ChainLeaves>; 2],
    pub(crate) chain_arena: Vec<u32>,
    pair_scratch: Vec<i32>,
    expanding: Vec<bool>,
}

impl GammaWork {
    pub fn reset(&mut self, n: usize) {
        self.size = 0;
        self.resize(n);
        self.head_arena.clear();
        self.form_arena.clear();
        self.chain_arena.clear();
        self.flip_arena.clear();
        self.conj_arena.clear();
        self.flip_epoch = 0;
        let used = self.assumed.used;
        self.assumed.reset(used);
        self.assume_exhausted = false;
    }

    #[inline]
    pub(crate) fn fit(&mut self, c: u32, node_count: usize) {
        if (c as usize) < self.size {
            return;
        }
        let target = node_count.max(self.size * 2).max((c as usize) + 1);
        self.resize(target);
    }

    fn resize(&mut self, n: usize) {
        let keep = self.size;
        fn grow_zero<T: Clone + Default>(v: &mut Vec<T>, keep: usize, n: usize) {
            v.truncate(keep);
            v.resize(n, T::default());
            if keep == 0 {
                // Already freshly resized from 0.
            } else {
                for slot in &mut v[keep..n] {
                    *slot = T::default();
                }
            }
        }
        if keep == 0 {
            self.bools.clear();
            self.heads.clear();
            self.forms.clear();
            self.gamma_of.clear();
            self.atoms.clear();
            self.tops.clear();
            self.negated_of.clear();
            self.negated_at.clear();
            self.partner_spans.clear();
            self.flip_at.clear();
            self.conj_spans.clear();
            self.conj_at.clear();
            self.chains[0].clear();
            self.chains[1].clear();
            self.expanding.clear();
        }
        grow_zero(&mut self.bools, keep, n);
        grow_zero(&mut self.heads, keep, n);
        grow_zero(&mut self.forms, keep, n);
        grow_zero(&mut self.gamma_of, keep, n);
        grow_zero(&mut self.atoms, keep, n);
        grow_zero(&mut self.tops, keep, n);
        grow_zero(&mut self.negated_of, keep, n);
        grow_zero(&mut self.negated_at, keep, n);
        grow_zero(&mut self.partner_spans, keep, n);
        grow_zero(&mut self.flip_at, keep, n);
        grow_zero(&mut self.conj_spans, keep, n);
        grow_zero(&mut self.conj_at, keep, n);
        grow_zero(&mut self.chains[0], keep, n);
        grow_zero(&mut self.chains[1], keep, n);
        grow_zero(&mut self.expanding, keep, n);
        self.size = n;
    }

    pub(crate) fn heads_of(&mut self, p: &Prover, c: u32) -> (usize, usize) {
        self.fit(c, p.nodes.len());
        let s = self.heads[c as usize];
        if s.done {
            return (s.lo as usize, s.hi as usize);
        }
        let lo = self.head_arena.len();
        let mut seen = 0usize;
        let mut link = p.classes.first(c);
        while link != 0 && seen < GAMMA_MEMBERS {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if !nd.op.is_structural() {
                seen += 1;
                let mut dup = false;
                for &prev in &self.head_arena[lo..] {
                    let h = &p.nodes[prev as usize];
                    if same_head(h, nd)
                        && (nd.op != VgOp::Proj || p.find(h.kids[0]) == p.find(nd.kids[0]))
                    {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    self.head_arena.push(m);
                }
            }
            link = p.classes.next[m as usize];
        }
        let hi = self.head_arena.len();
        self.heads[c as usize] = Span {
            lo: lo as u32,
            hi: hi as u32,
            done: true,
        };
        (lo, hi)
    }

    pub(crate) fn is_bool(&mut self, p: &Prover, x: u32) -> bool {
        let c = p.find(x);
        self.fit(c, p.nodes.len());
        match self.bools[c as usize] {
            1 => return true,
            2 | 3 => return false,
            _ => {}
        }
        self.bools[c as usize] = 3;
        let mut ok = p.konst.at(c).is_some_and(|v| v <= 1);
        let mut link = p.classes.first(c);
        while link != 0 && !ok {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            ok = match nd.op {
                VgOp::SetEq
                | VgOp::SetNe
                | VgOp::SetLt
                | VgOp::SetLe
                | VgOp::SetGt
                | VgOp::SetGe => nd.kids.len() == 2,
                VgOp::And | VgOp::Or | VgOp::Xor => {
                    nd.kids.len() == 2 && self.is_bool(p, nd.kids[0]) && self.is_bool(p, nd.kids[1])
                }
                VgOp::Gamma => {
                    nd.kids.len() == 3
                        && nd.text.is_none()
                        && self.is_bool(p, nd.kids[1])
                        && self.is_bool(p, nd.kids[2])
                }
                VgOp::Eta => nd.kids.len() == 2 && nd.text.is_none() && self.is_bool(p, nd.kids[1]),
                _ => false,
            };
            link = p.classes.next[m as usize];
        }
        self.bools[c as usize] = if ok { 1 } else { 2 };
        ok
    }

    pub(crate) fn gamma(
        &mut self,
        p: &mut Prover,
        c: u32,
        t: u32,
        f: u32,
        w: Option<Sym>,
    ) -> Option<u32> {
        if p.find(t) == p.find(f) {
            return Some(t);
        }
        if let Some(v) = p.konst.at(p.find(c)) {
            return Some(if v != 0 { t } else { f });
        }
        p.add_node(VgOp::Gamma, 0, w, &[c, t, f])
    }

    pub(crate) fn condition_forms(&mut self, p: &Prover, c: u32) -> (usize, usize) {
        self.fit(c, p.nodes.len());
        let s = self.forms[c as usize];
        if s.done {
            return (s.lo as usize, s.hi as usize);
        }
        let lo = self.form_arena.len();
        let mut link = p.classes.first(c);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.kids.len() == 2
                && matches!(nd.op, VgOp::Xor | VgOp::SetEq | VgOp::And | VgOp::Or)
            {
                self.form_arena.push(CondForm {
                    op: nd.op,
                    x: nd.kids[0],
                    y: nd.kids[1],
                });
            }
            link = p.classes.next[m as usize];
        }
        let hi = self.form_arena.len();
        self.forms[c as usize] = Span {
            lo: lo as u32,
            hi: hi as u32,
            done: true,
        };
        (lo, hi)
    }

    pub(crate) fn assume(
        &mut self,
        p: &mut Prover,
        x: u32,
        c: u32,
        holds: bool,
    ) -> Option<u32> {
        if self.assume_exhausted {
            return None;
        }
        let root = p.find(x);
        let key = assume_key(root, p.find(c), holds);
        match self.assumed.get(key) {
            0 => {}
            ASSUME_VISITING => return Some(x),
            y => return Some((y - 1) as u32),
        }
        self.assumed.put(key, ASSUME_VISITING);
        let Some(y) = self.assume_gamma(p, x, root, c, holds) else {
            self.assume_exhausted = true;
            return None;
        };
        self.assumed.put(key, (y as i32) + 1);
        Some(y)
    }

    fn assume_gamma(
        &mut self,
        p: &mut Prover,
        x: u32,
        root: u32,
        c: u32,
        holds: bool,
    ) -> Option<u32> {
        let Some(m) = self.first_gamma(p, root) else {
            return Some(x);
        };
        let (k0, k1, k2, text) = {
            let nd = &p.nodes[m as usize];
            (nd.kids[0], nd.kids[1], nd.kids[2], nd.text)
        };
        let same = p.find(k0) == p.find(c);
        let negated = self.negates(p, k0, c);
        if same || negated {
            let arm = if holds != negated { k1 } else { k2 };
            return self.assume(p, arm, c, holds);
        }
        let t = self.assume(p, k1, c, holds)?;
        let f = self.assume(p, k2, c, holds)?;
        if p.find(t) == p.find(k1) && p.find(f) == p.find(k2) {
            return Some(x);
        }
        self.gamma(p, k0, t, f, text)
    }

    fn first_gamma(&mut self, p: &Prover, root: u32) -> Option<u32> {
        self.fit(root, p.nodes.len());
        let cached = self.gamma_of[root as usize];
        if cached != 0 {
            return if cached > 0 {
                Some((cached - 1) as u32)
            } else {
                None
            };
        }
        let mut found = None;
        let mut link = p.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::Gamma && nd.kids.len() == 3 && self.atomic(p, nd.kids[0]) {
                found = Some(m);
                break;
            }
            link = p.classes.next[m as usize];
        }
        self.fit(root, p.nodes.len());
        self.gamma_of[root as usize] = match found {
            Some(m) => (m as i32) + 1,
            None => -1,
        };
        found
    }

    fn top(&mut self, p: &Prover, x: u32) -> Option<u32> {
        let root = p.find(x);
        self.fit(root, p.nodes.len());
        let cached = self.tops[root as usize];
        if cached > 0 {
            return Some(p.find((cached - 1) as u32));
        }
        if cached < 0 {
            return None;
        }
        let mut best: Option<u32> = None;
        let mut link = p.classes.first(root);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::Gamma && nd.kids.len() == 3 && self.atomic(p, nd.kids[0]) {
                let k = p.find(nd.kids[0]);
                if best.is_none_or(|b| k < b) {
                    best = Some(k);
                }
            }
            link = p.classes.next[m as usize];
        }
        self.fit(root, p.nodes.len());
        self.tops[root as usize] = match best {
            Some(b) => (b as i32) + 1,
            None => -1,
        };
        best
    }

    fn order(
        &mut self,
        p: &mut Prover,
        c: u32,
        t: u32,
        f: u32,
        w: Option<Sym>,
    ) -> Option<u32> {
        let c = p.find(c);
        let mut d = c;
        if let Some(x) = self.top(p, t)
            && x < d
        {
            d = x;
        }
        if let Some(x) = self.top(p, f)
            && x < d
        {
            d = x;
        }
        if d == c {
            return None;
        }
        let ct_t = self.cofactor(p, t, d, true);
        let cf_t = self.cofactor(p, f, d, true);
        let hi = self.gamma(p, c, ct_t, cf_t, w)?;
        let ct_f = self.cofactor(p, t, d, false);
        let cf_f = self.cofactor(p, f, d, false);
        let lo = self.gamma(p, c, ct_f, cf_f, w)?;
        self.gamma(p, d, hi, lo, w)
    }

    fn cofactor(&mut self, p: &Prover, x: u32, d: u32, holds: bool) -> u32 {
        let mut link = p.classes.first(p.find(x));
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.op == VgOp::Gamma && nd.kids.len() == 3 {
                let same = p.find(nd.kids[0]) == d;
                let negated = self.negates(p, nd.kids[0], d);
                if same || negated {
                    return if holds != negated {
                        nd.kids[1]
                    } else {
                        nd.kids[2]
                    };
                }
            }
            link = p.classes.next[m as usize];
        }
        x
    }

    pub(crate) fn atomic(&mut self, p: &Prover, c: u32) -> bool {
        let c = p.find(c);
        self.fit(c, p.nodes.len());
        let a = self.atoms[c as usize];
        if a != 0 {
            return a == 1;
        }
        let neg_y = self.negated(p, c);
        let mut atom = neg_y.is_none();
        if let Some(y) = neg_y
            && self.negated(p, y).is_some()
        {
            atom = c < p.find(y);
        }
        let (lo, hi) = self.condition_forms(p, c);
        for idx in lo..hi {
            let fm = self.form_arena[idx];
            if matches!(fm.op, VgOp::And | VgOp::Or)
                && self.is_bool(p, fm.x)
                && self.is_bool(p, fm.y)
                && (!p.ordered || self.decomposes(p, fm.op, c))
            {
                atom = false;
            }
        }
        self.fit(c, p.nodes.len());
        self.atoms[c as usize] = if atom { 1 } else { 2 };
        atom
    }

    fn decomposes(&mut self, p: &Prover, op: VgOp, c: u32) -> bool {
        let Some((lo, hi)) = self.leaves_of(p, op, c) else {
            return true;
        };
        let mut others = 0usize;
        for &l in &self.chain_arena[lo..hi] {
            if p.konst.at(l).is_none() && l != c {
                others += 1;
            }
        }
        others >= 2
    }

    fn factor(&mut self, p: &mut Prover, c: u32, t: u32, f: u32) -> Option<u32> {
        let (ft_lo, ft_hi) = self.heads_of(p, p.find(f));
        if ft_lo == ft_hi {
            return None;
        }
        let (at_lo, at_hi) = self.heads_of(p, p.find(t));

        let effects = |p: &Prover, a_id: u32, b_id: u32| -> Option<(u32, u32)> {
            let ea_id = p.nodes[a_id as usize].kids[0];
            let eb_id = p.nodes[b_id as usize].kids[0];
            let ea = &p.nodes[ea_id as usize];
            let eb = &p.nodes[eb_id as usize];
            if !ea.op.is_structural()
                && !ea.op.is_pure_node(ea.kids.len())
                && ea.op != VgOp::Proj
                && same_head(ea, eb)
            {
                Some((ea_id, eb_id))
            } else {
                None
            }
        };

        let mut proj: Option<(u32, u32)> = None;
        'search: for ai in at_lo..at_hi {
            let at = self.head_arena[ai];
            for bi in ft_lo..ft_hi {
                let m = self.head_arena[bi];
                if !same_head(&p.nodes[at as usize], &p.nodes[m as usize]) {
                    continue;
                }
                if p.nodes[at as usize].op != VgOp::Proj {
                    if proj.is_some() {
                        break;
                    }
                    return self.merged(p, c, at, m);
                }
                let Some((ea_id, eb_id)) = effects(p, at, m) else {
                    continue;
                };
                let ea = &p.nodes[ea_id as usize];
                let eb = &p.nodes[eb_id as usize];
                if !ea.kids.is_empty() && p.find(ea.kids[0]) == p.find(eb.kids[0]) {
                    proj = Some((at, m));
                    break 'search;
                }
                if proj.is_none() {
                    proj = Some((at, m));
                }
            }
        }
        let (pa, pb) = proj?;
        let (ea_id, eb_id) = effects(p, pa, pb)?;
        let e = self.merged(p, c, ea_id, eb_id)?;
        let imm = p.nodes[pa as usize].imm;
        p.add_node(VgOp::Proj, imm, None, &[e])
    }

    fn merged(&mut self, p: &mut Prover, c: u32, a_id: u32, b_id: u32) -> Option<u32> {
        let (op, imm, text, a_kids, b_kids) = {
            let a = &p.nodes[a_id as usize];
            let b = &p.nodes[b_id as usize];
            (a.op, a.imm, a.text, a.kids.clone(), b.kids.clone())
        };
        let arity = a_kids.len();
        let mut kids: SmallVec<[u32; 8]> = SmallVec::with_capacity(arity);
        for k in 0..arity {
            let g = self.gamma(p, c, a_kids[k], b_kids[k], gamma_world(op, arity, k))?;
            kids.push(g);
        }
        p.add_node(op, imm, text, &kids)
    }

    fn factor_identity(&mut self, p: &mut Prover, c: u32, t: u32, f: u32) -> Option<u32> {
        let zero = p.add_const(0)?;
        let operand = |p: &Prover, arm: u32, base: u32| -> Option<(VgOp, u64, u32)> {
            let base = p.find(base);
            let mut seen = 0usize;
            let mut link = p.classes.first(p.find(arm));
            while link != 0 && seen < GAMMA_MEMBERS {
                let mid = link - 1;
                let m = &p.nodes[mid as usize];
                if !m.op.is_structural() {
                    seen += 1;
                    if m.op.has_zero_right_identity() && m.kids.len() == 2 && m.text.is_none() {
                        if p.find(m.kids[0]) == base {
                            return Some((m.op, m.imm, m.kids[1]));
                        }
                        if m.op.is_commutative() && p.find(m.kids[1]) == base {
                            return Some((m.op, m.imm, m.kids[0]));
                        }
                    }
                }
                link = p.classes.next[mid as usize];
            }
            None
        };
        if let Some((op, imm, a)) = operand(p, t, f) {
            let g = self.gamma(p, c, a, zero, None)?;
            return p.add_node(op, imm, None, &[f, g]);
        }
        if let Some((op, imm, b)) = operand(p, f, t) {
            let g = self.gamma(p, c, zero, b, None)?;
            return p.add_node(op, imm, None, &[t, g]);
        }
        None
    }

    pub(crate) fn negated(&mut self, p: &Prover, z: u32) -> Option<u32> {
        let c = p.find(z);
        self.fit(c, p.nodes.len());
        let epoch = p.unions.wrapping_add(1);
        if self.negated_at[c as usize] == epoch {
            let y = self.negated_of[c as usize];
            return if y > 0 { Some((y - 1) as u32) } else { None };
        }
        let mut found = None;
        let mut link = p.classes.first(c);
        while link != 0 {
            let m = link - 1;
            let nd = &p.nodes[m as usize];
            if nd.kids.len() == 2
                && matches!(nd.op, VgOp::Xor | VgOp::SetEq)
                && let Some((x, v)) = const_operand(p, nd)
                && ((nd.op == VgOp::Xor && v == 1) || (nd.op == VgOp::SetEq && v == 0))
                && self.is_bool(p, x)
            {
                found = Some(x);
                break;
            }
            link = p.classes.next[m as usize];
        }
        self.fit(c, p.nodes.len());
        self.negated_at[c as usize] = epoch;
        self.negated_of[c as usize] = match found {
            Some(y) => (y as i32) + 1,
            None => -1,
        };
        found
    }

    fn nest(
        &mut self,
        p: &mut Prover,
        op: VgOp,
        c: u32,
        t: u32,
        f: u32,
        w: Option<Sym>,
    ) -> Option<u32> {
        let (lo, hi) = self.leaves_of(p, op, c)?;
        if hi - lo < 2 {
            return None;
        }
        let leaves: SmallVec<[u32; 8]> = SmallVec::from_slice(&self.chain_arena[lo..hi]);
        for &l in &leaves {
            if !self.is_bool(p, l) {
                return None;
            }
        }
        let mut g = if op == VgOp::And { t } else { f };
        for &leaf in leaves.iter().rev() {
            let (mut then_arm, mut else_arm) = if op == VgOp::Or { (t, g) } else { (g, f) };
            let mut cond = leaf;
            if let Some(y) = self.negated(p, cond) {
                cond = y;
                std::mem::swap(&mut then_arm, &mut else_arm);
            }
            g = self.gamma(p, cond, then_arm, else_arm, w)?;
        }
        Some(g)
    }

    pub(crate) fn leaves_of(&mut self, p: &Prover, op: VgOp, c: u32) -> Option<(usize, usize)> {
        let c = p.find(c);
        let k = usize::from(op == VgOp::Or);
        self.fit(c, p.nodes.len());
        let m = self.chains[k][c as usize];
        if m.set {
            return if m.ok {
                Some((m.lo as usize, m.hi as usize))
            } else {
                None
            };
        }
        if self.expanding[c as usize] {
            let lo = self.chain_arena.len();
            self.chain_arena.push(c);
            return Some((lo, lo + 1));
        }
        let mut entry = ChainLeaves {
            lo: 0,
            hi: 0,
            ok: true,
            set: true,
        };
        if let Some((k0, k1)) = op_member_kids(p, c, op) {
            self.expanding[c as usize] = true;
            let ra = self.leaves_of(p, op, k0);
            let rb = self.leaves_of(p, op, k1);
            self.expanding[c as usize] = false;
            if let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (ra, rb) {
                let lo = self.chain_arena.len();
                let mut merged = Vec::with_capacity((a_hi - a_lo) + (b_hi - b_lo));
                append_union_sorted(
                    &mut merged,
                    &self.chain_arena[a_lo..a_hi],
                    &self.chain_arena[b_lo..b_hi],
                );
                self.chain_arena.extend_from_slice(&merged);
                let hi = self.chain_arena.len();
                entry.lo = lo as u32;
                entry.hi = hi as u32;
                entry.ok = hi - lo <= AC_LEAVES;
            } else {
                entry.ok = false;
            }
        } else {
            let lo = self.chain_arena.len();
            self.chain_arena.push(c);
            entry.lo = lo as u32;
            entry.hi = (lo + 1) as u32;
        }
        self.fit(c, p.nodes.len());
        self.chains[k][c as usize] = entry;
        if entry.ok {
            Some((entry.lo as usize, entry.hi as usize))
        } else {
            None
        }
    }

    fn chain(&mut self, p: &Prover, op: VgOp, kids: &[u32]) -> Option<Vec<u32>> {
        let mut leaves: Vec<u32> = Vec::new();
        for &k in kids {
            let (lo, hi) = self.leaves_of(p, op, k)?;
            leaves = union_sorted(&leaves, &self.chain_arena[lo..hi]);
            if leaves.len() > AC_LEAVES {
                return None;
            }
        }
        Some(leaves)
    }

    fn rebuild(&mut self, p: &mut Prover, op: VgOp, leaves: &mut [u32]) -> Option<u32> {
        leaves.sort_unstable();
        let mut acc = leaves[0];
        for &l in &leaves[1..] {
            acc = p.add_node(op, 0, None, &[acc, l])?;
        }
        Some(acc)
    }

    fn merge_adjacent(&mut self, p: &mut Prover, mut leaves: Vec<u32>) -> Option<Vec<u32>> {
        let mut sets: Vec<Option<Vec<u32>>> = Vec::with_capacity(leaves.len());
        for &l in &leaves {
            if !self.is_bool(p, l) || op_member_kids(p, p.find(l), VgOp::And).is_none() {
                sets.push(None);
                continue;
            }
            if let Some(mut set) = self.chain(p, VgOp::And, &[l])
                && set.len() >= 2
                && set.iter().all(|&x| self.is_bool(p, x))
            {
                set.sort_unstable();
                sets.push(Some(set));
            } else {
                sets.push(None);
            }
        }
        let mut again = true;
        while again {
            again = false;
            'search: for i in 0..leaves.len() {
                for j in (i + 1)..leaves.len() {
                    let (Some(a), Some(b)) = (&sets[i], &sets[j]) else {
                        continue;
                    };
                    if a.len() != b.len() {
                        continue;
                    }
                    let mut da: Option<u32> = None;
                    let mut db: Option<u32> = None;
                    let mut common = Vec::with_capacity(a.len() - 1);
                    let (mut k, mut m) = (0, 0);
                    let mut ok_diff = true;
                    while k < a.len() || m < b.len() {
                        if m == b.len() || (k < a.len() && a[k] < b[m]) {
                            if da.is_some() {
                                ok_diff = false;
                                break;
                            }
                            da = Some(a[k]);
                            k += 1;
                        } else if k == a.len() || b[m] < a[k] {
                            if db.is_some() {
                                ok_diff = false;
                                break;
                            }
                            db = Some(b[m]);
                            m += 1;
                        } else {
                            common.push(a[k]);
                            k += 1;
                            m += 1;
                        }
                    }
                    if !ok_diff {
                        continue;
                    }
                    let (Some(da), Some(db)) = (da, db) else {
                        continue;
                    };
                    if !self.negates(p, da, db) {
                        continue;
                    }
                    let x = self.rebuild(p, VgOp::And, &mut common)?;
                    leaves[i] = p.find(x);
                    sets[i] = if common.len() >= 2 { Some(common) } else { None };
                    leaves.remove(j);
                    sets.remove(j);
                    again = true;
                    break 'search;
                }
            }
        }
        leaves.sort_unstable();
        leaves.dedup();
        Some(leaves)
    }

    fn simplify_chain(
        &mut self,
        p: &mut Prover,
        op: VgOp,
        leaves: Vec<u32>,
    ) -> Option<(Vec<u32>, Option<u64>)> {
        let is_and = op == VgOp::And;
        let mut cv = if is_and { u64::MAX } else { 0u64 };
        let mut out = Vec::with_capacity(leaves.len());
        for l in leaves {
            if let Some(k) = p.konst.at(l) {
                if is_and {
                    cv &= k;
                } else {
                    cv |= k;
                }
            } else {
                out.push(l);
            }
        }
        if out.is_empty() || (is_and && cv == 0) || (!is_and && cv == u64::MAX) {
            return Some((Vec::new(), Some(cv)));
        }
        let mut bools = true;
        for &l in &out {
            bools = bools && self.is_bool(p, l);
        }
        self.pair_scratch.clear();
        for &l in &out {
            let x = p.find(l);
            let px = self.partner(p, x);
            self.pair_scratch.push(x as i32);
            self.pair_scratch.push(px);
        }
        let scratch_len = self.pair_scratch.len();
        let pairs: SmallVec<[i32; 32]> = SmallVec::from_slice(&self.pair_scratch[..scratch_len]);

        for a in 0..out.len() {
            let x = out[a];
            if (!is_and && !bools) || !self.is_bool(p, x) {
                continue;
            }
            let rx = pairs[2 * a];
            let px = pairs[2 * a + 1];
            for b in (a + 1)..out.len() {
                let ry = pairs[2 * b];
                let py = pairs[2 * b + 1];
                if px != ry + 1 && px != -1 && py != rx + 1 && py != -1 {
                    continue;
                }
                if self.negates(p, x, out[b]) {
                    return if is_and {
                        Some((Vec::new(), Some(0)))
                    } else {
                        Some((Vec::new(), Some(1 | cv)))
                    };
                }
            }
        }

        if (is_and && cv == u64::MAX) || (!is_and && cv == 0) {
            return Some((out, None));
        }
        if is_and && bools {
            if (cv & 1) == 0 {
                return Some((Vec::new(), Some(0)));
            }
            return Some((out, None));
        }
        if !is_and && bools && (cv & 1) == 1 {
            return Some((Vec::new(), Some(cv)));
        }
        let c = p.add_const(cv)?;
        out.push(c);
        out.sort_unstable();
        Some((out, None))
    }

    fn de_morgan(&mut self, p: &mut Prover, i: u32, z: u32) -> bool {
        let mut link = p.classes.first(p.find(z));
        while link != 0 {
            let m = link - 1;
            let next_link = p.classes.next[m as usize];
            let (op, k0, k1) = {
                let nd = &p.nodes[m as usize];
                if !matches!(nd.op, VgOp::And | VgOp::Or) || nd.kids.len() != 2 {
                    link = next_link;
                    continue;
                }
                (nd.op, nd.kids[0], nd.kids[1])
            };
            if let (Some(b1), Some(b2)) = (self.negated(p, k0), self.negated(p, k1)) {
                let dual = if op == VgOp::Or { VgOp::And } else { VgOp::Or };
                return p
                    .add_node(dual, 0, None, &[b1, b2])
                    .is_some_and(|d| p.union(i, d));
            }
            link = next_link;
        }
        false
    }
}

#[inline]
fn const_operand(p: &Prover, nd: &PNode) -> Option<(u32, u64)> {
    if let Some(v) = p.konst.at(p.find(nd.kids[1])) {
        return Some((nd.kids[0], v));
    }
    if let Some(v) = p.konst.at(p.find(nd.kids[0])) {
        return Some((nd.kids[1], v));
    }
    None
}

#[inline]
fn op_member_kids(p: &Prover, c: u32, op: VgOp) -> Option<(u32, u32)> {
    let mut link = p.classes.first(c);
    while link != 0 {
        let m = link - 1;
        let nd = &p.nodes[m as usize];
        if nd.op == op && nd.kids.len() == 2 {
            return Some((nd.kids[0], nd.kids[1]));
        }
        link = p.classes.next[m as usize];
    }
    None
}

impl Prover {
    /// Applies the gamma rules (and choice rules) to nodes `0..n`.
    pub(crate) fn gammas(&mut self, n: u32, gw: &mut GammaWork, rw: &mut RangeWork) -> bool {
        let mut changed = false;
        for i in 0..n {
            let (c_raw, t, f, text) = {
                let nd = &self.nodes[i as usize];
                if nd.op != VgOp::Gamma || nd.kids.len() != 3 {
                    continue;
                }
                (nd.kids[0], nd.kids[1], nd.kids[2], nd.text)
            };
            let c = self.find(c_raw);
            let mut nested = false;
            let (lo, hi) = gw.condition_forms(self, c);
            let forms: SmallVec<[CondForm; 8]> = SmallVec::from_slice(&gw.form_arena[lo..hi]);
            for fm in forms {
                if ((fm.op == VgOp::Xor && self.is_const(fm.y, 1))
                    || (fm.op == VgOp::SetEq && self.is_const(fm.y, 0)))
                    && gw.is_bool(self, fm.x)
                {
                    if let Some(g) = gw.gamma(self, fm.x, f, t, text) {
                        changed = self.union(i, g) || changed;
                    }
                } else if !nested
                    && matches!(fm.op, VgOp::And | VgOp::Or)
                    && gw.is_bool(self, fm.x)
                    && gw.is_bool(self, fm.y)
                {
                    nested = true;
                    if let Some(g) = gw.nest(self, fm.op, c, t, f, text) {
                        changed = self.union(i, g) || changed;
                    }
                }
            }
            if !gw.atomic(self, c) {
                continue;
            }
            if let Some(t2) = gw.assume(self, t, c, true)
                && self.find(t2) != self.find(t)
                && let Some(g) = gw.gamma(self, c, t2, f, text)
            {
                changed = self.union(i, g) || changed;
            }
            if let Some(f2) = gw.assume(self, f, c, false)
                && self.find(f2) != self.find(f)
                && let Some(g) = gw.gamma(self, c, t, f2, text)
            {
                changed = self.union(i, g) || changed;
            }
            if self.ordered
                && let Some(g) = gw.order(self, c, t, f, text)
            {
                changed = self.union(i, g) || changed;
            }
            if let Some(g) = gw.factor(self, c, t, f) {
                changed = self.union(i, g) || changed;
            }
            if let Some(g) = gw.factor_identity(self, c, t, f) {
                changed = self.union(i, g) || changed;
            }
        }
        self.choices(n, gw, rw) || changed
    }

    /// Normalizes 0/1 boolean tests, materialized comparison gammas, double
    /// negations, and De Morgan duals among `0..n`.
    pub(crate) fn booleans(&mut self, n: u32, gw: &mut GammaWork) -> bool {
        let mut changed = false;
        for i in 0..n {
            let (op, text, arity) = {
                let nd = &self.nodes[i as usize];
                (nd.op, nd.text, nd.kids.len())
            };
            if op == VgOp::Gamma && text.is_none() && arity == 3 {
                let (k0, k1, k2) = {
                    let nd = &self.nodes[i as usize];
                    (nd.kids[0], nd.kids[1], nd.kids[2])
                };
                if gw.is_bool(self, k0) {
                    if self.is_const(k1, 1) && self.is_const(k2, 0) {
                        changed = self.union(i, k0) || changed;
                    } else if self.is_const(k1, 0)
                        && self.is_const(k2, 1)
                        && let Some(not) = gw.negation(self, k0)
                    {
                        changed = self.union(i, not) || changed;
                    }
                }
                continue;
            }
            if arity != 2 {
                continue;
            }
            let Some((z, v)) = const_operand(self, &self.nodes[i as usize]) else {
                continue;
            };
            if v > 1 || !gw.is_bool(self, z) {
                continue;
            }
            if (op == VgOp::SetEq && v == 1) || (op == VgOp::SetNe && v == 0) {
                changed = self.union(i, z) || changed;
            } else if op == VgOp::SetEq && v == 0 {
                if let Some(not) = gw.negation(self, z) {
                    changed = self.union(i, not) || changed;
                }
                changed = gw.de_morgan(self, i, z) || changed;
            } else if op == VgOp::Xor && v == 1 {
                if let Some(y) = gw.negated(self, z) {
                    changed = self.union(i, y) || changed;
                }
                changed = gw.de_morgan(self, i, z) || changed;
            }
        }
        changed
    }

    /// Folds binary operations with both operands in the same class.
    pub(crate) fn same_operands(&mut self, i: u32) -> bool {
        let (op, k0, k1) = {
            let nd = &self.nodes[i as usize];
            if nd.kids.len() != 2 {
                return false;
            }
            (nd.op, nd.kids[0], nd.kids[1])
        };
        if self.find(k0) != self.find(k1) {
            return false;
        }
        let v = match op {
            VgOp::Sub
            | VgOp::Xor
            | VgOp::SetNe
            | VgOp::SetLt
            | VgOp::SetGt
            | VgOp::AndNot => 0u64,
            VgOp::SetEq | VgOp::SetLe | VgOp::SetGe => 1u64,
            VgOp::And | VgOp::Or => return self.union(i, k0),
            _ => return false,
        };
        self.add_const(v).is_some_and(|c| self.union(i, c))
    }

    /// Normalizes associative-commutative-idempotent `and`/`or` chains among `0..n`.
    pub(crate) fn flatten(&mut self, n: u32, gw: &mut GammaWork) -> bool {
        let mut changed = false;
        let mut done = [vec![false; n as usize], vec![false; n as usize]];
        for i in 0..n {
            let (op, kids) = {
                let nd = &self.nodes[i as usize];
                if !matches!(nd.op, VgOp::And | VgOp::Or) || nd.kids.len() != 2 {
                    continue;
                }
                (nd.op, [nd.kids[0], nd.kids[1]])
            };
            let root = self.find(i);
            if root < n {
                let k = usize::from(op == VgOp::Or);
                if done[k][root as usize] {
                    continue;
                }
                done[k][root as usize] = true;
            }
            let Some(leaves) = gw.chain(self, op, &kids) else {
                continue;
            };
            let Some((mut leaves, folded)) = gw.simplify_chain(self, op, leaves) else {
                return changed;
            };
            if let Some(v) = folded {
                if let Some(c) = self.add_const(v) {
                    changed = self.union(i, c) || changed;
                }
                continue;
            }
            if op == VgOp::Or {
                let Some(merged) = gw.merge_adjacent(self, leaves) else {
                    return changed;
                };
                leaves = merged;
            }
            if leaves.is_empty() {
                continue;
            }
            let Some(acc) = gw.rebuild(self, op, &mut leaves) else {
                return changed;
            };
            changed = self.union(i, acc) || changed;
        }
        changed
    }
}
