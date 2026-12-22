//! Exact propositional equivalence via 64-bit truth tables over ≤6 boolean atoms.

use hi_base::{DetHashMap, SmallVec, det_map};

use crate::gamma::GammaWork;
use crate::graph::VgOp;
use crate::prover::Prover;
use crate::table::append_union_sorted;

/// Maximum number of boolean atoms represented in a single 64-bit truth table.
const PROP_ATOMS: usize = 6;

#[derive(Clone, Debug, Default)]
struct Proposition {
    atoms: SmallVec<[u32; 6]>,
    table: u64,
    ok: bool,
}

#[inline]
fn table_mask(k: usize) -> u64 {
    if k >= PROP_ATOMS {
        u64::MAX
    } else {
        (1u64 << (1usize << k)) - 1
    }
}

fn combine(op: VgOp, a: &Proposition, b: &Proposition) -> Proposition {
    let mut union_vec = Vec::with_capacity(a.atoms.len() + b.atoms.len());
    append_union_sorted(&mut union_vec, &a.atoms, &b.atoms);
    if union_vec.len() > PROP_ATOMS {
        return Proposition::default();
    }
    let atoms: SmallVec<[u32; 6]> = SmallVec::from_slice(&union_vec);

    // Precompute bit-position map from each atom of a and b into `atoms`.
    let mut map_a = [0usize; PROP_ATOMS];
    for (k, &x) in a.atoms.iter().enumerate() {
        map_a[k] = atoms.binary_search(&x).unwrap();
    }
    let mut map_b = [0usize; PROP_ATOMS];
    for (k, &x) in b.atoms.iter().enumerate() {
        map_b[k] = atoms.binary_search(&x).unwrap();
    }

    let mut table = 0u64;
    let total = 1usize << atoms.len();
    for s in 0..total {
        let mut idx_a = 0usize;
        for (k, &j) in map_a[..a.atoms.len()].iter().enumerate() {
            if ((s >> j) & 1) != 0 {
                idx_a |= 1 << k;
            }
        }
        let mut idx_b = 0usize;
        for (k, &j) in map_b[..b.atoms.len()].iter().enumerate() {
            if ((s >> j) & 1) != 0 {
                idx_b |= 1 << k;
            }
        }
        let x = ((a.table >> idx_a) & 1) != 0;
        let y = ((b.table >> idx_b) & 1) != 0;
        let holds = if op == VgOp::And { x && y } else { x || y };
        if holds {
            table |= 1u64 << s;
        }
    }
    reduced(Proposition {
        atoms,
        table,
        ok: true,
    })
}

fn reduced(mut f: Proposition) -> Proposition {
    let mut k = f.atoms.len();
    while k > 0 {
        k -= 1;
        let n = f.atoms.len();
        let mut depends = false;
        for s in 0..(1usize << n) {
            if ((s >> k) & 1) == 0 && ((f.table >> s) & 1) != ((f.table >> (s | (1 << k))) & 1) {
                depends = true;
                break;
            }
        }
        if depends {
            continue;
        }
        let mut table = 0u64;
        for s in 0..(1usize << (n - 1)) {
            let low = s & ((1usize << k) - 1);
            let src = low | ((s >> k) << (k + 1));
            table |= ((f.table >> src) & 1) << s;
        }
        f.atoms.remove(k);
        f.table = table;
    }
    f
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PropKey {
    table: u64,
    atoms: SmallVec<[u32; 6]>,
}

impl Prover {
    /// Unions 0/1 `and`, `or`, `xor`, `seteq` classes among `0..n` that share
    /// an identical reduced truth table over ≤6 atoms, and folds constant tables.
    pub(crate) fn propositions(&mut self, n: u32, gw: &mut GammaWork) -> bool {
        let mut memo: DetHashMap<u32, Proposition> = det_map();
        let mut visiting: DetHashMap<u32, bool> = det_map();

        fn atom(c: u32) -> Proposition {
            let mut atoms = SmallVec::new();
            atoms.push(c);
            Proposition {
                atoms,
                table: 0b10,
                ok: true,
            }
        }

        fn form(
            p: &Prover,
            gw: &mut GammaWork,
            c: u32,
            memo: &mut DetHashMap<u32, Proposition>,
            visiting: &mut DetHashMap<u32, bool>,
        ) -> Proposition {
            let c = p.find(c);
            if let Some(f) = memo.get(&c) {
                return f.clone();
            }
            if let Some(v) = p.konst.at(c)
                && v <= 1
            {
                return Proposition {
                    atoms: SmallVec::new(),
                    table: v,
                    ok: true,
                };
            }
            if !gw.is_bool(p, c) {
                return Proposition::default();
            }
            if visiting.get(&c).copied().unwrap_or(false) {
                return atom(c);
            }
            visiting.insert(c, true);
            let mut f = atom(c);
            if let Some(y) = gw.negated(p, c) {
                let g = form(p, gw, y, memo, visiting);
                f = Proposition {
                    table: (!g.table) & table_mask(g.atoms.len()),
                    atoms: g.atoms,
                    ok: g.ok,
                };
            } else {
                let mut link = p.classes.first(c);
                while link != 0 {
                    let m = link - 1;
                    let nd = &p.nodes[m as usize];
                    if matches!(nd.op, VgOp::And | VgOp::Or)
                        && nd.kids.len() == 2
                        && gw.is_bool(p, nd.kids[0])
                        && gw.is_bool(p, nd.kids[1])
                    {
                        let x = form(p, gw, nd.kids[0], memo, visiting);
                        let y = form(p, gw, nd.kids[1], memo, visiting);
                        if x.ok && y.ok {
                            let g = combine(nd.op, &x, &y);
                            if g.ok {
                                f = g;
                            }
                        }
                        break;
                    }
                    link = p.classes.next[m as usize];
                }
            }
            visiting.remove(&c);
            memo.insert(c, f.clone());
            f
        }

        let mut changed = false;
        let mut first: DetHashMap<PropKey, u32> = det_map();
        for i in 0..n {
            let nd = &self.nodes[i as usize];
            if nd.kids.len() != 2 {
                continue;
            }
            if !matches!(nd.op, VgOp::And | VgOp::Or | VgOp::Xor | VgOp::SetEq) {
                continue;
            }
            if !gw.is_bool(self, i) {
                continue;
            }
            let f = form(self, gw, i, &mut memo, &mut visiting);
            if !f.ok {
                continue;
            }
            if f.atoms.is_empty() {
                if let Some(c) = self.add_const(f.table) {
                    changed = self.union(i, c) || changed;
                }
                continue;
            }
            let key = PropKey {
                table: f.table,
                atoms: f.atoms,
            };
            if let Some(&j) = first.get(&key) {
                changed = self.union(i, j) || changed;
            } else {
                first.insert(key, i);
            }
        }
        changed
    }
}
