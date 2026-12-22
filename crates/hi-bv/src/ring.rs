//! Complete commutative-ring polynomial normalizer over Z/2^64.
//!
//! Normalizes `+`, `-`, `*`, `shl` (constant scale by `2^(k & 63)`), and `not`
//! (`-x - 1`) into canonical sparse polynomials over non-ring atoms. Complete
//! for commutative-ring identities (Grégoire & Mahboubi, TPHOLs 2005).

use std::cmp::Ordering;
use std::fmt::Write as _;

use smallvec::SmallVec;

use crate::expr::{BvExprId, DetHashMap, Expr, ExprArena, ExprNode, Op, det_map, det_map_with_capacity};

/// Maximum number of monomials allowed in any normal form.
pub const RING_LIMIT: usize = 4096;

/// Maximum number of monomial pairs visited by a single polynomial product.
pub const RING_PRODUCT_LIMIT: usize = 1 << 16;

/// Separator joining atom names inside a serialized monomial key.
const MONO_SEP: &str = "\x1f";

/// Sorted list of dense atom IDs (empty = constant term `1`).
/// Inline up to degree 4 with zero heap allocations.
type Monomial = SmallVec<[u32; 4]>;

/// Sparse polynomial over Z/2^64: sorted by `Monomial`, all coefficients non-zero.
type Poly = Vec<(Monomial, u64)>;

#[inline]
fn mul_monomial(a: &[u32], b: &[u32]) -> Monomial {
    if a.is_empty() {
        return SmallVec::from_slice(b);
    }
    if b.is_empty() {
        return SmallVec::from_slice(a);
    }
    let mut out = Monomial::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Computes `a + k * b` in Z/2^64 in O(|a| + |b|) time.
fn add_poly(a: &[(Monomial, u64)], b: &[(Monomial, u64)], k: u64) -> Poly {
    if k == 0 || b.is_empty() {
        return a.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => {
                out.push(a[i].clone());
                i += 1;
            }
            Ordering::Greater => {
                let v = k.wrapping_mul(b[j].1);
                if v != 0 {
                    out.push((b[j].0.clone(), v));
                }
                j += 1;
            }
            Ordering::Equal => {
                let v = a[i].1.wrapping_add(k.wrapping_mul(b[j].1));
                if v != 0 {
                    out.push((a[i].0.clone(), v));
                }
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    for (m, c) in &b[j..] {
        let v = k.wrapping_mul(*c);
        if v != 0 {
            out.push((m.clone(), v));
        }
    }
    out
}

/// Computes `k * a` in Z/2^64 in O(|a|) time.
fn scale_poly(a: &[(Monomial, u64)], k: u64) -> Poly {
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return a.to_vec();
    }
    let mut out = Vec::with_capacity(a.len());
    for (m, c) in a {
        let v = c.wrapping_mul(k);
        if v != 0 {
            out.push((m.clone(), v));
        }
    }
    out
}

/// Computes `a * b` in Z/2^64, returning `None` if `|a| * |b| > RING_PRODUCT_LIMIT`
/// or the resulting polynomial exceeds `RING_LIMIT` monomials.
fn mul_poly(a: &[(Monomial, u64)], b: &[(Monomial, u64)]) -> Option<Poly> {
    if a.len().saturating_mul(b.len()) > RING_PRODUCT_LIMIT {
        return None;
    }
    if a.is_empty() || b.is_empty() {
        return Some(Vec::new());
    }
    let mut acc: DetHashMap<Monomial, u64> =
        det_map_with_capacity((a.len() + b.len()).min(RING_LIMIT));
    for (ma, ca) in a {
        for (mb, cb) in b {
            let prod = ca.wrapping_mul(*cb);
            if prod == 0 {
                continue;
            }
            let m = mul_monomial(ma, mb);
            match acc.entry(m) {
                hashbrown::hash_map::Entry::Occupied(mut e) => {
                    let v = e.get().wrapping_add(prod);
                    if v == 0 {
                        e.remove();
                    } else {
                        *e.get_mut() = v;
                    }
                }
                hashbrown::hash_map::Entry::Vacant(e) => {
                    e.insert(prod);
                }
            }
        }
    }
    if acc.len() > RING_LIMIT {
        return None;
    }
    let mut out: Poly = acc.into_iter().collect();
    out.sort_unstable_by(|x, y| x.0.cmp(&y.0));
    Some(out)
}

fn normalize_rec<F>(
    arena: &ExprArena,
    id: BvExprId,
    atom_id: &mut F,
    memo: &mut [Option<Poly>],
) -> Option<Poly>
where
    F: FnMut(BvExprId) -> u32,
{
    if let Some(ref p) = memo[id.index()] {
        return Some(p.clone());
    }
    let p = match arena.node(id) {
        ExprNode::Const(0) => Vec::new(),
        ExprNode::Const(imm) => vec![(Monomial::new(), imm)],
        ExprNode::Binary {
            op: op @ (Op::Add | Op::Sub | Op::Mul),
            a,
            b,
        } => {
            let pa = normalize_rec(arena, a, atom_id, memo)?;
            let pb = normalize_rec(arena, b, atom_id, memo)?;
            match op {
                Op::Add => add_poly(&pa, &pb, 1),
                Op::Sub => add_poly(&pa, &pb, u64::MAX),
                Op::Mul => mul_poly(&pa, &pb)?,
                _ => unreachable!(),
            }
        }
        ExprNode::Shift {
            op: Op::Shl,
            a,
            imm,
        } => {
            let pa = normalize_rec(arena, a, atom_id, memo)?;
            scale_poly(&pa, 1u64 << (imm & 63))
        }
        ExprNode::Unary { op: Op::Not, a } => {
            let pa = normalize_rec(arena, a, atom_id, memo)?;
            let neg_pa = scale_poly(&pa, u64::MAX);
            let neg_one = [(Monomial::new(), u64::MAX)];
            add_poly(&neg_pa, &neg_one, 1)
        }
        _ => {
            let aid = atom_id(id);
            let mut m = Monomial::new();
            m.push(aid);
            vec![(m, 1)]
        }
    };
    if p.len() > RING_LIMIT {
        return None;
    }
    memo[id.index()] = Some(p.clone());
    Some(p)
}

/// Decides `a ≡ b` over Z/2^64 in `arena` when both expressions are polynomials
/// in their non-ring subterms.
pub fn ring_equal_in_arena(arena: &ExprArena, a: BvExprId, b: BvExprId) -> bool {
    if !arena.node(a).op().is_ring_op() && !arena.node(b).op().is_ring_op() {
        return arena.same_structure(a, b);
    }
    let sids = arena.compute_structural_ids(&[a, b]);
    let mut memo: Vec<Option<Poly>> = vec![None; arena.len()];
    let mut atom_id = |id: BvExprId| sids[id.index()];
    let Some(pa) = normalize_rec(arena, a, &mut atom_id, &mut memo) else {
        return false;
    };
    let Some(pb) = normalize_rec(arena, b, &mut atom_id, &mut memo) else {
        return false;
    };
    pa == pb
}

/// Decides `a ≡ b` over Z/2^64 when both expressions are polynomials in their
/// non-ring subterms (`+`, `-`, `*`, constant `shl`, `not`).
pub fn ring_equal(a: &Expr, b: &Expr) -> bool {
    let mut arena = ExprArena::new();
    let mut seen = det_map();
    let ia = arena.import_expr_with_map(a, &mut seen);
    let ib = arena.import_expr_with_map(b, &mut seen);
    ring_equal_in_arena(&arena, ia, ib)
}

/// Canonical string of `id`'s ring normal form in `arena`, whose non-ring atoms
/// are named by `atom(id)`. Equal keys ⇔ `ring_equal` under that atom naming.
/// Returns `None` if the polynomial exceeds [`RING_LIMIT`] or [`RING_PRODUCT_LIMIT`].
pub fn ring_key_in_arena(
    arena: &ExprArena,
    id: BvExprId,
    mut atom: impl FnMut(BvExprId) -> String,
) -> Option<String> {
    let mut name_to_id: DetHashMap<String, u32> = det_map();
    let mut id_to_name: Vec<String> = Vec::new();
    let mut memo: Vec<Option<Poly>> = vec![None; arena.len()];
    let poly = normalize_rec(
        arena,
        id,
        &mut |node_id| {
            let name = atom(node_id);
            if let Some(&aid) = name_to_id.get(&name) {
                aid
            } else {
                let aid = id_to_name.len() as u32;
                id_to_name.push(name.clone());
                name_to_id.insert(name, aid);
                aid
            }
        },
        &mut memo,
    )?;

    format_ring_key(&poly, &id_to_name)
}

/// Canonical string of `e`'s ring normal form, whose non-ring atoms are named
/// by `atom(subexpr)`. Equal keys ⇔ `ring_equal` under that atom naming.
/// Returns `None` if the polynomial exceeds [`RING_LIMIT`] or [`RING_PRODUCT_LIMIT`].
pub fn ring_key(e: &Expr, mut atom: impl FnMut(&Expr) -> String) -> Option<String> {
    let mut arena = ExprArena::new();
    let (root, back) = arena.import_expr_tracked(e);
    ring_key_in_arena(&arena, root, |node_id| atom(&back[node_id.index()]))
}

fn format_ring_key(poly: &[(Monomial, u64)], id_to_name: &[String]) -> Option<String> {
    let mut terms: Vec<(String, u64)> = Vec::with_capacity(poly.len());
    let mut name_buf: Vec<&str> = Vec::new();
    for (mono, coeff) in poly {
        let key = if mono.is_empty() {
            String::new()
        } else {
            name_buf.clear();
            for &aid in mono {
                name_buf.push(&id_to_name[aid as usize]);
            }
            name_buf.sort_unstable();
            name_buf.join(MONO_SEP)
        };
        terms.push((key, *coeff));
    }
    terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    // Coalesce any duplicate string keys (only possible if an atom name contained MONO_SEP).
    let mut merged: Vec<(String, u64)> = Vec::with_capacity(terms.len());
    for (k, c) in terms {
        if let Some(last) = merged.last_mut()
            && last.0 == k
        {
            last.1 = last.1.wrapping_add(c);
            if last.1 == 0 {
                merged.pop();
            }
            continue;
        }
        if c != 0 {
            merged.push((k, c));
        }
    }
    if merged.len() > RING_LIMIT {
        return None;
    }

    let mut out = String::new();
    for (m, c) in &merged {
        out.push_str(m);
        out.push(':');
        let _ = write!(&mut out, "{c:x};");
    }
    Some(out)
}

impl ExprArena {
    /// Decides `a ≡ b` over Z/2^64 via sparse polynomial normalization.
    #[inline]
    pub fn ring_equal(&self, a: BvExprId, b: BvExprId) -> bool {
        ring_equal_in_arena(self, a, b)
    }

    /// Computes the canonical Z/2^64 ring key for `id` with custom atom naming.
    #[inline]
    pub fn ring_key(&self, id: BvExprId, atom: impl FnMut(BvExprId) -> String) -> Option<String> {
        ring_key_in_arena(self, id, atom)
    }
}
