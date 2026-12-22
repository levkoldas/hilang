//! Word-level abstraction passes for the 3-stage BDD equivalence prover:
//! 1. `abstract_shared`: abstracts outermost non-leaf subterms shared structurally across both sides.
//! 2. `abstract_opaque`: abstracts outermost `MulHi` and non-constant `Mul` subterms.

use crate::expr::{BvExprId, DetHashMap, ExprArena, ExprNode, Op, det_map};

/// Reports whether `id`'s BDD is exponential in its operands' bit width.
#[inline]
pub(crate) fn is_opaque(arena: &ExprArena, id: BvExprId) -> bool {
    match arena.node(id) {
        ExprNode::Binary {
            op: Op::MulHi | Op::UMulHi,
            ..
        } => true,
        ExprNode::Binary { op: Op::Mul, a, b } => {
            arena.node(a).op() != Op::Const && arena.node(b).op() != Op::Const
        }
        _ => false,
    }
}

/// Replaces every outermost opaque subterm (`MulHi` or variable×variable `Mul`)
/// of `a` and `b` by a fresh variable numbered from `next_var`, mapping structurally
/// equal subterms to the same variable.
///
/// Returns `(abs_a, abs_b, num_introduced_vars)`.
pub(crate) fn abstract_opaque(
    arena: &mut ExprArena,
    a: BvExprId,
    b: BvExprId,
    next_var: u32,
) -> (BvExprId, BvExprId, usize) {
    let orig_len = arena.len();
    let mut sids: Option<Vec<u32>> = None;
    let mut vars: DetHashMap<u32, BvExprId> = det_map();
    let mut done: Vec<Option<BvExprId>> = vec![None; orig_len];

    #[allow(clippy::too_many_arguments)]
    fn walk(
        arena: &mut ExprArena,
        id: BvExprId,
        root_a: BvExprId,
        root_b: BvExprId,
        next_var: u32,
        sids: &mut Option<Vec<u32>>,
        vars: &mut DetHashMap<u32, BvExprId>,
        done: &mut [Option<BvExprId>],
    ) -> BvExprId {
        let node = arena.node(id);
        if matches!(node, ExprNode::Const(_) | ExprNode::Var(_)) {
            return id;
        }
        if let Some(r) = done[id.index()] {
            return r;
        }
        let r = if is_opaque(arena, id) {
            let sid_table =
                sids.get_or_insert_with(|| arena.compute_structural_ids(&[root_a, root_b]));
            let k = sid_table[id.index()];
            if let Some(&v) = vars.get(&k) {
                v
            } else {
                let vid = next_var + vars.len() as u32;
                let v = arena.var(vid);
                vars.insert(k, v);
                v
            }
        } else {
            match node {
                ExprNode::Unary { op, a: ka } => {
                    let ra = walk(arena, ka, root_a, root_b, next_var, sids, vars, done);
                    if ra != ka {
                        arena.push(ExprNode::Unary { op, a: ra })
                    } else {
                        id
                    }
                }
                ExprNode::Shift { op, a: ka, imm } => {
                    let ra = walk(arena, ka, root_a, root_b, next_var, sids, vars, done);
                    if ra != ka {
                        arena.push(ExprNode::Shift { op, a: ra, imm })
                    } else {
                        id
                    }
                }
                ExprNode::Binary { op, a: ka, b: kb } => {
                    let ra = walk(arena, ka, root_a, root_b, next_var, sids, vars, done);
                    let rb = walk(arena, kb, root_a, root_b, next_var, sids, vars, done);
                    if ra != ka || rb != kb {
                        arena.push(ExprNode::Binary { op, a: ra, b: rb })
                    } else {
                        id
                    }
                }
                ExprNode::SelectNZ { c, t, f } => {
                    let rc = walk(arena, c, root_a, root_b, next_var, sids, vars, done);
                    let rt = walk(arena, t, root_a, root_b, next_var, sids, vars, done);
                    let rf = walk(arena, f, root_a, root_b, next_var, sids, vars, done);
                    if rc != c || rt != t || rf != f {
                        arena.push(ExprNode::SelectNZ {
                            c: rc,
                            t: rt,
                            f: rf,
                        })
                    } else {
                        id
                    }
                }
                ExprNode::Const(_) | ExprNode::Var(_) => unreachable!(),
            }
        };
        done[id.index()] = Some(r);
        r
    }

    let ra = walk(arena, a, a, b, next_var, &mut sids, &mut vars, &mut done);
    let rb = walk(arena, b, a, b, next_var, &mut sids, &mut vars, &mut done);
    (ra, rb, vars.len())
}

/// Replaces, on each side, every outermost non-leaf operation that also occurs
/// structurally on the other side by a fresh variable numbered from `next_var`,
/// mapping structurally equal subterms to the same variable.
///
/// Returns `(abs_a, abs_b, num_introduced_vars)`.
pub(crate) fn abstract_shared(
    arena: &mut ExprArena,
    a: BvExprId,
    b: BvExprId,
    next_var: u32,
) -> (BvExprId, BvExprId, usize) {
    let orig_len = arena.len();
    let sids = arena.compute_structural_ids(&[a, b]);
    let max_sid = sids
        .iter()
        .copied()
        .filter(|&s| s != u32::MAX)
        .max()
        .map_or(0, |m| m as usize + 1);

    let mark_occurs = |root: BvExprId| -> Vec<bool> {
        let mut set = vec![false; max_sid];
        let mut seen = vec![false; orig_len];
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            let node = arena.node(id);
            if matches!(node, ExprNode::Const(_) | ExprNode::Var(_)) || seen[id.index()] {
                continue;
            }
            seen[id.index()] = true;
            set[sids[id.index()] as usize] = true;
            match node {
                ExprNode::Unary { a, .. } | ExprNode::Shift { a, .. } => stack.push(a),
                ExprNode::Binary { a, b, .. } => {
                    stack.push(b);
                    stack.push(a);
                }
                ExprNode::SelectNZ { c, t, f } => {
                    stack.push(f);
                    stack.push(t);
                    stack.push(c);
                }
                ExprNode::Const(_) | ExprNode::Var(_) => {}
            }
        }
        set
    };

    let in_a = mark_occurs(a);
    let in_b = mark_occurs(b);
    let mut vars: DetHashMap<u32, BvExprId> = det_map();

    fn abstract_side(
        arena: &mut ExprArena,
        id: BvExprId,
        other: &[bool],
        sids: &[u32],
        next_var: u32,
        vars: &mut DetHashMap<u32, BvExprId>,
        done: &mut [Option<BvExprId>],
    ) -> BvExprId {
        let node = arena.node(id);
        if matches!(node, ExprNode::Const(_) | ExprNode::Var(_)) {
            return id;
        }
        if let Some(r) = done[id.index()] {
            return r;
        }
        let k = sids[id.index()];
        let r = if other[k as usize] {
            if let Some(&v) = vars.get(&k) {
                v
            } else {
                let vid = next_var + vars.len() as u32;
                let v = arena.var(vid);
                vars.insert(k, v);
                v
            }
        } else {
            match node {
                ExprNode::Unary { op, a: ka } => {
                    let ra = abstract_side(arena, ka, other, sids, next_var, vars, done);
                    if ra != ka {
                        arena.push(ExprNode::Unary { op, a: ra })
                    } else {
                        id
                    }
                }
                ExprNode::Shift { op, a: ka, imm } => {
                    let ra = abstract_side(arena, ka, other, sids, next_var, vars, done);
                    if ra != ka {
                        arena.push(ExprNode::Shift { op, a: ra, imm })
                    } else {
                        id
                    }
                }
                ExprNode::Binary { op, a: ka, b: kb } => {
                    let ra = abstract_side(arena, ka, other, sids, next_var, vars, done);
                    let rb = abstract_side(arena, kb, other, sids, next_var, vars, done);
                    if ra != ka || rb != kb {
                        arena.push(ExprNode::Binary { op, a: ra, b: rb })
                    } else {
                        id
                    }
                }
                ExprNode::SelectNZ { c, t, f } => {
                    let rc = abstract_side(arena, c, other, sids, next_var, vars, done);
                    let rt = abstract_side(arena, t, other, sids, next_var, vars, done);
                    let rf = abstract_side(arena, f, other, sids, next_var, vars, done);
                    if rc != c || rt != t || rf != f {
                        arena.push(ExprNode::SelectNZ {
                            c: rc,
                            t: rt,
                            f: rf,
                        })
                    } else {
                        id
                    }
                }
                ExprNode::Const(_) | ExprNode::Var(_) => unreachable!(),
            }
        };
        done[id.index()] = Some(r);
        r
    }

    let mut done_a = vec![None; orig_len];
    let ra = abstract_side(arena, a, &in_b, &sids, next_var, &mut vars, &mut done_a);
    let mut done_b = vec![None; orig_len];
    let rb = abstract_side(arena, b, &in_a, &sids, next_var, &mut vars, &mut done_b);
    (ra, rb, vars.len())
}
