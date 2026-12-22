//! Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP) and
//! frontend-proved constant-result specialization.

use hi_base::{DetHashMap, det_map};

use crate::cfg::{CfgInfo, apply_vreg_subst, remove_unreachable_blocks};
use crate::ops::{eval_op, for_each_use, is_pure_op, max_vreg};
use crate::types::{Cond, Function, Inst, Opcode, Report, Term, TermKind, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lattice {
    Top,
    Const(u64),
    Bottom,
}

impl Lattice {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Bottom,
        }
    }
}

/// Runs Wegman-Zadeck SCCP on SSA function `func`.
pub fn sccp(func: &mut Function, rep: &mut Report) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::reachable(func);
    let n_blocks = func.blocks.len();
    let n_regs = max_vreg(func) as usize + 1;

    let mut lat = vec![Lattice::Top; n_regs];
    let mut exec_block = vec![false; n_blocks];
    let mut exec_edge: DetHashMap<(usize, usize), bool> = det_map();

    // Build def-use map: vreg -> list of (block_idx, inst_idx) or (block_idx, usize::MAX) for term.
    let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_regs];
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            for_each_use(inst, |v| {
                if let Value::VReg(id) = v {
                    users[id as usize].push((bi, ii));
                }
            });
        }
        crate::ops::for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v {
                users[id as usize].push((bi, usize::MAX));
            }
        });
    }

    let mut cfg_work: Vec<(usize, usize)> = Vec::new();
    let mut ssa_work: Vec<u32> = Vec::new();

    let eval_val = |lat: &[Lattice], v: Value| -> Lattice {
        match v {
            Value::Imm(c) => Lattice::Const(c),
            Value::VReg(id) => lat[id as usize],
            _ => Lattice::Bottom,
        }
    };

    let update_lat = |lat: &mut [Lattice], ssa_work: &mut Vec<u32>, dst: Value, val: Lattice| {
        if let Value::VReg(id) = dst {
            let idx = id as usize;
            let next = lat[idx].meet(val);
            if next != lat[idx] {
                lat[idx] = next;
                ssa_work.push(id);
            }
        }
    };

    let eval_inst = |bi: usize,
                     inst: &Inst,
                     lat: &[Lattice],
                     exec_edge: &DetHashMap<(usize, usize), bool>|
     -> Lattice {
        match inst.op {
            Opcode::Phi => {
                let mut acc = Lattice::Top;
                for arg in inst.phi_args() {
                    if let Some(&pi) = cfg.index.get(&arg.pred)
                        && exec_edge.get(&(pi, bi)).copied().unwrap_or(false)
                    {
                        acc = acc.meet(eval_val(lat, arg.value));
                    }
                }
                acc
            }
            Opcode::Select => {
                let ca = eval_val(lat, inst.a);
                let cb = if inst.cmp == Cond::NZ {
                    Lattice::Const(0)
                } else {
                    eval_val(lat, inst.b)
                };
                match (ca, cb) {
                    (Lattice::Const(a), Lattice::Const(b)) => {
                        if inst.cmp.holds(a, b) {
                            eval_val(lat, inst.c)
                        } else {
                            eval_val(lat, inst.d)
                        }
                    }
                    (Lattice::Top, _) | (_, Lattice::Top) => Lattice::Top,
                    _ => {
                        let c = eval_val(lat, inst.c);
                        let d = eval_val(lat, inst.d);
                        if c == d && matches!(c, Lattice::Const(_)) {
                            c
                        } else {
                            Lattice::Bottom
                        }
                    }
                }
            }
            op if is_pure_op(op) => {
                let la = eval_val(lat, inst.a);
                let unary = matches!(
                    op,
                    Opcode::Mov
                        | Opcode::Popcnt
                        | Opcode::Clz
                        | Opcode::Ctz
                        | Opcode::FSqrt
                        | Opcode::IntToFloat
                        | Opcode::FloatToInt
                );
                if unary {
                    return match la {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(a) => eval_op(op, a, 0)
                            .map(Lattice::Const)
                            .unwrap_or(Lattice::Bottom),
                        Lattice::Bottom => Lattice::Bottom,
                    };
                }
                let lb = eval_val(lat, inst.b);
                match (la, lb) {
                    (Lattice::Const(a), Lattice::Const(b)) => eval_op(op, a, b)
                        .map(Lattice::Const)
                        .unwrap_or(Lattice::Bottom),
                    // Absorbing constants: x * 0 = 0, x & 0 = 0, x | -1 = -1.
                    (Lattice::Const(0), _) | (_, Lattice::Const(0))
                        if matches!(op, Opcode::Mul | Opcode::And) =>
                    {
                        Lattice::Const(0)
                    }
                    (Lattice::Const(u64::MAX), _) | (_, Lattice::Const(u64::MAX))
                        if op == Opcode::Or =>
                    {
                        Lattice::Const(u64::MAX)
                    }
                    (Lattice::Bottom, _) | (_, Lattice::Bottom) => Lattice::Bottom,
                    _ => Lattice::Top,
                }
            }
            _ => Lattice::Bottom,
        }
    };

    let visit_term = |bi: usize,
                      term: &Term,
                      lat: &[Lattice],
                      cfg_work: &mut Vec<(usize, usize)>| {
        match term.kind {
            TermKind::Branch => {
                if let Some(&ti) = cfg.index.get(&term.then_label) {
                    cfg_work.push((bi, ti));
                }
            }
            TermKind::If => {
                let la = eval_val(lat, term.a);
                let lb = if term.cmp == Cond::NZ {
                    Lattice::Const(0)
                } else {
                    eval_val(lat, term.b)
                };
                let (take_then, take_else) = match (la, lb) {
                    (Lattice::Const(a), Lattice::Const(b)) => {
                        let cond = term.cmp.holds(a, b);
                        (cond, !cond)
                    }
                    (Lattice::Top, _) | (_, Lattice::Top) => (false, false),
                    _ => (true, true),
                };
                if take_then && let Some(&ti) = cfg.index.get(&term.then_label) {
                    cfg_work.push((bi, ti));
                }
                if take_else && let Some(&ei) = cfg.index.get(&term.else_label) {
                    cfg_work.push((bi, ei));
                }
            }
            TermKind::Return | TermKind::Exit => {}
        }
    };

    // Seed entry block (sentinel pred usize::MAX -> 0).
    cfg_work.push((usize::MAX, 0));

    while !cfg_work.is_empty() || !ssa_work.is_empty() {
        while let Some((from, to)) = cfg_work.pop() {
            if from != usize::MAX && exec_edge.insert((from, to), true) == Some(true) {
                continue;
            }
            let first_visit = !exec_block[to];
            exec_block[to] = true;
            let b = &func.blocks[to];
            for inst in &b.insts {
                if inst.op == Opcode::Phi || first_visit {
                    let v = eval_inst(to, inst, &lat, &exec_edge);
                    update_lat(&mut lat, &mut ssa_work, inst.dst, v);
                }
            }
            if first_visit {
                visit_term(to, &b.term, &lat, &mut cfg_work);
            }
        }
        while let Some(vreg) = ssa_work.pop() {
            for &(bi, ii) in &users[vreg as usize] {
                if !exec_block[bi] {
                    continue;
                }
                if ii == usize::MAX {
                    visit_term(bi, &func.blocks[bi].term, &lat, &mut cfg_work);
                } else {
                    let inst = &func.blocks[bi].insts[ii];
                    let v = eval_inst(bi, inst, &lat, &exec_edge);
                    update_lat(&mut lat, &mut ssa_work, inst.dst, v);
                }
            }
        }
    }

    // Materialize constant substitutions and fold decided branches.
    let mut subst: DetHashMap<u32, Value> = det_map();
    let mut changed = false;
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        if !exec_block[bi] {
            continue;
        }
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst
                && let Lattice::Const(c) = lat[id as usize]
                && (inst.op == Opcode::Phi || is_pure_op(inst.op))
            {
                subst.insert(id, Value::Imm(c));
            }
        }
        if b.term.kind == TermKind::If {
            let la = eval_val(&lat, b.term.a);
            let lb = if b.term.cmp == Cond::NZ {
                Lattice::Const(0)
            } else {
                eval_val(&lat, b.term.b)
            };
            if let (Lattice::Const(a), Lattice::Const(bv)) = (la, lb) {
                let tgt = if b.term.cmp.holds(a, bv) {
                    b.term.then_label.clone()
                } else {
                    b.term.else_label.clone()
                };
                b.term = Term::branch(tgt);
                rep.branches_folded += 1;
                changed = true;
            }
        }
    }

    if !subst.is_empty() {
        // Count how many instructions actually fold.
        let mut folded = 0usize;
        for b in &mut func.blocks {
            let before = b.insts.len();
            b.insts.retain(|inst| {
                if let Value::VReg(id) = inst.dst
                    && subst.contains_key(&id)
                {
                    return false;
                }
                true
            });
            folded += before - b.insts.len();
        }
        apply_vreg_subst(func, &subst);
        if folded > 0 {
            rep.constants_folded += folded;
            changed = true;
        }
    }

    if remove_unreachable_blocks(func) {
        changed = true;
    }

    changed
}

/// Applies a frontend-proved constant result (`fn.facts.constant`) to every
/// `TermKind::Return` in `func`.
pub fn specialize_constant_result(func: &mut Function, rep: &mut Report) -> bool {
    let Some(c) = func.facts.constant else {
        return false;
    };
    let imm = Value::Imm(c);
    let mut changed = false;
    for b in &mut func.blocks {
        if b.term.kind == TermKind::Return && b.term.value != imm {
            b.term.value = imm;
            rep.constants_folded += 1;
            changed = true;
        }
    }
    changed
}
