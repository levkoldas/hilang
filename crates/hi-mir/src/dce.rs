//! Dead code elimination (`eliminate_dead_code`) and unreachable function removal
//! (`remove_unused_functions`).

use hi_base::{DetHashMap, DetHashSet, det_map};

use crate::ops::{for_each_term_use, for_each_use, has_side_effect, max_vreg};
use crate::types::{Function, Module, Opcode, Report, Value};

/// Removes dead instructions whose results are never transitively used by any
/// terminator or side-effecting instruction. Preserves `Opcode::LoadParam` at
/// entry head so function signatures stay intact.
pub fn eliminate_dead_code(
    func: &mut Function,
    pure_funcs: &DetHashSet<String>,
    rep: &mut Report,
) -> bool {
    let n_regs = max_vreg(func) as usize + 1;
    let mut def_of: Vec<Option<(usize, usize)>> = vec![None; n_regs];
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Value::VReg(id) = inst.dst {
                def_of[id as usize] = Some((bi, ii));
            }
        }
    }

    let mut live: Vec<Vec<bool>> = func
        .blocks
        .iter()
        .map(|b| vec![false; b.insts.len()])
        .collect();
    let mut work: Vec<(usize, usize)> = Vec::new();

    let mark_val = |v: Value,
                    def_of: &[Option<(usize, usize)>],
                    live: &mut [Vec<bool>],
                    work: &mut Vec<(usize, usize)>| {
        if let Value::VReg(id) = v
            && let Some((db, di)) = def_of[id as usize]
            && !live[db][di]
        {
            live[db][di] = true;
            work.push((db, di));
        }
    };

    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if (inst.op == Opcode::LoadParam || has_side_effect(inst, pure_funcs)) && !live[bi][ii]
            {
                live[bi][ii] = true;
                work.push((bi, ii));
            }
        }
        for_each_term_use(&b.term, |v| mark_val(v, &def_of, &mut live, &mut work));
    }

    while let Some((bi, ii)) = work.pop() {
        let inst = &func.blocks[bi].insts[ii];
        for_each_use(inst, |v| mark_val(v, &def_of, &mut live, &mut work));
    }

    let mut removed = 0usize;
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        let before = b.insts.len();
        let mut keep = Vec::with_capacity(before);
        for (ii, inst) in b.insts.drain(..).enumerate() {
            if live[bi][ii] {
                keep.push(inst);
            }
        }
        removed += before - keep.len();
        b.insts = keep;
    }

    if removed > 0 {
        rep.dead_code_removed += removed;
        true
    } else {
        false
    }
}

/// Drops functions in `m` not reachable from `m.entry`, `m.exports`, or `m.interrupts`.
pub fn remove_unused_functions(m: &mut Module, rep: &mut Report) -> bool {
    if m.functions.is_empty() {
        return false;
    }
    let mut reachable = vec![false; m.functions.len()];
    {
        let mut by_name: DetHashMap<&str, usize> = det_map();
        for (i, f) in m.functions.iter().enumerate() {
            by_name.insert(f.name.as_str(), i);
        }

        let mut work = Vec::new();
        let mut seed = |name: &str| {
            if let Some(&idx) = by_name.get(name)
                && !reachable[idx]
            {
                reachable[idx] = true;
                work.push(idx);
            }
        };
        if !m.entry.is_empty() {
            seed(&m.entry);
        }
        for exp in &m.exports {
            seed(exp);
        }
        for intr in &m.interrupts {
            seed(&intr.func);
        }
        if work.is_empty() {
            // Standalone module without entry/exports (e.g. unit test) -> keep all.
            return false;
        }

        while let Some(fi) = work.pop() {
            for b in &m.functions[fi].blocks {
                for inst in &b.insts {
                    if matches!(inst.op, Opcode::Call | Opcode::Spawn | Opcode::FuncAddr)
                        && let Some(&ci) = by_name.get(inst.target.as_str())
                        && !reachable[ci]
                    {
                        reachable[ci] = true;
                        work.push(ci);
                    }
                }
            }
        }
    }

    let before = m.functions.len();
    let mut kept = Vec::with_capacity(before);
    for (i, f) in m.functions.drain(..).enumerate() {
        if reachable[i] {
            kept.push(f);
        }
    }
    let removed = before - kept.len();
    m.functions = kept;
    if removed > 0 {
        rep.dead_code_removed += removed;
        true
    } else {
        false
    }
}
