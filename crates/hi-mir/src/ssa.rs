//! SSA invariant verification, value-type lattice inference & checking,
//! critical-edge splitting, and SSA destruction with parallel-copy cycle breaking.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use rayon::prelude::*;

use crate::cfg::{CfgInfo, apply_vreg_subst};
use crate::ops::{
    check_inst, check_term, for_each_term_use, for_each_use, is_float_op, is_set_op, max_vreg,
};
use crate::types::{Block, Function, Inst, MirError, Module, Opcode, Term, TermKind, Value};

// ---------------------------------------------------------------------------
// Value-type lattice (`ValType`)
// ---------------------------------------------------------------------------

/// Inferred type of a 64-bit word: `None < {Int, Ptr, F64} < Word`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ValType {
    #[default]
    None = 0,
    Int = 1,
    Ptr = 2,
    F64 = 3,
    Word = 4,
}

impl ValType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Int => "int",
            Self::Ptr => "ptr",
            Self::F64 => "f64",
            Self::Word => "word",
        }
    }

    #[inline]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (a, b) if a as u8 == b as u8 => a,
            _ => Self::Word,
        }
    }
}

/// Computes the result type produced by `inst` given operand types.
pub fn result_type<F: Fn(Value) -> ValType>(inst: &Inst, type_of: F) -> ValType {
    match inst.op {
        Opcode::Alloc
        | Opcode::RegionEnter
        | Opcode::HeapMark
        | Opcode::ProfileBase
        | Opcode::DataAddr
        | Opcode::FrameAddr => ValType::Ptr,
        Opcode::Add | Opcode::Sub => {
            let a = type_of(inst.a);
            let b = type_of(inst.b);
            if (a == ValType::Ptr && b == ValType::Int)
                || (inst.op == Opcode::Add && a == ValType::Int && b == ValType::Ptr)
            {
                ValType::Ptr
            } else if a == ValType::Int && b == ValType::Int {
                ValType::Int
            } else {
                ValType::Word
            }
        }
        Opcode::Mov => type_of(inst.a),
        Opcode::Select => type_of(inst.c).join(type_of(inst.d)),
        Opcode::Phi => {
            let mut t = ValType::None;
            for arg in inst.phi_args() {
                t = t.join(type_of(arg.value));
            }
            t
        }
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FSqrt
        | Opcode::IntToFloat => ValType::F64,
        op if is_set_op(op)
            || matches!(
                op,
                Opcode::FEq
                    | Opcode::FNe
                    | Opcode::FLt
                    | Opcode::FLe
                    | Opcode::FloatToInt
                    | Opcode::Popcnt
                    | Opcode::Clz
                    | Opcode::Ctz
                    | Opcode::LoadByte
                    | Opcode::MMIORead
            ) =>
        {
            ValType::Int
        }
        _ => ValType::Word,
    }
}

/// Checks `inst` for definite type conflicts (pointer as float, float as address, non-pointer region exit).
pub fn type_error<F: Fn(Value) -> ValType, N: Fn(Value) -> String>(
    inst: &Inst,
    type_of: F,
    name: N,
) -> Result<(), String> {
    if is_float_op(inst.op) {
        for v in [inst.a, inst.b] {
            if type_of(v) == ValType::Ptr {
                return Err(format!("pointer {} used as a float", name(v)));
            }
        }
    }
    match inst.op {
        Opcode::Load
        | Opcode::Store
        | Opcode::LoadByte
        | Opcode::StoreByte
        | Opcode::FreeTop
        | Opcode::MMIORead
        | Opcode::MMIOWrite
        | Opcode::CallIndirect => {
            if type_of(inst.a) == ValType::F64 {
                return Err(format!("float {} used as an address", name(inst.a)));
            }
        }
        Opcode::RegionExit => {
            let t = type_of(inst.a);
            if t != ValType::Ptr {
                return Err(format!("region exit of {} {}", t.as_str(), name(inst.a)));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Sparse def-use worklist inference of [`ValType`] for every VReg in SSA function `func`.
pub fn infer_types(func: &Function) -> Vec<ValType> {
    let n_regs = max_vreg(func) as usize + 1;
    let mut types = vec![ValType::None; n_regs];
    let mut defs: Vec<&Inst> = Vec::new();
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n_regs];

    for b in &func.blocks {
        for inst in &b.insts {
            if inst.dst.is_vreg() {
                let idx = defs.len();
                defs.push(inst);
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v {
                        users[id as usize].push(idx);
                    }
                });
            }
        }
    }
    if defs.is_empty() {
        return types;
    }

    let mut work: Vec<usize> = (0..defs.len()).rev().collect();
    let mut in_work = vec![true; defs.len()];
    while let Some(i) = work.pop() {
        in_work[i] = false;
        let inst = defs[i];
        let Value::VReg(d) = inst.dst else { continue };
        let t = result_type(inst, |v| match v {
            Value::VReg(id) => types[id as usize],
            Value::Imm(_) => ValType::Int,
            _ => ValType::Word,
        });
        let joined = types[d as usize].join(t);
        if joined != types[d as usize] {
            types[d as usize] = joined;
            for &u in &users[d as usize] {
                if !in_work[u] {
                    in_work[u] = true;
                    work.push(u);
                }
            }
        }
    }
    types
}

/// Verifies that no instruction in SSA function `func` has a definite type conflict.
pub fn verify_types(func: &Function) -> Result<(), MirError> {
    let mut types: Option<Vec<ValType>> = None;
    for b in &func.blocks {
        for inst in &b.insts {
            let needs_check = is_float_op(inst.op)
                || matches!(
                    inst.op,
                    Opcode::Load
                        | Opcode::Store
                        | Opcode::LoadByte
                        | Opcode::StoreByte
                        | Opcode::FreeTop
                        | Opcode::MMIORead
                        | Opcode::MMIOWrite
                        | Opcode::CallIndirect
                        | Opcode::RegionExit
                );
            if !needs_check {
                continue;
            }
            let tbl = types.get_or_insert_with(|| infer_types(func));
            if let Err(msg) = type_error(
                inst,
                |v| match v {
                    Value::VReg(id) => tbl.get(id as usize).copied().unwrap_or(ValType::None),
                    Value::Imm(_) => ValType::Int,
                    _ => ValType::Word,
                },
                |v| v.to_string(),
            ) {
                return Err(MirError::Type {
                    func: func.name.clone(),
                    block: b.label.clone(),
                    msg,
                });
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SSA verification (`verify_ssa`, `verify_calls`, `verify_module_ssa`)
// ---------------------------------------------------------------------------

/// Verifies all SSA invariants on `func` in O(B*d + I + U).
pub fn verify_ssa(func: &Function) -> Result<(), MirError> {
    let fail = |block: &str, msg: String| MirError::Ssa {
        func: func.name.clone(),
        block: block.to_owned(),
        msg,
    };
    if func.blocks.is_empty() {
        return Err(fail("", "function has no blocks".into()));
    }
    let mut index: DetHashMap<&str, usize> = det_map();
    for (bi, b) in func.blocks.iter().enumerate() {
        if index.insert(b.label.as_str(), bi).is_some() {
            return Err(fail(&b.label, "duplicate block label".into()));
        }
    }
    for b in &func.blocks {
        for s in b.term.successors() {
            if !index.contains_key(s) {
                return Err(fail(&b.label, format!("branch to unknown block {s:?}")));
            }
        }
        if b.term.kind == TermKind::If && b.term.then_label == b.term.else_label {
            return Err(fail(
                &b.label,
                format!(
                    "conditional branch with identical targets {:?}",
                    b.term.then_label
                ),
            ));
        }
    }
    for &i in func.facts.secret.iter().chain(&func.facts.flow_secret) {
        if i < 0 || (i as usize) >= func.params.len() {
            return Err(fail(
                "",
                format!(
                    "secret parameter index {i} out of range for {} parameters",
                    func.params.len()
                ),
            ));
        }
    }
    for &i in &func.facts.cold_paths {
        if i < 0 {
            return Err(fail("", format!("negative cold path index {i}")));
        }
    }

    let mut loaded = det_set();
    for b in &func.blocks {
        for inst in &b.insts {
            check_inst(inst, false).map_err(|e| fail(&b.label, e.to_string()))?;
            if inst.op == Opcode::LoadParam {
                let idx = inst.b.as_imm().unwrap_or(u64::MAX);
                if idx >= func.params.len() as u64 {
                    return Err(fail(
                        &b.label,
                        format!(
                            "parameter {idx} out of range for {} parameters",
                            func.params.len()
                        ),
                    ));
                }
                if !loaded.insert(idx) {
                    return Err(fail(&b.label, format!("parameter {idx} loaded twice")));
                }
            }
        }
        check_term(&b.term, false).map_err(|e| fail(&b.label, e.to_string()))?;
    }

    let cfg = CfgInfo::analyze(func);
    let n_regs = max_vreg(func) as usize + 1;
    let mut def_block = vec![-1i32; n_regs];
    let mut def_pos = vec![-1i32; n_regs];

    for (bi, b) in func.blocks.iter().enumerate() {
        let mut phi_head = true;
        let mut param_head = bi == 0;
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst.op == Opcode::Phi {
                if bi == 0 {
                    return Err(fail(&b.label, "phi in the entry block".into()));
                }
                if !phi_head {
                    return Err(fail(&b.label, "phi after non-phi".into()));
                }
            } else {
                phi_head = false;
            }
            if inst.op == Opcode::LoadParam {
                if !param_head {
                    return Err(fail(
                        &b.label,
                        "parameter load outside the entry head".into(),
                    ));
                }
            } else {
                param_head = false;
            }
            if let Value::VReg(id) = inst.dst {
                let idx = id as usize;
                if def_block[idx] >= 0 {
                    return Err(fail(&b.label, format!("v{id} defined twice")));
                }
                def_block[idx] = bi as i32;
                def_pos[idx] = ii as i32;
            }
        }
    }

    let check_use = |v: Value, use_block: usize, use_pos: usize| -> Result<(), MirError> {
        let Value::VReg(id) = v else { return Ok(()) };
        let db = def_block[id as usize];
        let dp = def_pos[id as usize];
        if db < 0 {
            return Err(fail(
                &func.blocks[use_block].label,
                format!("v{id} used but never defined"),
            ));
        }
        let dbu = db as usize;
        if dbu == use_block {
            if (dp as usize) >= use_pos {
                return Err(fail(
                    &func.blocks[use_block].label,
                    format!("v{id} used before its definition"),
                ));
            }
        } else if !cfg.dominates(dbu, use_block) {
            return Err(fail(
                &func.blocks[use_block].label,
                format!(
                    "definition of v{id} in {:?} does not dominate use in {:?}",
                    func.blocks[dbu].label, func.blocks[use_block].label
                ),
            ));
        }
        Ok(())
    };

    for (bi, b) in func.blocks.iter().enumerate() {
        let mut pred_set: DetHashMap<&str, bool> = det_map();
        for &p in &cfg.pred[bi] {
            pred_set.insert(func.blocks[p].label.as_str(), false);
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst.op != Opcode::Phi {
                if cfg.is_reachable(bi) {
                    let mut err = None;
                    for_each_use(inst, |v| {
                        if err.is_none()
                            && let Err(e) = check_use(v, bi, ii)
                        {
                            err = Some(e);
                        }
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
                continue;
            }
            let args = inst.phi_args();
            if args.len() != cfg.pred[bi].len() {
                return Err(fail(
                    &b.label,
                    format!(
                        "phi {} has {} arguments for {} predecessors",
                        inst.dst,
                        args.len(),
                        cfg.pred[bi].len()
                    ),
                ));
            }
            for arg in args {
                match pred_set.get_mut(arg.pred.as_str()) {
                    None => {
                        return Err(fail(
                            &b.label,
                            format!(
                                "phi {} has argument for non-predecessor {:?}",
                                inst.dst, arg.pred
                            ),
                        ));
                    }
                    Some(seen) if *seen => {
                        return Err(fail(
                            &b.label,
                            format!("phi {} argument for {:?} repeated", inst.dst, arg.pred),
                        ));
                    }
                    Some(seen) => *seen = true,
                }
            }
            for arg in args {
                if let Some(&p) = index.get(arg.pred.as_str())
                    && cfg.is_reachable(bi)
                    && cfg.is_reachable(p)
                {
                    check_use(arg.value, p, func.blocks[p].insts.len())?;
                }
            }
            for seen in pred_set.values_mut() {
                *seen = false;
            }
        }
        if cfg.is_reachable(bi) {
            let mut err = None;
            for_each_term_use(&b.term, |v| {
                if err.is_none()
                    && let Err(e) = check_use(v, bi, b.insts.len())
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
    }

    Ok(())
}

/// Checks that every `Call`, `Spawn`, and `FuncAddr` resolves and matches arity.
pub fn verify_calls(
    m: &Module,
    func: &Function,
    by_name: &DetHashMap<&str, usize>,
) -> Result<(), MirError> {
    for b in &func.blocks {
        for inst in &b.insts {
            if !matches!(inst.op, Opcode::Call | Opcode::Spawn | Opcode::FuncAddr) {
                continue;
            }
            let local = by_name.get(inst.target.as_str()).copied();
            let ext = m.external.get(&inst.target);
            if inst.op == Opcode::FuncAddr {
                if local.is_none() && ext.is_none() {
                    return Err(MirError::msg(format!(
                        "backend: calls: {}/{}: address of unknown function {:?}",
                        func.name, b.label, inst.target
                    )));
                }
                continue;
            }
            let arity = match (local, ext) {
                (Some(i), _) => m.functions[i].params.len(),
                (None, Some(sig)) if inst.op == Opcode::Call => sig.params.len(),
                _ => {
                    return Err(MirError::msg(format!(
                        "backend: calls: {}/{}: unresolved call target {:?}",
                        func.name, b.label, inst.target
                    )));
                }
            };
            if inst.op == Opcode::Call && inst.args.len() != arity {
                return Err(MirError::msg(format!(
                    "backend: calls: {}/{}: call to {:?} with {} arguments: arity {arity}",
                    func.name,
                    b.label,
                    inst.target,
                    inst.args.len()
                )));
            }
        }
    }
    Ok(())
}

/// Parallel module-wide SSA, call-arity, and value-type verification via Rayon.
/// Reports the earliest failing function deterministically.
pub fn verify_module_ssa(m: &Module) -> Result<(), MirError> {
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    let mut errs: Vec<(usize, MirError)> = m
        .functions
        .par_iter()
        .enumerate()
        .filter_map(|(idx, f)| {
            if let Err(e) = verify_ssa(f) {
                return Some((idx, e));
            }
            if let Err(e) = verify_calls(m, f, &by_name) {
                return Some((idx, e));
            }
            if let Err(e) = verify_types(f) {
                return Some((idx, e));
            }
            None
        })
        .collect();
    if !errs.is_empty() {
        errs.sort_by_key(|(idx, _)| *idx);
        return Err(errs.into_iter().next().unwrap().1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// SSA Destruction (`simplify_phis`, `sink_phi_updates`, `destroy_ssa`)
// ---------------------------------------------------------------------------

/// Removes trivial phis (where all non-self incoming values are equal).
pub fn simplify_phis(func: &mut Function) -> bool {
    let mut changed = false;
    loop {
        let mut subst: DetHashMap<u32, Value> = det_map();
        for b in &mut func.blocks {
            let mut keep = Vec::with_capacity(b.insts.len());
            for inst in b.insts.drain(..) {
                if inst.op == Opcode::Phi {
                    let mut uniq: Option<Value> = None;
                    let mut trivial = true;
                    for arg in inst.phi_args() {
                        if arg.value == inst.dst {
                            continue;
                        }
                        match uniq {
                            None => uniq = Some(arg.value),
                            Some(u) if u == arg.value => {}
                            Some(_) => {
                                trivial = false;
                                break;
                            }
                        }
                    }
                    if trivial
                        && let (Value::VReg(did), Some(val)) = (inst.dst, uniq)
                    {
                        subst.insert(did, val);
                        continue;
                    }
                }
                keep.push(inst);
            }
            b.insts = keep;
        }
        if subst.is_empty() {
            break;
        }
        apply_vreg_subst(func, &subst);
        changed = true;
    }
    changed
}

/// Sinks single-use pure definitions inside a predecessor block closer to the
/// end of the block (right before phi-copy placement) when used exclusively by
/// a successor phi, shrinking live ranges before SSA destruction.
pub fn sink_phi_updates(func: &mut Function) {
    if func.blocks.len() < 2 {
        return;
    }
    let mut phi_uses: DetHashMap<u32, usize> = det_map();
    let mut other_uses: DetHashMap<u32, usize> = det_map();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::Phi {
                for arg in inst.phi_args() {
                    if let Value::VReg(id) = arg.value {
                        *phi_uses.entry(id).or_insert(0) += 1;
                    }
                }
            } else {
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v {
                        *other_uses.entry(id).or_insert(0) += 1;
                    }
                });
            }
        }
        for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v {
                *other_uses.entry(id).or_insert(0) += 1;
            }
        });
    }
    for b in &mut func.blocks {
        if b.insts.len() <= 2 {
            continue;
        }
        let mut normal = Vec::with_capacity(b.insts.len());
        let mut sunk = Vec::new();
        for inst in b.insts.drain(..) {
            if let Value::VReg(id) = inst.dst
                && crate::ops::is_speculatable(&inst)
                && phi_uses.get(&id).copied().unwrap_or(0) > 0
                && other_uses.get(&id).copied().unwrap_or(0) == 0
            {
                sunk.push(inst);
            } else {
                normal.push(inst);
            }
        }
        normal.extend(sunk);
        b.insts = normal;
    }
}

/// Destroys SSA form by:
/// 1. Splitting critical edges (`pred` with >1 succ -> `succ` with phis and >1 pred).
/// 2. Inserting parallel copies at the end of each predecessor block, serialized
///    soundly with a fresh temporary register whenever a parallel-copy cycle exists.
/// 3. Removing all `Opcode::Phi` instructions.
pub fn destroy_ssa(func: &mut Function) -> Result<(), MirError> {
    if func.blocks.is_empty() {
        return Ok(());
    }
    let has_any_phi = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == Opcode::Phi));
    if !has_any_phi {
        return Ok(());
    }

    // 1. Split critical edges into blocks that contain phis.
    let mut used_labels: DetHashSet<String> = func.blocks.iter().map(|b| b.label.clone()).collect();
    let mut split_counter = 0usize;
    let mut next_split_label = |from: &str, to: &str| -> String {
        loop {
            let lbl = format!("phi_edge_{from}_{to}_{split_counter}");
            split_counter += 1;
            if used_labels.insert(lbl.clone()) {
                return lbl;
            }
        }
    };

    let mut label_to_idx: DetHashMap<String, usize> = det_map();
    for (i, b) in func.blocks.iter().enumerate() {
        label_to_idx.insert(b.label.clone(), i);
    }

    let orig_len = func.blocks.len();
    let mut new_blocks: Vec<Block> = Vec::new();

    for pi in 0..orig_len {
        if func.blocks[pi].term.kind != TermKind::If {
            continue;
        }
        let pred_label = func.blocks[pi].label.clone();
        let then_lbl = func.blocks[pi].term.then_label.clone();
        let else_lbl = func.blocks[pi].term.else_label.clone();

        for (is_then, target_lbl) in [(true, then_lbl), (false, else_lbl)] {
            let Some(&ti) = label_to_idx.get(&target_lbl) else {
                continue;
            };
            let target_has_phi = func.blocks[ti].insts.iter().any(|i| i.op == Opcode::Phi);
            if !target_has_phi {
                continue;
            }
            // Split edge `pred_label -> target_lbl`!
            let split_lbl = next_split_label(&pred_label, &target_lbl);
            if is_then {
                func.blocks[pi].term.then_label = split_lbl.clone();
            } else {
                func.blocks[pi].term.else_label = split_lbl.clone();
            }
            // Update phis in target to reference `split_lbl` instead of `pred_label`.
            for inst in &mut func.blocks[ti].insts {
                if inst.op != Opcode::Phi {
                    break;
                }
                if let Some(phi) = inst.phi.as_deref_mut() {
                    for arg in phi.iter_mut() {
                        if arg.pred == pred_label {
                            arg.pred = split_lbl.clone();
                        }
                    }
                }
            }
            let mut sb = Block::new(split_lbl);
            sb.term = Term::branch(target_lbl);
            sb.cold = func.blocks[ti].cold;
            new_blocks.push(sb);
        }
    }
    func.blocks.extend(new_blocks);

    // 2. Collect parallel copies `(dst, src)` per predecessor block.
    let mut copies_by_pred: DetHashMap<String, Vec<(Value, Value)>> = det_map();
    for b in &mut func.blocks {
        let phi_end = b
            .insts
            .iter()
            .take_while(|i| i.op == Opcode::Phi)
            .count();
        if phi_end == 0 {
            continue;
        }
        let phis: Vec<Inst> = b.insts.drain(..phi_end).collect();
        for phi in phis {
            for arg in phi.phi_args() {
                if phi.dst != arg.value {
                    copies_by_pred
                        .entry(arg.pred.clone())
                        .or_default()
                        .push((phi.dst, arg.value));
                }
            }
        }
    }

    // 3. Sequentialize parallel copies in each predecessor block (handling cycles with a fresh tmp).
    let mut next_reg = max_vreg(func) + 1;
    for b in &mut func.blocks {
        let Some(mut pending) = copies_by_pred.remove(&b.label) else {
            continue;
        };
        let mut emitted = Vec::with_capacity(pending.len() + 2);
        while !pending.is_empty() {
            // Find any copy `(dst, src)` whose `dst` is NOT read as a `src` by another pending copy.
            let ready = pending.iter().position(|(dst, _)| {
                !pending.iter().any(|(_, s)| *s == *dst)
            });
            if let Some(idx) = ready {
                let (dst, src) = pending.swap_remove(idx);
                if dst != src {
                    emitted.push(Inst::mov(dst, src));
                }
            } else {
                // Cycle! Break it by saving `pending[0].0` (which is some copy's src) into a fresh tmp.
                let tmp = Value::VReg(next_reg);
                next_reg += 1;
                let victim = pending[0].0;
                emitted.push(Inst::mov(tmp, victim));
                for (_, src) in &mut pending {
                    if *src == victim {
                        *src = tmp;
                    }
                }
            }
        }
        b.insts.extend(emitted);
    }

    Ok(())
}

/// Reorders `Add(y, t)` -> `Add(t, y)` when `t = Shl(x, 1|2|3)` so shift-add
/// encoders (x86-64 LEA, AArch64 shifted-add, RISC-V Zba `sh1add`/`sh2add`/`sh3add`)
/// match a canonical operand order!
pub fn tie_shift_adds(func: &mut Function) {
    for b in &mut func.blocks {
        let mut shift_scaled: DetHashSet<u32> = det_set();
        for inst in &mut b.insts {
            if inst.op == Opcode::Shl
                && let (Value::VReg(dst), Value::Imm(s)) = (inst.dst, inst.b)
                && matches!(s, 1..=3)
            {
                shift_scaled.insert(dst);
            } else if inst.op == Opcode::Add
                && let Value::VReg(bid) = inst.b
                && shift_scaled.contains(&bid)
                && !matches!(inst.a, Value::VReg(aid) if shift_scaled.contains(&aid))
            {
                std::mem::swap(&mut inst.a, &mut inst.b);
            }
        }
    }
}
