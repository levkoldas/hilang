//! Loop optimizations:
//! - Induction-variable simplification with preheader insertion, chains of
//!   recurrences (Bachmann-Wang-Zima ISSAC'94), closed-form exit values,
//!   dead-total-loop deletion, and LICM (`simplify_induction_variables`)
//! - LCSSA + constant-trip-count full loop unrolling (`unroll-by-grade`) and
//!   unknown-trip-count 2x loop unrolling (`unroll-twice`) (`unroll_loops`)
//! - Loop vectorization & Minotaur-style BDD-verified SIMD lane program synthesis
//!   supporting `fill:`, `copy:`, `map:`, `reduce-*`, ordered float `fold-f*`,
//!   multi-op chains, strided loads, and RVV VLA (`vectorize_loops`)

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use smallvec::SmallVec;

use crate::cfg::{CfgInfo, apply_vreg_subst, remove_unreachable_blocks};
use crate::ops::{
    for_each_term_use, for_each_term_use_mut, for_each_use, for_each_use_mut, has_side_effect,
    is_speculatable, max_vreg,
};
use crate::types::{
    Block, Cond, Features, Function, Inst, Opcode, PhiArg, Report, Target, Term, TermKind, Value,
};

// ---------------------------------------------------------------------------
// Preheader Insertion & LCSSA Helpers
// ---------------------------------------------------------------------------

/// Ensures a natural loop has a dedicated single-successor preheader block.
/// Returns the preheader block index if one exists or was inserted.
fn ensure_preheader(func: &mut Function, header_lbl: &str, loop_block_labels: &DetHashSet<String>) -> Option<usize> {
    let cfg = CfgInfo::reachable(func);
    let &h = cfg.index.get(header_lbl)?;
    let outside: Vec<usize> = cfg.pred[h]
        .iter()
        .copied()
        .filter(|&p| !loop_block_labels.contains(&func.blocks[p].label))
        .collect();
    if outside.is_empty() {
        return None;
    }
    if outside.len() == 1 {
        let p = outside[0];
        if func.blocks[p].term.kind == TermKind::Branch
            && func.blocks[p].term.then_label == header_lbl
        {
            return Some(p);
        }
    }

    // Insert a dedicated preheader block redirecting all outside predecessors into it.
    let mut used: DetHashSet<String> = func.blocks.iter().map(|b| b.label.clone()).collect();
    let mut pre_lbl = format!("{header_lbl}_pre");
    let mut k = 1usize;
    while !used.insert(pre_lbl.clone()) {
        pre_lbl = format!("{header_lbl}_pre{k}");
        k += 1;
    }

    let mut pre = Block::new(pre_lbl.clone());
    pre.term = Term::branch(header_lbl.to_owned());

    let outside_labels: DetHashSet<String> = outside
        .iter()
        .map(|&p| func.blocks[p].label.clone())
        .collect();

    // Redirect outside predecessors from `header_lbl` to `pre_lbl`.
    for &p in &outside {
        let t = &mut func.blocks[p].term;
        match t.kind {
            TermKind::Branch => {
                if t.then_label == header_lbl {
                    t.then_label = pre_lbl.clone();
                }
            }
            TermKind::If => {
                if t.then_label == header_lbl {
                    t.then_label = pre_lbl.clone();
                }
                if t.else_label == header_lbl {
                    t.else_label = pre_lbl.clone();
                }
            }
            TermKind::Return | TermKind::Exit => {}
        }
    }

    // Split header phis: move outside incoming args into preheader phis if multiple outside preds.
    let mut next_reg = max_vreg(func) + 1;
    for inst in &mut func.blocks[h].insts {
        if inst.op != Opcode::Phi {
            break;
        }
        let Some(phi) = inst.phi.as_deref_mut() else {
            continue;
        };
        let mut out_args = Vec::new();
        let mut in_args = Vec::new();
        for arg in phi.drain(..) {
            if outside_labels.contains(&arg.pred) {
                out_args.push(arg);
            } else {
                in_args.push(arg);
            }
        }
        let pre_val = if out_args.len() == 1 {
            out_args[0].value
        } else {
            let v = Value::VReg(next_reg);
            next_reg += 1;
            pre.insts.push(Inst::phi(v, out_args));
            v
        };
        in_args.insert(
            0,
            PhiArg {
                pred: pre_lbl.clone(),
                value: pre_val,
            },
        );
        *phi = in_args;
    }

    let idx = func.blocks.len();
    func.blocks.push(pre);
    Some(idx)
}

/// Inserts LCSSA phis in `exit_bi` for every VReg defined inside `loop_blocks`
/// and used outside `loop_blocks`.
fn to_lcssa(func: &mut Function, loop_blocks: &DetHashSet<usize>, header_lbl: &str, exit_bi: usize) {
    let mut loop_defs = det_set();
    let mut loop_labels = det_set();
    for &bi in loop_blocks {
        loop_labels.insert(func.blocks[bi].label.clone());
        for inst in &func.blocks[bi].insts {
            if let Value::VReg(id) = inst.dst {
                loop_defs.insert(id);
            }
        }
    }

    let mut escaped: Vec<u32> = Vec::new();
    let mut seen = det_set();
    for (bi, b) in func.blocks.iter().enumerate() {
        if loop_blocks.contains(&bi) {
            continue;
        }
        for inst in &b.insts {
            if inst.op == Opcode::Phi {
                for arg in inst.phi_args() {
                    if !loop_labels.contains(&arg.pred)
                        && let Value::VReg(id) = arg.value
                        && loop_defs.contains(&id)
                        && seen.insert(id)
                    {
                        escaped.push(id);
                    }
                }
            } else {
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v
                        && loop_defs.contains(&id)
                        && seen.insert(id)
                    {
                        escaped.push(id);
                    }
                });
            }
        }
        for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v
                && loop_defs.contains(&id)
                && seen.insert(id)
            {
                escaped.push(id);
            }
        });
    }

    if escaped.is_empty() {
        return;
    }

    let mut subst: DetHashMap<u32, Value> = det_map();
    let mut new_phis = Vec::with_capacity(escaped.len());
    for (next_reg, id) in (max_vreg(func) + 1..).zip(escaped) {
        let fresh = Value::VReg(next_reg);
        new_phis.push(Inst::phi(
            fresh,
            vec![PhiArg {
                pred: header_lbl.to_owned(),
                value: Value::VReg(id),
            }],
        ));
        subst.insert(id, fresh);
    }

    // Substitute outside-loop uses (excluding the newly inserted LCSSA phis themselves).
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        if loop_blocks.contains(&bi) {
            continue;
        }
        for inst in &mut b.insts {
            if inst.op == Opcode::Phi {
                if let Some(phi) = inst.phi.as_deref_mut() {
                    for arg in phi.iter_mut() {
                        if !loop_labels.contains(&arg.pred)
                            && let Value::VReg(id) = arg.value
                            && let Some(&rep_v) = subst.get(&id)
                        {
                            arg.value = rep_v;
                        }
                    }
                }
            } else {
                for_each_use_mut(inst, |v| {
                    if let Value::VReg(id) = *v
                        && let Some(&rep_v) = subst.get(&id)
                    {
                        *v = rep_v;
                    }
                });
            }
        }
        for_each_term_use_mut(&mut b.term, |v| {
            if let Value::VReg(id) = *v
                && let Some(&rep_v) = subst.get(&id)
            {
                *v = rep_v;
            }
        });
    }

    let exit_insts = &mut func.blocks[exit_bi].insts;
    exit_insts.splice(0..0, new_phis);
}

// ---------------------------------------------------------------------------
// Chains of Recurrences, Closed-Form Exit Values, Dead Loop Deletion & LICM
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AffineForm {
    coef: u64,
    konst: u64,
    terms: Vec<(Value, u64)>,
}

impl AffineForm {
    fn scale(&self, k: u64) -> Self {
        Self {
            coef: self.coef.wrapping_mul(k),
            konst: self.konst.wrapping_mul(k),
            terms: self
                .terms
                .iter()
                .map(|&(v, c)| (v, c.wrapping_mul(k)))
                .collect(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        terms.extend_from_slice(&other.terms);
        Self {
            coef: self.coef.wrapping_add(other.coef),
            konst: self.konst.wrapping_add(other.konst),
            terms,
        }
    }

    fn is_const(&self) -> bool {
        self.coef == 0 && self.terms.is_empty()
    }
}

fn affine_of(
    v: Value,
    iv: Value,
    loop_defs: &DetHashMap<u32, Inst>,
    visiting: &mut DetHashSet<u32>,
) -> Option<AffineForm> {
    if let Value::Imm(c) = v {
        return Some(AffineForm {
            coef: 0,
            konst: c,
            terms: Vec::new(),
        });
    }
    if v == iv {
        return Some(AffineForm {
            coef: 1,
            konst: 0,
            terms: Vec::new(),
        });
    }
    let Value::VReg(id) = v else { return None };
    let Some(inst) = loop_defs.get(&id) else {
        // Loop-invariant VReg
        return Some(AffineForm {
            coef: 0,
            konst: 0,
            terms: vec![(v, 1)],
        });
    };
    if !visiting.insert(id) {
        return None;
    }
    let res = match inst.op {
        Opcode::Mov => affine_of(inst.a, iv, loop_defs, visiting),
        Opcode::Add => {
            let a = affine_of(inst.a, iv, loop_defs, visiting)?;
            let b = affine_of(inst.b, iv, loop_defs, visiting)?;
            Some(a.add(&b))
        }
        Opcode::Sub => {
            let a = affine_of(inst.a, iv, loop_defs, visiting)?;
            let b = affine_of(inst.b, iv, loop_defs, visiting)?;
            Some(a.add(&b.scale(u64::MAX)))
        }
        Opcode::Mul => {
            let a = affine_of(inst.a, iv, loop_defs, visiting)?;
            let b = affine_of(inst.b, iv, loop_defs, visiting)?;
            if b.is_const() {
                Some(a.scale(b.konst))
            } else if a.is_const() {
                Some(b.scale(a.konst))
            } else {
                None
            }
        }
        Opcode::Shl => {
            let s = inst.b.as_imm()?;
            let a = affine_of(inst.a, iv, loop_defs, visiting)?;
            Some(a.scale(1u64.wrapping_shl((s & 63) as u32)))
        }
        _ => None,
    };
    visiting.remove(&id);
    res
}

fn emit_linear_val(
    out: &mut Vec<Inst>,
    next_reg: &mut u32,
    form: &AffineForm,
    iv_init: Value,
) -> Value {
    let mut fresh = || {
        let r = Value::VReg(*next_reg);
        *next_reg += 1;
        r
    };
    let mut acc: Option<Value> = if form.konst != 0 {
        Some(Value::Imm(form.konst))
    } else {
        None
    };
    let mut add_term = |val: Value, k: u64, acc: &mut Option<Value>| {
        if k == 0 {
            return;
        }
        let scaled = if k == 1 {
            val
        } else if k == u64::MAX {
            let r = fresh();
            out.push(Inst::new(Opcode::Sub, r, Value::Imm(0), val));
            r
        } else {
            let r = fresh();
            out.push(Inst::new(Opcode::Mul, r, val, Value::Imm(k)));
            r
        };
        *acc = Some(match *acc {
            None => scaled,
            Some(prev) => {
                let r = fresh();
                out.push(Inst::new(Opcode::Add, r, prev, scaled));
                r
            }
        });
    };
    if form.coef != 0 {
        add_term(iv_init, form.coef, &mut acc);
    }
    for &(v, k) in &form.terms {
        add_term(v, k, &mut acc);
    }
    acc.unwrap_or(Value::Imm(0))
}

/// Emits exact `N * (N - 1) / 2` mod 2^64 by halving whichever of `N` or `N - 1` is even.
fn emit_tri_number(out: &mut Vec<Inst>, next_reg: &mut u32, n: Value) -> Value {
    let mut fresh = || {
        let r = Value::VReg(*next_reg);
        *next_reg += 1;
        r
    };
    let nm1 = fresh();
    out.push(Inst::new(Opcode::Sub, nm1, n, Value::Imm(1)));
    let lsb = fresh();
    out.push(Inst::new(Opcode::And, lsb, n, Value::Imm(1)));
    let n_half = fresh();
    out.push(Inst::new(Opcode::Sar, n_half, n, Value::Imm(1)));
    let nm1_half = fresh();
    out.push(Inst::new(Opcode::Sar, nm1_half, nm1, Value::Imm(1)));
    // Use logical right shift by masking top bit for unsigned halving: `(x >> 1) & 0x7fff_ffff_ffff_ffff`
    let mask63 = Value::Imm(0x7fff_ffff_ffff_ffff);
    let n_uhalf = fresh();
    out.push(Inst::new(Opcode::And, n_uhalf, n_half, mask63));
    let nm1_uhalf = fresh();
    out.push(Inst::new(Opcode::And, nm1_uhalf, nm1_half, mask63));
    let f1 = fresh();
    out.push(Inst {
        op: Opcode::Select,
        cmp: Cond::Eq,
        dst: f1,
        a: lsb,
        b: Value::Imm(0),
        c: n_uhalf,
        d: n,
        ..Inst::default()
    });
    let f2 = fresh();
    out.push(Inst {
        op: Opcode::Select,
        cmp: Cond::Eq,
        dst: f2,
        a: lsb,
        b: Value::Imm(0),
        c: nm1,
        d: nm1_uhalf,
        ..Inst::default()
    });
    let prod = fresh();
    out.push(Inst::new(Opcode::Mul, prod, f1, f2));
    prod
}

/// Simplifies induction variables via chains of recurrences (closed-form exit
/// values & dead total loop deletion), preheader insertion, and LICM hoisting.
pub fn simplify_induction_variables(
    func: &mut Function,
    pure_funcs: &DetHashSet<String>,
    rep: &mut Report,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let mut changed = false;

    // Pass 1: Closed-form Chains of Recurrences exit substitution + dead-total-loop deletion.
    let cfg = CfgInfo::analyze(func);
    for lp in &cfg.loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let h = lp.header;
        let latch = lp.latches[0];
        let h_lbl = func.blocks[h].label.clone();
        let latch_lbl = func.blocks[latch].label.clone();

        // Single exit edge from header: `if (iv cmp bound) body exit` (or swapped).
        let term = &func.blocks[h].term;
        if term.kind != TermKind::If {
            continue;
        }
        let then_bi = cfg.index.get(&term.then_label).copied();
        let else_bi = cfg.index.get(&term.else_label).copied();
        let (Some(tbi), Some(ebi)) = (then_bi, else_bi) else {
            continue;
        };
        let (cmp, iv_val, bound_val, exit_bi) = if lp.block_set.contains(&tbi) && !lp.block_set.contains(&ebi) {
            (term.cmp, term.a, term.b, ebi)
        } else if lp.block_set.contains(&ebi) && !lp.block_set.contains(&tbi) {
            let Some(inv) = term.cmp.inverse() else {
                continue;
            };
            (inv, term.a, term.b, tbi)
        } else {
            continue;
        };
        if cfg.pred[exit_bi].len() != 1 {
            continue;
        }
        // Reject loops with any other exit edge.
        let mut extra_exits = false;
        for &bi in &lp.blocks {
            if bi == h {
                continue;
            }
            if matches!(func.blocks[bi].term.kind, TermKind::Return | TermKind::Exit) {
                extra_exits = true;
                break;
            }
            for &s in &cfg.succ[bi] {
                if !lp.block_set.contains(&s) {
                    extra_exits = true;
                    break;
                }
            }
        }
        if extra_exits {
            continue;
        }
        let Value::VReg(iv_id) = iv_val else { continue };

        // Collect all loop definitions.
        let mut loop_defs: DetHashMap<u32, Inst> = det_map();
        let mut loop_has_effect = false;
        for &bi in &lp.blocks {
            for inst in &func.blocks[bi].insts {
                if has_side_effect(inst, pure_funcs) || inst.op == Opcode::Alloc {
                    loop_has_effect = true;
                }
                if let Value::VReg(id) = inst.dst {
                    loop_defs.insert(id, inst.clone());
                }
            }
        }
        // Bound must be loop-invariant.
        if let Value::VReg(bid) = bound_val
            && loop_defs.contains_key(&bid)
        {
            continue;
        }

        // Ensure dedicated preheader.
        let loop_labels: DetHashSet<String> = lp
            .blocks
            .iter()
            .map(|&b| func.blocks[b].label.clone())
            .collect();
        let Some(pre_bi) = ensure_preheader(func, &h_lbl, &loop_labels) else {
            continue;
        };
        let pre_lbl = func.blocks[pre_bi].label.clone();

        // Check header phis: find IV `iv = {i0, +, s}` with `s = ±1` and check affine accumulators.
        let phi_count = func.blocks[h]
            .insts
            .iter()
            .take_while(|i| i.op == Opcode::Phi)
            .count();
        let mut iv_init = Value::None;
        let mut iv_step: i64 = 0;
        let mut phi_infos: Vec<(u32, Value, Value)> = Vec::new();
        for phi in &func.blocks[h].insts[..phi_count] {
            let Value::VReg(did) = phi.dst else { continue };
            let mut init_v = Value::None;
            let mut next_v = Value::None;
            for arg in phi.phi_args() {
                if arg.pred == pre_lbl {
                    init_v = arg.value;
                } else if arg.pred == latch_lbl {
                    next_v = arg.value;
                }
            }
            if did == iv_id {
                iv_init = init_v;
                if let Value::VReg(nid) = next_v
                    && let Some(inc) = loop_defs.get(&nid)
                {
                    if inc.op == Opcode::Add
                        && ((inc.a == iv_val && inc.b == Value::Imm(1))
                            || (inc.b == iv_val && inc.a == Value::Imm(1)))
                    {
                        iv_step = 1;
                    } else if (inc.op == Opcode::Sub && inc.a == iv_val && inc.b == Value::Imm(1))
                        || (inc.op == Opcode::Add
                            && ((inc.a == iv_val && inc.b == Value::Imm(u64::MAX))
                                || (inc.b == iv_val && inc.a == Value::Imm(u64::MAX))))
                    {
                        iv_step = -1;
                    }
                }
            }
            phi_infos.push((did, init_v, next_v));
        }

        // Trip count `N` for canonical `<` with step +1, or `>` with step -1, or `!=` with step ±1.
        let trip_ok = (iv_step == 1 && matches!(cmp, Cond::Lt | Cond::Le | Cond::Ne))
            || (iv_step == -1 && matches!(cmp, Cond::Gt | Cond::Ge | Cond::Ne));
        if !trip_ok || iv_init.is_none() {
            continue;
        }

        // For each header phi used outside the loop, see if it has an exact closed form!
        let mut outside_uses: DetHashSet<u32> = det_set();
        for (bi, b) in func.blocks.iter().enumerate() {
            if lp.block_set.contains(&bi) {
                continue;
            }
            for inst in &b.insts {
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v && loop_defs.contains_key(&id) {
                        outside_uses.insert(id);
                    }
                });
            }
            for_each_term_use(&b.term, |v| {
                if let Value::VReg(id) = v && loop_defs.contains_key(&id) {
                    outside_uses.insert(id);
                }
            });
        }

        // Only handle closed forms for header phis; if a non-phi inside loop escapes, skip deletion.
        let header_phi_ids: DetHashSet<u32> = phi_infos.iter().map(|&(d, _, _)| d).collect();
        let mut closed_specs: Vec<(u32, Value, AffineForm)> = Vec::new();
        let mut all_escaped_closed = true;

        for &uid in &outside_uses {
            if !header_phi_ids.contains(&uid) {
                all_escaped_closed = false;
                continue;
            }
            let &(_, init_v, next_v) = phi_infos.iter().find(|&&(d, _, _)| d == uid).unwrap();
            if uid == iv_id {
                closed_specs.push((
                    uid,
                    init_v,
                    AffineForm {
                        coef: 0,
                        konst: iv_step as u64,
                        terms: Vec::new(),
                    },
                ));
                continue;
            }
            // Match `next = phi + delta` or `next = delta + phi` or `next = phi - delta` where `delta` is affine in `iv`.
            let phi_v = Value::VReg(uid);
            let mut delta_form: Option<AffineForm> = None;
            if let Value::VReg(nid) = next_v
                && let Some(up) = loop_defs.get(&nid)
            {
                let mut vis = det_set();
                if up.op == Opcode::Add {
                    if up.a == phi_v {
                        delta_form = affine_of(up.b, iv_val, &loop_defs, &mut vis);
                    } else if up.b == phi_v {
                        delta_form = affine_of(up.a, iv_val, &loop_defs, &mut vis);
                    }
                } else if up.op == Opcode::Sub && up.a == phi_v {
                    delta_form = affine_of(up.b, iv_val, &loop_defs, &mut vis)
                        .map(|f| f.scale(u64::MAX));
                }
            }
            if let Some(df) = delta_form {
                closed_specs.push((uid, init_v, df));
            } else {
                all_escaped_closed = false;
            }
        }

        // Only rewrite when we have at least one closed-form exit value AND (either total loop deletion
        // or pure arithmetic savings, AND `cmp` isn't `Ne` with potential wrap unless safe).
        if !closed_specs.is_empty() && matches!(cmp, Cond::Lt | Cond::Gt) {
            let mut next_reg = max_vreg(func) + 1;
            let mut emitted: Vec<Inst> = Vec::new();
            let fresh = |nr: &mut u32| {
                let r = Value::VReg(*nr);
                *nr += 1;
                r
            };

            // Compute trip count `N = max(bound - i0, 0)` (for step +1, `<`) or `max(i0 - bound, 0)` (for step -1, `>`).
            let diff = fresh(&mut next_reg);
            let trip_n = fresh(&mut next_reg);
            if iv_step == 1 {
                emitted.push(Inst::new(Opcode::Sub, diff, bound_val, iv_init));
                emitted.push(Inst {
                    op: Opcode::Select,
                    cmp: Cond::Lt,
                    dst: trip_n,
                    a: iv_init,
                    b: bound_val,
                    c: diff,
                    d: Value::Imm(0),
                    ..Inst::default()
                });
            } else {
                emitted.push(Inst::new(Opcode::Sub, diff, iv_init, bound_val));
                emitted.push(Inst {
                    op: Opcode::Select,
                    cmp: Cond::Gt,
                    dst: trip_n,
                    a: iv_init,
                    b: bound_val,
                    c: diff,
                    d: Value::Imm(0),
                    ..Inst::default()
                });
            }

            let mut tri_val: Option<Value> = None;
            let mut subst: DetHashMap<u32, Value> = det_map();
            for (uid, init_v, df) in &closed_specs {
                // exit_val = init_v + N * (c*i0 + v) + c * s * N*(N-1)/2
                let base_step = emit_linear_val(&mut emitted, &mut next_reg, df, iv_init);
                let lin = fresh(&mut next_reg);
                emitted.push(Inst::new(Opcode::Mul, lin, trip_n, base_step));
                let mut total = fresh(&mut next_reg);
                emitted.push(Inst::new(Opcode::Add, total, *init_v, lin));
                if df.coef != 0 {
                    let tri = *tri_val.get_or_insert_with(|| {
                        emit_tri_number(&mut emitted, &mut next_reg, trip_n)
                    });
                    let cs = df.coef.wrapping_mul(iv_step as u64);
                    let quad = if cs == 1 {
                        tri
                    } else {
                        let q = fresh(&mut next_reg);
                        emitted.push(Inst::new(Opcode::Mul, q, tri, Value::Imm(cs)));
                        q
                    };
                    let t2 = fresh(&mut next_reg);
                    emitted.push(Inst::new(Opcode::Add, t2, total, quad));
                    total = t2;
                }
                subst.insert(*uid, total);
            }

            // Place closed-form calculation into `pre_bi` and substitute outside-loop uses.
            func.blocks[pre_bi].insts.extend(emitted);
            for (bi, b) in func.blocks.iter_mut().enumerate() {
                if lp.block_set.contains(&bi) {
                    continue;
                }
                for inst in &mut b.insts {
                    for_each_use_mut(inst, |v| {
                        if let Value::VReg(id) = *v
                            && let Some(&rep_v) = subst.get(&id)
                        {
                            *v = rep_v;
                        }
                    });
                }
                for_each_term_use_mut(&mut b.term, |v| {
                    if let Value::VReg(id) = *v
                        && let Some(&rep_v) = subst.get(&id)
                    {
                        *v = rep_v;
                    }
                });
            }

            // Dead-total-loop deletion: if pure/side-effect-free and all escaped values were replaced!
            if func.facts.pure && !loop_has_effect && all_escaped_closed {
                let exit_lbl = func.blocks[exit_bi].label.clone();
                func.blocks[pre_bi].term = Term::branch(exit_lbl);
                for inst in &mut func.blocks[exit_bi].insts {
                    if inst.op == Opcode::Phi
                        && let Some(phi) = inst.phi.as_deref_mut()
                    {
                        for arg in phi.iter_mut() {
                            if arg.pred == h_lbl {
                                arg.pred = pre_lbl.clone();
                            }
                        }
                    }
                }
                remove_unreachable_blocks(func);
                rep.dead_code_removed += lp.blocks.len();
            }
            return true;
        }
    }

    // Pass 2: LICM — hoist loop-invariant speculatable instructions into preheaders.
    let cfg = CfgInfo::analyze(func);
    for lp in &cfg.loops {
        let h_lbl = func.blocks[lp.header].label.clone();
        let loop_labels: DetHashSet<String> = lp
            .blocks
            .iter()
            .map(|&b| func.blocks[b].label.clone())
            .collect();
        let Some(pre) = ensure_preheader(func, &h_lbl, &loop_labels) else {
            continue;
        };

        let mut loop_defs = det_set();
        for &bi in &lp.blocks {
            for inst in &func.blocks[bi].insts {
                if let Value::VReg(id) = inst.dst {
                    loop_defs.insert(id);
                }
            }
        }

        loop {
            let mut hoisted_any = false;
            for &bi in &lp.blocks {
                let mut keep = Vec::with_capacity(func.blocks[bi].insts.len());
                let old = std::mem::take(&mut func.blocks[bi].insts);
                for inst in old {
                    if inst.op != Opcode::Phi
                        && inst.op != Opcode::Mov
                        && is_speculatable(&inst)
                        && inst.dst.is_vreg()
                    {
                        let mut inv = true;
                        for_each_use(&inst, |v| {
                            if let Value::VReg(id) = v
                                && loop_defs.contains(&id)
                            {
                                inv = false;
                            }
                        });
                        if inv {
                            if let Value::VReg(id) = inst.dst {
                                loop_defs.remove(&id);
                            }
                            func.blocks[pre].insts.push(inst);
                            rep.loop_invariants_hoisted += 1;
                            hoisted_any = true;
                            changed = true;
                            continue;
                        }
                    }
                    keep.push(inst);
                }
                func.blocks[bi].insts = keep;
            }
            if !hoisted_any {
                break;
            }
        }
    }

    changed
}

// ---------------------------------------------------------------------------
// Loop Unrolling: Full Constant-Trip (`unroll-by-grade`) + 2x (`unroll-twice`) + LCSSA
// ---------------------------------------------------------------------------

/// Unrolls small constant-trip counted loops (`unroll-by-grade`) and small
/// pure unknown-trip innermost loops by 2x (`unroll-twice`) with LCSSA.
pub fn unroll_loops(func: &mut Function, rep: &mut Report) -> bool {
    const MAX_UNROLL_TRIP: u64 = 16;
    const MAX_UNROLL_BODY: usize = 8;
    const UNROLL_TWICE_MAX_INSTS: usize = 16;

    if func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    for lp in &cfg.loops {
        if lp.blocks.len() != 2 || lp.latches.len() != 1 {
            continue;
        }
        let h = lp.header;
        let body = lp.latches[0];
        if h == body {
            continue;
        }
        if func.blocks[body].term.kind != TermKind::Branch
            || func.blocks[body].term.then_label != func.blocks[h].label
        {
            continue;
        }
        if func.blocks[body].insts.iter().any(|i| i.op == Opcode::Phi) {
            continue;
        }
        let outside_preds: Vec<usize> = cfg.pred[h]
            .iter()
            .copied()
            .filter(|p| !lp.block_set.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];
        if func.blocks[pre].term.kind != TermKind::Branch {
            continue;
        }

        let phi_count = func.blocks[h]
            .insts
            .iter()
            .take_while(|i| i.op == Opcode::Phi)
            .count();
        if phi_count != func.blocks[h].insts.len() || phi_count == 0 {
            continue;
        }
        let term = &func.blocks[h].term;
        if term.kind != TermKind::If || term.then_label != func.blocks[body].label {
            continue;
        }
        let exit_label = term.else_label.clone();
        let Some(&exit_bi) = cfg.index.get(&exit_label) else {
            continue;
        };
        if cfg.pred[exit_bi].len() != 1 {
            continue;
        }

        let pre_label = func.blocks[pre].label.clone();
        let body_label = func.blocks[body].label.clone();
        let header_label = func.blocks[h].label.clone();

        // Check for constant-trip full unrolling first (`unroll-by-grade`).
        if func.blocks[body].insts.len() <= MAX_UNROLL_BODY
            && term.cmp == Cond::Lt
            && let (Value::VReg(iv_id), Value::Imm(bound_u)) = (term.a, term.b)
            && (0..=(MAX_UNROLL_TRIP as i64)).contains(&(bound_u as i64))
        {
            let bound = bound_u as i64;
            let mut iv_ok = false;
            let mut phi_specs: Vec<(u32, Value, Value)> = Vec::new();
            for phi in &func.blocks[h].insts {
                let Value::VReg(dst) = phi.dst else { continue };
                let mut init_v = Value::None;
                let mut latch_v = Value::None;
                for arg in phi.phi_args() {
                    if arg.pred == pre_label {
                        init_v = arg.value;
                    } else if arg.pred == body_label {
                        latch_v = arg.value;
                    }
                }
                if dst == iv_id
                    && init_v == Value::Imm(0)
                    && let Some(inc) = func.blocks[body].insts.iter().find(|i| i.dst == latch_v)
                    && matches!(inc.op, Opcode::Add | Opcode::AddChecked)
                    && ((inc.a == Value::VReg(iv_id) && inc.b == Value::Imm(1))
                        || (inc.b == Value::VReg(iv_id) && inc.a == Value::Imm(1)))
                {
                    iv_ok = true;
                }
                phi_specs.push((dst, init_v, latch_v));
            }
            if iv_ok {
                to_lcssa(func, &lp.block_set, &header_label, exit_bi);
                let mut next_reg = max_vreg(func) + 1;
                let mut cur_phi_vals: DetHashMap<u32, Value> = det_map();
                for &(dst, init_v, _) in &phi_specs {
                    cur_phi_vals.insert(dst, init_v);
                }
                let body_template = func.blocks[body].insts.clone();
                for _iter in 0..bound {
                    let mut iter_map = cur_phi_vals.clone();
                    for tmpl in &body_template {
                        let mut cloned = tmpl.clone();
                        for_each_use_mut(&mut cloned, |v| {
                            if let Value::VReg(id) = *v
                                && let Some(&mapped) = iter_map.get(&id)
                            {
                                *v = mapped;
                            }
                        });
                        if let Value::VReg(old_dst) = cloned.dst {
                            let fresh = Value::VReg(next_reg);
                            next_reg += 1;
                            cloned.dst = fresh;
                            iter_map.insert(old_dst, fresh);
                        }
                        func.blocks[pre].insts.push(cloned);
                    }
                    let mut next_phi_vals = det_map();
                    for &(dst, _, latch_v) in &phi_specs {
                        let mapped = match latch_v {
                            Value::VReg(id) => iter_map.get(&id).copied().unwrap_or(latch_v),
                            other => other,
                        };
                        next_phi_vals.insert(dst, mapped);
                    }
                    cur_phi_vals = next_phi_vals;
                }

                func.blocks[pre].term = Term::branch(exit_label.clone());
                for inst in &mut func.blocks[exit_bi].insts {
                    if inst.op == Opcode::Phi
                        && let Some(phi) = inst.phi.as_deref_mut()
                    {
                        for arg in phi.iter_mut() {
                            if arg.pred == header_label {
                                arg.pred = pre_label.clone();
                            }
                        }
                    }
                }
                remove_unreachable_blocks(func);
                apply_vreg_subst(func, &cur_phi_vals);
                rep.loops_unrolled += 1;
                rep.strategies.push("unroll-by-grade".to_owned());
                return true;
            }
        }

        // Otherwise, check `unroll-twice` for small pure arithmetic loops without memory/calls!
        // Leave memory loops to the vectorizer.
        let body_size = func.blocks[h].insts.len() + func.blocks[body].insts.len() + 2;
        let already_unrolled = header_label.contains("_u2") || body_label.contains("_u2");
        let is_pure_arith = !already_unrolled
            && body_size <= UNROLL_TWICE_MAX_INSTS
            && func.blocks[body].insts.iter().all(|i| {
                crate::ops::is_pure_op(i.op) && !matches!(i.op, Opcode::Call | Opcode::CallIndirect)
            });
        if is_pure_arith {
            to_lcssa(func, &lp.block_set, &header_label, exit_bi);

            let mut used: DetHashSet<String> = func.blocks.iter().map(|b| b.label.clone()).collect();
            let mut mk_lbl = |base: &str| -> String {
                let mut cand = format!("{base}_u2");
                let mut k = 1usize;
                while !used.insert(cand.clone()) {
                    cand = format!("{base}_u2_{k}");
                    k += 1;
                }
                cand
            };
            let h2_lbl = mk_lbl(&header_label);
            let b2_lbl = mk_lbl(&body_label);

            let mut phi_specs: Vec<(u32, Value)> = Vec::new();
            for phi in &func.blocks[h].insts[..phi_count] {
                if let Value::VReg(dst) = phi.dst {
                    let latch_v = phi
                        .phi_args()
                        .iter()
                        .find(|a| a.pred == body_label)
                        .map(|a| a.value)
                        .unwrap_or(Value::Imm(0));
                    phi_specs.push((dst, latch_v));
                }
            }

            // Build copy of header (`h2`) testing the latch values after iteration 1,
            // and copy of body (`b2`) operating on those latch values.
            let mut map1: DetHashMap<u32, Value> = det_map();
            for &(phi_id, latch_v) in &phi_specs {
                map1.insert(phi_id, latch_v);
            }
            let remap_v = |v: Value, m: &DetHashMap<u32, Value>| -> Value {
                if let Value::VReg(id) = v {
                    m.get(&id).copied().unwrap_or(v)
                } else {
                    v
                }
            };

            let mut h2 = Block::new(h2_lbl.clone());
            h2.cold = func.blocks[h].cold;
            h2.hot = func.blocks[h].hot;
            h2.term = func.blocks[h].term.clone();
            for_each_term_use_mut(&mut h2.term, |v| *v = remap_v(*v, &map1));
            h2.term.then_label = b2_lbl.clone();
            h2.term.else_label = exit_label.clone();

            let mut next_reg = max_vreg(func) + 1;
            let mut map2 = map1.clone();
            let mut b2 = Block::new(b2_lbl.clone());
            b2.cold = func.blocks[body].cold;
            b2.hot = func.blocks[body].hot;
            for tmpl in &func.blocks[body].insts {
                let mut cloned = tmpl.clone();
                for_each_use_mut(&mut cloned, |v| *v = remap_v(*v, &map2));
                if let Value::VReg(old_dst) = cloned.dst {
                    let fresh = Value::VReg(next_reg);
                    next_reg += 1;
                    cloned.dst = fresh;
                    map2.insert(old_dst, fresh);
                }
                b2.insts.push(cloned);
            }
            b2.term = Term::branch(header_label.clone());

            // Wire `body -> h2`, and update header phis to take values from `b2` instead of `body`.
            func.blocks[body].term = Term::branch(h2_lbl.clone());
            for (pi, &(_, orig_latch)) in phi_specs.iter().enumerate() {
                let new_latch = remap_v(orig_latch, &map2);
                for arg in func.blocks[h].insts[pi].phi_args_mut() {
                    if arg.pred == body_label {
                        arg.pred = b2_lbl.clone();
                        arg.value = new_latch;
                    }
                }
            }

            // Update LCSSA phis in `exit_bi` to accept incoming values from `h2` as well as `h`!
            for inst in &mut func.blocks[exit_bi].insts {
                if inst.op != Opcode::Phi {
                    break;
                }
                let h_val = inst
                    .phi_args()
                    .iter()
                    .find(|a| a.pred == header_label)
                    .map(|a| a.value);
                if let Some(hv) = h_val {
                    inst.phi_args_mut().push(PhiArg {
                        pred: h2_lbl.clone(),
                        value: remap_v(hv, &map1),
                    });
                }
            }

            func.blocks.push(h2);
            func.blocks.push(b2);
            rep.loops_unrolled += 1;
            rep.strategies.push("unroll-twice".to_owned());
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Loop Vectorization & Minotaur-Style BDD-Verified SIMD Synthesis
// ---------------------------------------------------------------------------

/// Number of 64-bit vector lanes for `(target, cpu)`.
/// Returns 4 for x86-64 AVX2, 2 for SSE2/NEON/Wasm SIMD128, 1 for RVV (VLA), 0 if none.
pub fn vector_lanes(target: Target, cpu: Features) -> usize {
    match target {
        Target::X86_64 => {
            if cpu.contains(Features::AVX2) {
                4
            } else {
                2
            }
        }
        Target::AArch64 | Target::Wasm32 | Target::Wasm64 => 2,
        Target::RiscV64 => {
            if cpu.contains(Features::V) {
                1
            } else {
                0
            }
        }
        Target::Bpf => 0,
    }
}

/// Decoded step of an `Opcode::Vector` lane program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneStep {
    pub op: String,
    pub dst: String,
    pub lhs: String,
    pub rhs: String,
}

/// Decodes a vector program target string with optional strides (e.g.
/// `"copy:"`, `"fill:"`, `"copy"`, `"fill"`, `"reduce-add:x"`,
/// `"reduce-add@2:x"`, `"fold-fadd:fmul x y"`, `"map:fmul x c; fadd t0 c1"`).
pub fn decode_strided_vector_program(
    prog: &str,
) -> Result<(&str, Vec<LaneStep>, [u64; 2]), String> {
    if prog.is_empty() {
        return Err("empty vector program".into());
    }
    if matches!(prog, "fill" | "copy") {
        return Ok((prog, Vec::new(), [1, 1]));
    }
    let (raw_kind, body) = prog
        .split_once(':')
        .ok_or_else(|| format!("malformed vector program {prog:?}"))?;
    let mut strides = [1u64, 1u64];
    let kind = if let Some((k, s_part)) = raw_kind.split_once('@') {
        let mut sp = s_part.split(',');
        if let Some(s0) = sp.next()
            && !s0.is_empty()
        {
            strides[0] = s0
                .parse::<u64>()
                .map_err(|_| format!("bad vector stride {s0:?}"))?;
            if strides[0] == 0 {
                return Err("zero vector stride".into());
            }
        }
        if let Some(s1) = sp.next()
            && !s1.is_empty()
        {
            strides[1] = s1
                .parse::<u64>()
                .map_err(|_| format!("bad vector stride {s1:?}"))?;
            if strides[1] == 0 {
                return Err("zero vector stride".into());
            }
        }
        k
    } else {
        raw_kind
    };

    let mut steps = Vec::new();
    for raw in body.split(';') {
        let s = raw.trim();
        if s.is_empty() || s == "x" {
            continue;
        }
        let parts: Vec<&str> = s.split_whitespace().collect();
        match parts.as_slice() {
            [op, a] => steps.push(LaneStep {
                op: (*op).to_owned(),
                dst: format!("t{}", steps.len()),
                lhs: (*a).to_owned(),
                rhs: String::new(),
            }),
            [op, a, b] => steps.push(LaneStep {
                op: (*op).to_owned(),
                dst: format!("t{}", steps.len()),
                lhs: (*a).to_owned(),
                rhs: (*b).to_owned(),
            }),
            _ => return Err(format!("malformed vector lane step {s:?}")),
        }
    }
    Ok((kind, steps, strides))
}

/// Decodes a vector program target string (preserving the existing public API).
pub fn decode_vector_program(prog: &str) -> Result<(&str, Vec<LaneStep>), String> {
    let (kind, steps, _) = decode_strided_vector_program(prog)?;
    Ok((kind, steps))
}

/// Checks whether two array base addresses are provably non-aliasing (distinct
/// fresh `Opcode::Alloc` sites inside `func`, or identical base for in-place map).
fn bases_disjoint_or_same(func: &Function, dst: Value, src: Value, allow_same: bool) -> bool {
    if dst == src {
        return allow_same;
    }
    let origin_alloc = |v: Value| -> Option<u32> {
        let mut cur = v;
        for _ in 0..8 {
            let Value::VReg(id) = cur else { return None };
            let mut found = None;
            'scan: for b in &func.blocks {
                for inst in &b.insts {
                    if inst.dst == Value::VReg(id) {
                        found = Some(inst);
                        break 'scan;
                    }
                }
            }
            let inst = found?;
            match inst.op {
                Opcode::Alloc => return Some(id),
                Opcode::Mov => cur = inst.a,
                Opcode::Add if inst.b == Value::Imm(8) || inst.b.is_imm() => cur = inst.a,
                _ => return None,
            }
        }
        None
    };
    matches!((origin_alloc(dst), origin_alloc(src)), (Some(a), Some(b)) if a != b)
}

fn lane_op_name(op: Opcode) -> Option<&'static str> {
    Some(match op {
        Opcode::Add => "add",
        Opcode::Sub => "sub",
        Opcode::Mul => "mul",
        Opcode::And => "and",
        Opcode::Or => "or",
        Opcode::Xor => "xor",
        Opcode::Shl => "shl",
        Opcode::Sar => "sar",
        Opcode::FAdd => "fadd",
        Opcode::FSub => "fsub",
        Opcode::FMul => "fmul",
        Opcode::FDiv => "fdiv",
        Opcode::FSqrt => "fsqrt",
        _ => return None,
    })
}

fn is_float_lane_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FSqrt
    )
}

/// Builds a `hi_bv::Expr` for a scalar integer expression tree rooted at `val`,
/// mapping lane inputs (`x` -> var 0, `y` -> var 1, `c` -> var 2, `c1..` -> var 3..).
fn build_scalar_bv(
    val: Value,
    defs: &DetHashMap<u32, &Inst>,
    input_vars: &DetHashMap<Value, u32>,
    depth: usize,
) -> Option<hi_bv::Expr> {
    if depth > 6 {
        return None;
    }
    if let Some(&vid) = input_vars.get(&val) {
        return Some(hi_bv::Expr::var(vid));
    }
    if let Value::Imm(c) = val {
        return Some(hi_bv::Expr::const_val(c));
    }
    let Value::VReg(id) = val else { return None };
    let inst = defs.get(&id)?;
    let a = build_scalar_bv(inst.a, defs, input_vars, depth + 1)?;
    match inst.op {
        Opcode::Shl => Some(hi_bv::Expr::shl(a, inst.b.as_imm()? & 63)),
        Opcode::Sar => Some(hi_bv::Expr::sar(a, inst.b.as_imm()? & 63)),
        Opcode::Add => Some(hi_bv::Expr::add(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        Opcode::Sub => Some(hi_bv::Expr::sub(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        Opcode::Mul => Some(hi_bv::Expr::mul(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        Opcode::And => Some(hi_bv::Expr::and(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        Opcode::Or => Some(hi_bv::Expr::or(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        Opcode::Xor => Some(hi_bv::Expr::xor(a, build_scalar_bv(inst.b, defs, input_vars, depth + 1)?)),
        _ => None,
    }
}

/// Evaluates a decoded lane program into a `hi_bv::Expr` over the same input variable numbering
/// so we can BDD-verify `lane_program ≡ scalar_body` non-tautologically!
fn build_lane_program_bv(steps: &[LaneStep], inv_c_var: Option<u32>) -> Option<hi_bv::Expr> {
    let mut env: DetHashMap<String, hi_bv::Expr> = det_map();
    env.insert("x".into(), hi_bv::Expr::var(0));
    env.insert("y".into(), hi_bv::Expr::var(1));
    if let Some(cv) = inv_c_var {
        env.insert("c".into(), hi_bv::Expr::var(cv));
    }
    for i in 1..=8u32 {
        env.insert(format!("c{i}"), hi_bv::Expr::var(2 + i));
    }
    let resolve = |tok: &str, env: &DetHashMap<String, hi_bv::Expr>| -> Option<hi_bv::Expr> {
        if let Some(e) = env.get(tok) {
            return Some(e.clone());
        }
        tok.parse::<u64>().ok().map(hi_bv::Expr::const_val)
    };
    let mut last = hi_bv::Expr::var(0);
    for st in steps {
        let a = resolve(&st.lhs, &env)?;
        let e = match st.op.as_str() {
            "shl" => hi_bv::Expr::shl(a, st.rhs.parse::<u64>().ok()? & 63),
            "sar" => hi_bv::Expr::sar(a, st.rhs.parse::<u64>().ok()? & 63),
            "add" => hi_bv::Expr::add(a, resolve(&st.rhs, &env)?),
            "sub" => hi_bv::Expr::sub(a, resolve(&st.rhs, &env)?),
            "mul" => hi_bv::Expr::mul(a, resolve(&st.rhs, &env)?),
            "and" => hi_bv::Expr::and(a, resolve(&st.rhs, &env)?),
            "or" => hi_bv::Expr::or(a, resolve(&st.rhs, &env)?),
            "xor" => hi_bv::Expr::xor(a, resolve(&st.rhs, &env)?),
            _ => return None,
        };
        env.insert(st.dst.clone(), e.clone());
        last = e;
    }
    Some(last)
}

/// Checks whether a load `load base, idx` accesses `base[stride * iv]` for constant `stride >= 1`.
fn match_strided_load(inst: &Inst, iv: Value, defs: &DetHashMap<u32, &Inst>) -> Option<(Value, u64)> {
    if inst.op != Opcode::Load {
        return None;
    }
    if inst.b == iv {
        return Some((inst.a, 1));
    }
    if let Value::VReg(idx_id) = inst.b
        && let Some(idx_def) = defs.get(&idx_id)
    {
        if idx_def.op == Opcode::Mul {
            if idx_def.a == iv
                && let Value::Imm(s) = idx_def.b
                && (1..=16).contains(&s)
            {
                return Some((inst.a, s));
            }
            if idx_def.b == iv
                && let Value::Imm(s) = idx_def.a
                && (1..=16).contains(&s)
            {
                return Some((inst.a, s));
            }
        } else if idx_def.op == Opcode::Shl
            && idx_def.a == iv
            && let Value::Imm(sh) = idx_def.b
            && sh <= 4
        {
            return Some((inst.a, 1u64 << sh));
        }
    }
    None
}

struct LaneExprPlan {
    body_prog: String,
    src_b: Value,
    src_c: Value,
    extra_args: SmallVec<[Value; 4]>,
    strides: [u64; 2],
    synthesized: bool,
}

/// Extracts a lane program (up to 4 steps, integer or float, with optional second source
/// `y` and up to 8 loop-invariant broadcasts `c`, `c1..c7`) for `root_val` inside `body_insts`.
/// For pure integer lane expressions, BDD-verifies `lane_bv ≡ scalar_bv` via `hi_bv::prove_equal`!
fn build_lane_plan(
    root_val: Value,
    loads: &[(Value, Value, u64)], // (load_dst, base_arr, stride)
    body_insts: &[Inst],
    loop_defs: &DetHashSet<u32>,
    target: Target,
) -> Option<LaneExprPlan> {
    let mut defs: DetHashMap<u32, &Inst> = det_map();
    for inst in body_insts {
        if let Value::VReg(id) = inst.dst {
            defs.insert(id, inst);
        }
    }

    if loads.is_empty() || loads.len() > 2 {
        return None;
    }
    let (x_dst, src_b, stride_x) = loads[0];
    let (y_dst, src_y, stride_y) = if loads.len() == 2 {
        (Some(loads[1].0), Some(loads[1].1), loads[1].2)
    } else {
        (None, None, 1)
    };

    if root_val == x_dst {
        return Some(LaneExprPlan {
            body_prog: "x".to_owned(),
            src_b,
            src_c: src_y.unwrap_or(Value::None),
            extra_args: SmallVec::new(),
            strides: [stride_x, stride_y],
            synthesized: false,
        });
    }

    // Collect DAG of instructions computing `root_val` in postorder.
    let mut ordered: Vec<&Inst> = Vec::new();
    let mut visited = det_set();
    fn collect_dag<'a>(
        v: Value,
        x_dst: Value,
        y_dst: Option<Value>,
        defs: &DetHashMap<u32, &'a Inst>,
        loop_defs: &DetHashSet<u32>,
        visited: &mut DetHashSet<u32>,
        ordered: &mut Vec<&'a Inst>,
    ) -> bool {
        if v == x_dst || Some(v) == y_dst || v.is_imm() {
            return true;
        }
        let Value::VReg(id) = v else { return false };
        if !loop_defs.contains(&id) {
            return true; // loop-invariant register
        }
        if !visited.insert(id) {
            return true;
        }
        let Some(&inst) = defs.get(&id) else {
            return false;
        };
        if lane_op_name(inst.op).is_none() {
            return false;
        }
        if !collect_dag(inst.a, x_dst, y_dst, defs, loop_defs, visited, ordered) {
            return false;
        }
        if inst.op != Opcode::FSqrt
            && !collect_dag(inst.b, x_dst, y_dst, defs, loop_defs, visited, ordered)
        {
            return false;
        }
        ordered.push(inst);
        true
    }
    if !collect_dag(root_val, x_dst, y_dst, &defs, loop_defs, &mut visited, &mut ordered) {
        return None;
    }
    if ordered.is_empty() || ordered.len() > 4 {
        return None;
    }

    let mut has_float = false;
    for inst in &ordered {
        if inst.op == Opcode::Sar && target == Target::X86_64 {
            return None; // SSE2 lacks 64-bit arithmetic right shift
        }
        if matches!(inst.op, Opcode::Shl | Opcode::Sar) && !inst.b.is_imm() {
            return None;
        }
        if is_float_lane_op(inst.op) {
            has_float = true;
        }
    }

    // Assign operand names: x, y, c (if no second source), c1..c7, t0..t3.
    let mut val_name: DetHashMap<Value, String> = det_map();
    let mut input_vars: DetHashMap<Value, u32> = det_map();
    val_name.insert(x_dst, "x".into());
    input_vars.insert(x_dst, 0);
    if let Some(yd) = y_dst {
        val_name.insert(yd, "y".into());
        input_vars.insert(yd, 1);
    }

    let mut src_c = src_y.unwrap_or(Value::None);
    let mut extra_args: SmallVec<[Value; 4]> = SmallVec::new();
    let mut inv_c_var: Option<u32> = None;

    let mut steps_text: Vec<String> = Vec::with_capacity(ordered.len());
    let mut decoded_steps: Vec<LaneStep> = Vec::with_capacity(ordered.len());
    for (si, inst) in ordered.iter().enumerate() {
        let op_name = lane_op_name(inst.op)?;
        let lhs = if let Some(n) = val_name.get(&inst.a) {
            n.clone()
        } else if src_c.is_none() {
            src_c = inst.a;
            val_name.insert(inst.a, "c".into());
            input_vars.insert(inst.a, 2);
            inv_c_var = Some(2);
            "c".into()
        } else if extra_args.len() < 7 {
            let idx = extra_args.len() + 1;
            extra_args.push(inst.a);
            let name = format!("c{idx}");
            val_name.insert(inst.a, name.clone());
            input_vars.insert(inst.a, 2 + idx as u32);
            name
        } else {
            return None;
        };
        let dst_name = format!("t{si}");
        if inst.op == Opcode::FSqrt {
            steps_text.push(format!("{op_name} {lhs}"));
            decoded_steps.push(LaneStep {
                op: op_name.to_owned(),
                dst: dst_name.clone(),
                lhs,
                rhs: String::new(),
            });
        } else {
            let rhs = if matches!(inst.op, Opcode::Shl | Opcode::Sar) {
                format!("{}", inst.b.as_imm()? & 63)
            } else if let Some(n) = val_name.get(&inst.b) {
                n.clone()
            } else if src_c.is_none() {
                src_c = inst.b;
                val_name.insert(inst.b, "c".into());
                input_vars.insert(inst.b, 2);
                inv_c_var = Some(2);
                "c".into()
            } else if extra_args.len() < 7 {
                let idx = extra_args.len() + 1;
                extra_args.push(inst.b);
                let name = format!("c{idx}");
                val_name.insert(inst.b, name.clone());
                input_vars.insert(inst.b, 2 + idx as u32);
                name
            } else {
                return None;
            };
            steps_text.push(format!("{op_name} {lhs} {rhs}"));
            decoded_steps.push(LaneStep {
                op: op_name.to_owned(),
                dst: dst_name.clone(),
                lhs,
                rhs,
            });
        }
        val_name.insert(inst.dst, dst_name);
    }

    // For pure integer lane programs, run genuine non-tautological BDD equivalence proof
    // between the scalar body expression and the independently decoded lane program!
    if !has_float {
        let scalar_bv = build_scalar_bv(root_val, &defs, &input_vars, 0)?;
        let lane_bv = build_lane_program_bv(&decoded_steps, inv_c_var)?;
        if !hi_bv::prove_equal(&scalar_bv, &lane_bv, hi_bv::CLAIM_LIMIT) {
            return None;
        }
    }

    Some(LaneExprPlan {
        body_prog: steps_text.join("; "),
        src_b,
        src_c,
        extra_args,
        strides: [stride_x, stride_y],
        synthesized: !has_float,
    })
}

fn format_stride_suffix(strides: [u64; 2]) -> String {
    match strides {
        [1, 1] => String::new(),
        [s0, 1] => format!("@{s0}"),
        [s0, s1] => format!("@{s0},{s1}"),
    }
}

/// Vectorizes canonical counted array loops in `func`:
/// - Integer reductions (`reduce-add`, `reduce-xor`, `reduce-or`, `reduce-and`)
/// - Ordered binary64 float folds (`fold-fadd`, `fold-fsub`, `fold-fmul`)
/// - Elementwise `map:` (integer & float, 1..2 sources, multi-op, strided, in-place or distinct-alloc)
/// - `fill:` and alias-checked `copy:` (using `"fill:"`/`"copy:"` matching `hi-vg::forward_vector`)
/// - RVV VLA (`lanes == 1`, processes full `max(limit, 0)` elements)
pub fn vectorize_loops(
    func: &mut Function,
    target: Target,
    lanes: usize,
    rep: &mut Report,
) -> bool {
    if lanes == 0 || func.blocks.is_empty() {
        return false;
    }
    let cfg = CfgInfo::analyze(func);
    if cfg.loops.is_empty() {
        return false;
    }

    for lp in &cfg.loops {
        if lp.blocks.len() != 2 || lp.latches.len() != 1 {
            continue;
        }
        let h = lp.header;
        let body = lp.latches[0];
        if h == body {
            continue;
        }
        if func.blocks[body].term.kind != TermKind::Branch
            || func.blocks[body].term.then_label != func.blocks[h].label
        {
            continue;
        }
        let outside_preds: Vec<usize> = cfg.pred[h]
            .iter()
            .copied()
            .filter(|p| !lp.block_set.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];
        if func.blocks[pre].term.kind != TermKind::Branch {
            continue;
        }

        let term = &func.blocks[h].term;
        if term.kind != TermKind::If {
            continue;
        }
        let (iv_val, limit_val) = if term.cmp == Cond::Lt
            && term.then_label == func.blocks[body].label
        {
            (term.a, term.b)
        } else if term.cmp == Cond::Le && term.else_label == func.blocks[body].label {
            (term.b, term.a)
        } else {
            continue;
        };
        let Value::VReg(iv_id) = iv_val else { continue };

        let pre_label = func.blocks[pre].label.clone();
        let body_label = func.blocks[body].label.clone();

        if func.blocks[h].insts.iter().any(|i| i.op != Opcode::Phi) {
            continue;
        }

        let mut iv_phi_idx: Option<usize> = None;
        let mut iv_next_val = Value::None;
        let mut other_phis: Vec<(usize, u32, Value, Value)> = Vec::new();
        for (pi, phi) in func.blocks[h].insts.iter().enumerate() {
            let Value::VReg(dst) = phi.dst else { continue };
            let mut init_v = Value::None;
            let mut latch_v = Value::None;
            for arg in phi.phi_args() {
                if arg.pred == pre_label {
                    init_v = arg.value;
                } else if arg.pred == body_label {
                    latch_v = arg.value;
                }
            }
            if dst == iv_id {
                if init_v != Value::Imm(0) {
                    break;
                }
                if let Some(inc) = func.blocks[body].insts.iter().find(|i| i.dst == latch_v)
                    && matches!(inc.op, Opcode::Add | Opcode::AddChecked)
                    && ((inc.a == iv_val && inc.b == Value::Imm(1))
                        || (inc.b == iv_val && inc.a == Value::Imm(1)))
                {
                    iv_phi_idx = Some(pi);
                    iv_next_val = latch_v;
                }
            } else {
                other_phis.push((pi, dst, init_v, latch_v));
            }
        }
        let Some(iv_pi) = iv_phi_idx else { continue };

        let mut loop_defs = det_set();
        for inst in &func.blocks[h].insts {
            if let Value::VReg(id) = inst.dst {
                loop_defs.insert(id);
            }
        }
        for inst in &func.blocks[body].insts {
            if let Value::VReg(id) = inst.dst {
                loop_defs.insert(id);
            }
        }
        if let Value::VReg(lid) = limit_val
            && loop_defs.contains(&lid)
        {
            continue;
        }

        let emit_vec_count = |func: &mut Function, pre: usize, limit_val: Value, lanes: usize, next_reg: &mut u32| -> Value {
            let mut fresh = || {
                let r = Value::VReg(*next_reg);
                *next_reg += 1;
                r
            };
            let pos_n = fresh();
            func.blocks[pre].insts.push(Inst {
                op: Opcode::Select,
                cmp: Cond::Gt,
                dst: pos_n,
                a: limit_val,
                b: Value::Imm(0),
                c: limit_val,
                d: Value::Imm(0),
                ..Inst::default()
            });
            if lanes > 1 {
                let vn = fresh();
                let mask = !(lanes as u64 - 1);
                func.blocks[pre]
                    .insts
                    .push(Inst::new(Opcode::And, vn, pos_n, Value::Imm(mask)));
                vn
            } else {
                pos_n
            }
        };

        // Pattern 1: Integer reduction OR ordered float fold (1 accumulator phi, no stores).
        if other_phis.len() == 1 {
            let (acc_pi, acc_id, acc_init, acc_latch) = other_phis[0];
            let acc_val = Value::VReg(acc_id);
            if let Some(plan) = match_reduction_or_fold(
                &func.blocks[body].insts,
                iv_val,
                iv_next_val,
                acc_val,
                acc_latch,
                &loop_defs,
                target,
            ) {
                let mut next_reg = max_vreg(func) + 1;
                let vec_n = emit_vec_count(func, pre, limit_val, lanes, &mut next_reg);
                let partial = Value::VReg(next_reg);
                next_reg += 1;

                let (init_operand, new_acc_init) = if plan.is_ordered_fold {
                    // Ordered float fold starts from `acc_init` in `inst.a` and returns final acc directly!
                    (acc_init, partial)
                } else {
                    let comb = if acc_init == Value::Imm(plan.identity) {
                        partial
                    } else {
                        let c = Value::VReg(next_reg);
                        next_reg += 1;
                        c
                    };
                    (Value::None, comb)
                };

                func.blocks[pre].insts.push(Inst {
                    op: Opcode::Vector,
                    dst: partial,
                    a: init_operand,
                    b: plan.src_array,
                    c: plan.inv_c,
                    d: vec_n,
                    target: plan.program,
                    args: plan.extra_args,
                    ..Inst::default()
                });
                if !plan.is_ordered_fold && new_acc_init != partial {
                    func.blocks[pre].insts.push(Inst::new(
                        plan.reduce_op,
                        new_acc_init,
                        acc_init,
                        partial,
                    ));
                }

                for arg in func.blocks[h].insts[iv_pi].phi_args_mut() {
                    if arg.pred == pre_label {
                        arg.value = vec_n;
                    }
                }
                for arg in func.blocks[h].insts[acc_pi].phi_args_mut() {
                    if arg.pred == pre_label {
                        arg.value = new_acc_init;
                    }
                }
                let _ = next_reg;
                rep.loops_vectorized += 1;
                if plan.synthesized {
                    rep.simd_synthesized += 1;
                }
                return true;
            }
        }

        // Pattern 2: Fill, Copy, or Elementwise Map (0 extra phis, single store `store d, iv, val`).
        if other_phis.is_empty()
            && let Some(store_plan) = match_store_loop(
                func,
                &func.blocks[body].insts,
                iv_val,
                iv_next_val,
                &loop_defs,
                target,
            )
        {
            let mut next_reg = max_vreg(func) + 1;
            let vec_n = emit_vec_count(func, pre, limit_val, lanes, &mut next_reg);
            func.blocks[pre].insts.push(Inst {
                op: Opcode::Vector,
                dst: Value::None,
                a: store_plan.dst_array,
                b: store_plan.src_array,
                c: store_plan.c_operand,
                d: vec_n,
                target: store_plan.program,
                args: store_plan.extra_args,
                ..Inst::default()
            });
            for arg in func.blocks[h].insts[iv_pi].phi_args_mut() {
                if arg.pred == pre_label {
                    arg.value = vec_n;
                }
            }
            rep.loops_vectorized += 1;
            if store_plan.synthesized {
                rep.simd_synthesized += 1;
            }
            return true;
        }
    }

    false
}

struct ReductionPlan {
    program: String,
    src_array: Value,
    inv_c: Value,
    extra_args: SmallVec<[Value; 4]>,
    reduce_op: Opcode,
    identity: u64,
    is_ordered_fold: bool,
    synthesized: bool,
}

fn match_reduction_or_fold(
    insts: &[Inst],
    iv: Value,
    iv_next: Value,
    acc: Value,
    acc_latch: Value,
    loop_defs: &DetHashSet<u32>,
    target: Target,
) -> Option<ReductionPlan> {
    let mut defs: DetHashMap<u32, &Inst> = det_map();
    for inst in insts {
        if let Value::VReg(id) = inst.dst {
            defs.insert(id, inst);
        }
    }

    let mut loads: Vec<(Value, Value, u64)> = Vec::new();
    let mut comb_inst: Option<&Inst> = None;

    for inst in insts {
        if inst.dst == iv_next {
            continue;
        }
        if inst.dst == acc_latch {
            comb_inst = Some(inst);
            continue;
        }
        if let Some((base, stride)) = match_strided_load(inst, iv, &defs) {
            if let Value::VReg(bid) = base
                && loop_defs.contains(&bid)
            {
                return None;
            }
            loads.push((inst.dst, base, stride));
            continue;
        }
        if lane_op_name(inst.op).is_some() {
            continue;
        }
        return None;
    }

    let comb = comb_inst?;
    let (kind, identity, is_ordered_fold, elem) = match comb.op {
        Opcode::Add | Opcode::Xor | Opcode::Or | Opcode::And => {
            let elem = if comb.a == acc {
                comb.b
            } else if comb.b == acc {
                comb.a
            } else {
                return None;
            };
            let (k, id) = match comb.op {
                Opcode::Add => ("reduce-add", 0u64),
                Opcode::Xor => ("reduce-xor", 0u64),
                Opcode::Or => ("reduce-or", 0u64),
                Opcode::And => ("reduce-and", u64::MAX),
                _ => unreachable!(),
            };
            (k, id, false, elem)
        }
        Opcode::FAdd | Opcode::FSub | Opcode::FMul => {
            // Ordered float fold: `acc = fop(acc, elem)` (preserve operand order!).
            let elem = if comb.a == acc {
                comb.b
            } else if matches!(comb.op, Opcode::FAdd | Opcode::FMul) && comb.b == acc {
                comb.a
            } else {
                return None;
            };
            let k = match comb.op {
                Opcode::FAdd => "fold-fadd",
                Opcode::FSub => "fold-fsub",
                Opcode::FMul => "fold-fmul",
                _ => unreachable!(),
            };
            (k, 0u64, true, elem)
        }
        _ => return None,
    };

    let lane = build_lane_plan(elem, &loads, insts, loop_defs, target)?;
    let suffix = format_stride_suffix(lane.strides);
    Some(ReductionPlan {
        program: format!("{kind}{suffix}:{}", lane.body_prog),
        src_array: lane.src_b,
        inv_c: lane.src_c,
        extra_args: lane.extra_args,
        reduce_op: comb.op,
        identity,
        is_ordered_fold,
        synthesized: lane.synthesized,
    })
}

struct StoreLoopPlan {
    program: String,
    dst_array: Value,
    src_array: Value,
    c_operand: Value,
    extra_args: SmallVec<[Value; 4]>,
    synthesized: bool,
}

fn match_store_loop(
    func: &Function,
    insts: &[Inst],
    iv: Value,
    iv_next: Value,
    loop_defs: &DetHashSet<u32>,
    target: Target,
) -> Option<StoreLoopPlan> {
    let mut defs: DetHashMap<u32, &Inst> = det_map();
    for inst in insts {
        if let Value::VReg(id) = inst.dst {
            defs.insert(id, inst);
        }
    }

    let mut store: Option<&Inst> = None;
    let mut loads: Vec<(Value, Value, u64)> = Vec::new();
    for inst in insts {
        if inst.dst == iv_next {
            continue;
        }
        if inst.op == Opcode::Store && inst.b == iv && store.is_none() {
            store = Some(inst);
        } else if let Some((base, stride)) = match_strided_load(inst, iv, &defs) {
            if let Value::VReg(bid) = base
                && loop_defs.contains(&bid)
            {
                return None;
            }
            loads.push((inst.dst, base, stride));
        } else if lane_op_name(inst.op).is_some() {
            continue;
        } else {
            return None;
        }
    }
    let st = store?;
    if let Value::VReg(did) = st.a
        && loop_defs.contains(&did)
    {
        return None;
    }

    // Fill: no loads, loop-invariant fill value (not iv and not defined in loop).
    if loads.is_empty() {
        if st.c == iv {
            return None;
        }
        if let Value::VReg(cid) = st.c
            && loop_defs.contains(&cid)
        {
            return None;
        }
        return Some(StoreLoopPlan {
            program: "fill:".to_owned(),
            dst_array: st.a,
            src_array: Value::None,
            c_operand: st.c,
            extra_args: SmallVec::new(),
            synthesized: false,
        });
    }

    // Alias proof: every source array must be provably disjoint from `st.a`,
    // OR equal to `st.a` with stride 1 (in-place elementwise update `a[k] = f(a[k])`).
    for &(_, src_base, stride) in &loads {
        let allow_same = stride == 1;
        if !bases_disjoint_or_same(func, st.a, src_base, allow_same) {
            return None;
        }
    }

    // Copy: single load `x = load src, iv` stored directly to `dst[iv]` (disjoint bases).
    if loads.len() == 1 && loads[0].2 == 1 && st.c == loads[0].0 {
        if !bases_disjoint_or_same(func, st.a, loads[0].1, false) {
            return None;
        }
        return Some(StoreLoopPlan {
            program: "copy:".to_owned(),
            dst_array: st.a,
            src_array: loads[0].1,
            c_operand: Value::None,
            extra_args: SmallVec::new(),
            synthesized: false,
        });
    }

    // Elementwise `map:`!
    let lane = build_lane_plan(st.c, &loads, insts, loop_defs, target)?;
    let suffix = format_stride_suffix(lane.strides);
    Some(StoreLoopPlan {
        program: format!("map{suffix}:{}", lane.body_prog),
        dst_array: st.a,
        src_array: lane.src_b,
        c_operand: lane.src_c,
        extra_args: lane.extra_args,
        synthesized: lane.synthesized,
    })
}
