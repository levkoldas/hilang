//! Translation-validation proof extensions:
//! - Strip-mining & vector reference expansion (`strip_mine`, `expand_vectors`, `vector_proof`)
//! - Call expansion for inlining VG proofs (`expand_calls`, `prove_inlining`)
//! - Symbolic BV equivalence for acyclic pure integer functions (`symbolic_outcome`, `symbolic_prove`)
//! - Witness-guided simulation (`witness_prove`, `check_witness_simulation`)

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};

use crate::cfg::CfgInfo;
use crate::effects::CallSummaries;
use crate::loops::decode_strided_vector_program;
use crate::ops::{for_each_term_use_mut, for_each_use_mut, max_vreg};
use crate::text::format_function;
use crate::types::{
    Block, Cond, Function, Inst, OVERFLOW_EXIT_CODE, Opcode, PhiArg, REL_WITNESS, RuleClaim, Term,
    TermKind, Value,
};
use crate::validate::prove_value_graph;

const SIGN_BIT: u64 = 1u64 << 63;

// ---------------------------------------------------------------------------
// Vector Reference Expansion & Strip-Mining (`stripmine`)
// ---------------------------------------------------------------------------

fn lane_str_to_op(s: &str) -> Option<Opcode> {
    Some(match s {
        "add" => Opcode::Add,
        "sub" => Opcode::Sub,
        "mul" => Opcode::Mul,
        "and" => Opcode::And,
        "or" => Opcode::Or,
        "xor" => Opcode::Xor,
        "shl" => Opcode::Shl,
        "sar" => Opcode::Sar,
        "fadd" => Opcode::FAdd,
        "fsub" => Opcode::FSub,
        "fmul" => Opcode::FMul,
        "fdiv" => Opcode::FDiv,
        "fsqrt" => Opcode::FSqrt,
        _ => return None,
    })
}

fn reduction_info(kind: &str) -> Option<(Opcode, u64)> {
    Some(match kind {
        "reduce-add" => (Opcode::Add, 0),
        "reduce-xor" => (Opcode::Xor, 0),
        "reduce-or" => (Opcode::Or, 0),
        "reduce-and" => (Opcode::And, u64::MAX),
        _ => return None,
    })
}

fn fold_op(kind: &str) -> Option<Opcode> {
    Some(match kind {
        "fold-fadd" => Opcode::FAdd,
        "fold-fsub" => Opcode::FSub,
        "fold-fmul" => Opcode::FMul,
        _ => return None,
    })
}

/// Replaces every `Opcode::Vector` in `func` with its scalar reference loop
/// (`j = 0; while j <u count { lane(j); j += 1 }`).
pub fn expand_vectors(func: &Function) -> Option<Function> {
    let mut out = func.clone();
    let mut used: DetHashSet<String> = out.blocks.iter().map(|b| b.label.clone()).collect();
    let mut mk_lbl = |base: &str| -> String {
        let mut cand = base.to_owned();
        let mut k = 1usize;
        while !used.insert(cand.clone()) {
            cand = format!("{base}_{k}");
            k += 1;
        }
        cand
    };
    let mut next_reg = max_vreg(&out) + 1;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };

    let mut bi = 0usize;
    while bi < out.blocks.len() {
        let Some(at) = out.blocks[bi]
            .insts
            .iter()
            .position(|i| i.op == Opcode::Vector)
        else {
            bi += 1;
            continue;
        };

        let vec = out.blocks[bi].insts[at].clone();
        let (kind, steps, strides) = decode_strided_vector_program(&vec.target).ok()?;
        let red = reduction_info(kind);
        let fd = fold_op(kind);

        let orig_label = out.blocks[bi].label.clone();
        let head_lbl = mk_lbl(&format!("{orig_label}/vector"));
        let lane_lbl = mk_lbl(&format!("{orig_label}/lane"));
        let rest_lbl = mk_lbl(&format!("{orig_label}/rest"));
        let cold = out.blocks[bi].cold;
        let hot = out.blocks[bi].hot;

        let tail_insts: Vec<Inst> = out.blocks[bi].insts.drain(at + 1..).collect();
        out.blocks[bi].insts.pop(); // drop OpVector
        let orig_term = std::mem::replace(&mut out.blocks[bi].term, Term::branch(head_lbl.clone()));

        let j = fresh();
        let j1 = fresh();
        let xj = fresh();
        let xe = fresh();

        let mut head = Block::new(head_lbl.clone());
        head.cold = cold;
        head.hot = hot;
        head.insts.push(Inst::phi(
            j,
            vec![
                PhiArg {
                    pred: orig_label.clone(),
                    value: Value::Imm(0),
                },
                PhiArg {
                    pred: lane_lbl.clone(),
                    value: j1,
                },
            ],
        ));

        let acc_phi = if let Some((_, ident)) = red {
            let acc_next = fresh();
            head.insts.push(Inst::phi(
                vec.dst,
                vec![
                    PhiArg {
                        pred: orig_label.clone(),
                        value: Value::Imm(ident),
                    },
                    PhiArg {
                        pred: lane_lbl.clone(),
                        value: acc_next,
                    },
                ],
            ));
            Some(acc_next)
        } else if fd.is_some() {
            let acc_next = fresh();
            head.insts.push(Inst::phi(
                vec.dst,
                vec![
                    PhiArg {
                        pred: orig_label.clone(),
                        value: vec.a,
                    },
                    PhiArg {
                        pred: lane_lbl.clone(),
                        value: acc_next,
                    },
                ],
            ));
            Some(acc_next)
        } else {
            None
        };

        // Unsigned `j <u vec.d` encoded as `(j ^ SIGN_BIT) <s (vec.d ^ SIGN_BIT)`
        head.insts
            .push(Inst::new(Opcode::Xor, xj, j, Value::Imm(SIGN_BIT)));
        head.insts
            .push(Inst::new(Opcode::Xor, xe, vec.d, Value::Imm(SIGN_BIT)));
        head.term = Term::if_branch(Cond::Lt, xj, xe, lane_lbl.clone(), rest_lbl.clone());

        let mut lane = Block::new(lane_lbl.clone());
        lane.cold = cold;
        lane.hot = hot;

        let load_elem = |base: Value, stride: u64, lane: &mut Block, fresh: &mut dyn FnMut() -> Value| -> Value {
            let idx = if stride == 1 {
                j
            } else {
                let ix = fresh();
                lane.insts
                    .push(Inst::new(Opcode::Mul, ix, j, Value::Imm(stride)));
                ix
            };
            let v = fresh();
            lane.insts.push(Inst::new(Opcode::Load, v, base, idx));
            v
        };

        let lane_val = if kind == "fill" {
            vec.c
        } else if steps.is_empty() {
            load_elem(vec.b, strides[0], &mut lane, &mut fresh)
        } else {
            let mut vals: DetHashMap<String, Value> = det_map();
            let xv = load_elem(vec.b, strides[0], &mut lane, &mut fresh);
            vals.insert("x".into(), xv);
            let reads_y = steps.iter().any(|s| s.lhs == "y" || s.rhs == "y");
            if reads_y {
                let yv = load_elem(vec.c, strides[1], &mut lane, &mut fresh);
                vals.insert("y".into(), yv);
            } else {
                vals.insert("y".into(), vec.c);
                vals.insert("c".into(), vec.c);
            }
            for (i, &arg) in vec.args.iter().enumerate() {
                vals.insert(format!("c{}", i + 1), arg);
            }
            let mut last = xv;
            for step in &steps {
                let op = lane_str_to_op(&step.op)?;
                let resolve = |tok: &str, vals: &DetHashMap<String, Value>| -> Option<Value> {
                    if let Some(&v) = vals.get(tok) {
                        Some(v)
                    } else {
                        tok.parse::<u64>().ok().map(Value::Imm)
                    }
                };
                let va = resolve(&step.lhs, &vals)?;
                let vb = if step.rhs.is_empty() {
                    Value::None
                } else {
                    resolve(&step.rhs, &vals)?
                };
                let d = fresh();
                lane.insts.push(Inst::new(op, d, va, vb));
                vals.insert(step.dst.clone(), d);
                last = d;
            }
            last
        };

        if let Some((rop, _)) = red {
            let acc_next = acc_phi.unwrap();
            lane.insts
                .push(Inst::new(rop, acc_next, vec.dst, lane_val));
        } else if let Some(fop) = fd {
            let acc_next = acc_phi.unwrap();
            lane.insts
                .push(Inst::new(fop, acc_next, vec.dst, lane_val));
        } else {
            let mut st = Inst::new(Opcode::Store, Value::None, vec.a, j);
            st.c = lane_val;
            lane.insts.push(st);
        }

        lane.insts
            .push(Inst::new(Opcode::Add, j1, j, Value::Imm(1)));
        lane.term = Term::branch(head_lbl.clone());

        let mut rest = Block::new(rest_lbl.clone());
        rest.cold = cold;
        rest.hot = hot;
        rest.insts = tail_insts;
        rest.term = orig_term;

        // Patch phi preds referencing `orig_label` in successors of `orig_term` -> `rest_lbl`.
        for b in &mut out.blocks {
            for inst in &mut b.insts {
                if inst.op == Opcode::Phi
                    && let Some(phi) = inst.phi.as_deref_mut()
                {
                    for arg in phi.iter_mut() {
                        if arg.pred == orig_label {
                            arg.pred = rest_lbl.clone();
                        }
                    }
                }
            }
        }

        out.blocks.insert(bi + 1, head);
        out.blocks.insert(bi + 2, lane);
        out.blocks.insert(bi + 3, rest);
        bi += 3;
    }

    Some(out)
}

/// Strip-mines the vectorized loop in `before` using the vector element count `vec.d`
/// computed in `after`'s preheader, turning `while c: F` into `while (k <u e) && c: F; while c: F`.
pub fn strip_mine(before: &Function, after: &Function) -> Option<Function> {
    // Locate the newly inserted `Opcode::Vector` in `after`.
    let mut vec_pre_lbl: Option<String> = None;
    let mut vec_bound_insts: Vec<Inst> = Vec::new();
    let mut vec_bound_val = Value::None;

    let before_vec_count: usize = before
        .blocks
        .iter()
        .map(|b| b.insts.iter().filter(|i| i.op == Opcode::Vector).count())
        .sum();
    let after_vec_count: usize = after
        .blocks
        .iter()
        .map(|b| b.insts.iter().filter(|i| i.op == Opcode::Vector).count())
        .sum();
    if after_vec_count != before_vec_count + 1 {
        return None;
    }

    for ab in &after.blocks {
        let Some(bb) = before.blocks.iter().find(|b| b.label == ab.label) else {
            continue;
        };
        if let Some(rel_pos) = ab.insts[bb.insts.len()..]
            .iter()
            .position(|i| i.op == Opcode::Vector)
        {
            let pos = bb.insts.len() + rel_pos;
            vec_pre_lbl = Some(ab.label.clone());
            // Bound computation instructions are the newly appended instructions before `pos`.
            vec_bound_insts = ab.insts[bb.insts.len()..pos].to_vec();
            vec_bound_val = ab.insts[pos].d;
            break;
        }
    }
    let pre_lbl = vec_pre_lbl?;

    let mut out = before.clone();
    let cfg = CfgInfo::analyze(&out);
    let pre_bi = *cfg.index.get(&pre_lbl)?;
    if out.blocks[pre_bi].term.kind != TermKind::Branch {
        return None;
    }
    let header_lbl = out.blocks[pre_bi].term.then_label.clone();
    let h_bi = *cfg.index.get(&header_lbl)?;
    let lp = cfg.loops.iter().find(|l| l.header == h_bi)?;
    if lp.blocks.len() != 2 || lp.latches.len() != 1 {
        return None;
    }
    let body_bi = lp.latches[0];
    let body_lbl = out.blocks[body_bi].label.clone();

    // Identify the induction variable and loop limit from the header guard
    // (`iv < limit` or `limit <= iv`), rather than guessing the first 0-init phi.
    let h_term = &out.blocks[h_bi].term;
    let (iv_val, limit_val) = if h_term.kind == TermKind::If
        && h_term.cmp == Cond::Lt
        && h_term.then_label == body_lbl
    {
        (h_term.a, Some(h_term.b))
    } else if h_term.kind == TermKind::If
        && h_term.cmp == Cond::Le
        && h_term.else_label == body_lbl
    {
        (h_term.b, Some(h_term.a))
    } else {
        let iv = out.blocks[h_bi].insts.iter().find_map(|i| {
            if i.op == Opcode::Phi
                && i.phi_args()
                    .iter()
                    .any(|a| a.pred == pre_lbl && a.value == Value::Imm(0))
            {
                Some(i.dst)
            } else {
                None
            }
        })?;
        (iv, None)
    };

    // Verify whether the canonical counted-loop strip-mining side condition holds:
    // 1. `iv` starts at 0 from `pre_lbl` and steps by `+1` in `body_bi`.
    // 2. `vec_bound_insts` computes `pos_n = select(limit > 0, limit, 0)` and optionally
    //    `bound = pos_n & Imm(mask)`. Since `0 <= pos_n <= i64::MAX`, its sign bit is 0, so
    //    `0 <= bound <= max(limit, 0) <= i64::MAX` holds unconditionally for all `limit`.
    // Under this proved condition:
    // - every prefix iteration `0 <= j <u bound` satisfies `j < limit` (header guard is tautological)
    //   and `j + 1 <= i64::MAX` (cannot overflow signed `AddChecked`), and
    // - on exit from the prefix loop `j == bound`.
    let iv_latch = out.blocks[h_bi].insts.iter().find_map(|i| {
        if i.op == Opcode::Phi && i.dst == iv_val {
            let mut init0 = false;
            let mut latch = None;
            for a in i.phi_args() {
                if a.pred == pre_lbl && a.value == Value::Imm(0) {
                    init0 = true;
                } else if a.pred == body_lbl {
                    latch = Some(a.value);
                }
            }
            init0.then_some(latch).flatten()
        } else {
            None
        }
    });
    let iv_inc_ok = iv_latch.is_some_and(|latch| {
        out.blocks[body_bi].insts.iter().any(|i| {
            i.dst == latch
                && matches!(i.op, Opcode::Add | Opcode::AddChecked)
                && ((i.a == iv_val && i.b == Value::Imm(1))
                    || (i.b == iv_val && i.a == Value::Imm(1)))
        })
    });
    let bound_within_limit = limit_val.is_some_and(|lim| {
        let is_pos_n = |inst: &Inst| {
            inst.op == Opcode::Select
                && inst.cmp == Cond::Gt
                && inst.a == lim
                && inst.b == Value::Imm(0)
                && inst.c == lim
                && inst.d == Value::Imm(0)
        };
        match vec_bound_insts.as_slice() {
            [s] => is_pos_n(s) && vec_bound_val == s.dst,
            [s, a] => {
                is_pos_n(s)
                    && a.op == Opcode::And
                    && ((a.a == s.dst && matches!(a.b, Value::Imm(_)))
                        || (a.b == s.dst && matches!(a.a, Value::Imm(_))))
                    && vec_bound_val == a.dst
            }
            _ => false,
        }
    });
    let canonical_counted = iv_inc_ok && bound_within_limit;

    let mut used: DetHashSet<String> = out.blocks.iter().map(|b| b.label.clone()).collect();
    let mut mk_lbl = |base: &str| -> String {
        let mut cand = base.to_owned();
        let mut k = 1usize;
        while !used.insert(cand.clone()) {
            cand = format!("{base}_{k}");
            k += 1;
        }
        cand
    };

    let copy_head_lbl = mk_lbl(&format!("{header_lbl}/strip_head"));
    let copy_test_lbl = mk_lbl(&format!("{header_lbl}/strip_test"));
    let copy_body_lbl = mk_lbl(&format!("{body_lbl}/strip_body"));

    let mut next_reg = max_vreg(&out).max(max_vreg(after)) + 1;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };

    // Remap VRegs defined by `vec_bound_insts` cleanly into `out`'s preheader.
    let mut bound_map: DetHashMap<u32, Value> = det_map();
    let mut copied_bound_insts = Vec::with_capacity(vec_bound_insts.len());
    for mut inst in vec_bound_insts {
        for_each_use_mut(&mut inst, |v| {
            if let Value::VReg(id) = *v
                && let Some(&m) = bound_map.get(&id)
            {
                *v = m;
            }
        });
        if let Value::VReg(old_dst) = inst.dst {
            let f = fresh();
            bound_map.insert(old_dst, f);
            inst.dst = f;
        }
        copied_bound_insts.push(inst);
    }
    let bound = match vec_bound_val {
        Value::VReg(id) => bound_map.get(&id).copied().unwrap_or(vec_bound_val),
        other => other,
    };

    let xe = fresh();
    out.blocks[pre_bi].insts.extend(copied_bound_insts);
    out.blocks[pre_bi]
        .insts
        .push(Inst::new(Opcode::Xor, xe, bound, Value::Imm(SIGN_BIT)));

    // Map loop definitions to fresh copies for the strip-mined prefix loop.
    let mut reg_map: DetHashMap<u32, Value> = det_map();
    for &bi in &[h_bi, body_bi] {
        for inst in &out.blocks[bi].insts {
            if let Value::VReg(id) = inst.dst {
                reg_map.insert(id, fresh());
            }
        }
    }
    let remap = |v: Value| -> Value {
        if let Value::VReg(id) = v {
            reg_map.get(&id).copied().unwrap_or(v)
        } else {
            v
        }
    };

    // Build `copy_head`: phis from `pre_lbl` and `copy_body_lbl`, testing `iv_copy <u bound`.
    let mut copy_head = Block::new(copy_head_lbl.clone());
    for inst in &out.blocks[h_bi].insts {
        if inst.op != Opcode::Phi {
            continue;
        }
        let mut args = Vec::new();
        for a in inst.phi_args() {
            if a.pred == pre_lbl {
                args.push(PhiArg {
                    pred: pre_lbl.clone(),
                    value: a.value,
                });
            } else if a.pred == body_lbl {
                args.push(PhiArg {
                    pred: copy_body_lbl.clone(),
                    value: remap(a.value),
                });
            }
        }
        copy_head.insts.push(Inst::phi(remap(inst.dst), args));
    }
    let xk = fresh();
    copy_head
        .insts
        .push(Inst::new(Opcode::Xor, xk, remap(iv_val), Value::Imm(SIGN_BIT)));
    copy_head.term = Term::if_branch(
        Cond::Lt,
        xk,
        xe,
        if canonical_counted {
            copy_body_lbl.clone()
        } else {
            copy_test_lbl.clone()
        },
        header_lbl.clone(),
    );

    // Build `copy_body`: cloned loop body branching back to `copy_head`.
    let mut copy_body = Block::new(copy_body_lbl.clone());
    for inst in &out.blocks[body_bi].insts {
        let mut ci = inst.clone();
        if canonical_counted && Some(inst.dst) == iv_latch && ci.op == Opcode::AddChecked {
            ci.op = Opcode::Add;
        }
        ci.dst = remap(ci.dst);
        for_each_use_mut(&mut ci, |v| *v = remap(*v));
        copy_body.insts.push(ci);
    }
    copy_body.term = Term::branch(copy_head_lbl.clone());

    // Patch original header phis: incoming from `pre_lbl` is replaced by the exit of the prefix loop.
    for inst in &mut out.blocks[h_bi].insts {
        if inst.op != Opcode::Phi {
            break;
        }
        let copied_v = remap(inst.dst);
        let handoff_v = if canonical_counted && inst.dst == iv_val {
            bound
        } else {
            copied_v
        };
        let mut new_args = Vec::new();
        for a in inst.phi_args() {
            if a.pred == pre_lbl {
                new_args.push(PhiArg {
                    pred: copy_head_lbl.clone(),
                    value: handoff_v,
                });
                if !canonical_counted {
                    new_args.push(PhiArg {
                        pred: copy_test_lbl.clone(),
                        value: copied_v,
                    });
                }
            } else {
                new_args.push(a.clone());
            }
        }
        *inst.phi_args_mut() = new_args;
    }

    out.blocks[pre_bi].term = Term::branch(copy_head_lbl);
    out.blocks.push(copy_head);
    if !canonical_counted {
        // Build `copy_test`: runs original header condition on copied values; if false, hands off to original header.
        let mut copy_test = Block::new(copy_test_lbl);
        let mut ct_term = out.blocks[h_bi].term.clone();
        for_each_term_use_mut(&mut ct_term, |v| *v = remap(*v));
        if ct_term.then_label == body_lbl {
            ct_term.then_label = copy_body_lbl;
            ct_term.else_label = header_lbl;
        } else {
            ct_term.else_label = copy_body_lbl;
            ct_term.then_label = header_lbl;
        }
        copy_test.term = ct_term;
        out.blocks.push(copy_test);
    }
    out.blocks.push(copy_body);

    Some(out)
}

/// Proves a loop vectorization pass (`before` -> `after`) via strip-mining +
/// vector reference expansion + `hi_vg::prove`!
pub fn vector_proof(
    before: &Function,
    after: &Function,
    calls: Option<&CallSummaries>,
    budget: usize,
) -> Option<RuleClaim> {
    let split = strip_mine(before, after)?;
    let exp_before = expand_vectors(&split)?;
    let exp_after = expand_vectors(after)?;
    prove_value_graph(&exp_before, &exp_after, calls, budget)
}

// ---------------------------------------------------------------------------
// Call Expansion for Inlining VG Proofs (`expand_calls`, `prove_inlining`)
// ---------------------------------------------------------------------------

/// Expands direct calls in `func` targeting any function in `targets` (using
/// `callees` snapshots) so `prove_value_graph` can validate `inline_into` directly!
pub fn expand_calls(
    func: &Function,
    callees: &DetHashMap<String, Function>,
    targets: &DetHashSet<String>,
) -> Function {
    let mut out = func.clone();
    let mut site_id = 0usize;
    loop {
        let mut found = None;
        'scan: for (bi, b) in out.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                if inst.op == Opcode::Call
                    && targets.contains(&inst.target)
                    && inst.target != out.name
                    && let Some(callee) = callees.get(&inst.target)
                    && !callee.blocks.is_empty()
                {
                    found = Some((bi, ii, inst.target.clone()));
                    break 'scan;
                }
            }
        }
        let Some((bi, ii, cname)) = found else {
            break;
        };
        site_id += 1;
        if site_id > 64 {
            break;
        }
        crate::inline::inline_call_site_public(&mut out, bi, ii, &callees[&cname], site_id);
    }
    out
}

/// Proves an inlining step (`before` -> `after`) by expanding the calls that were
/// removed from `before` and proving equivalence via `hi_vg::prove`.
pub fn prove_inlining(
    before: &Function,
    after: &Function,
    callees: &DetHashMap<String, Function>,
    calls: Option<&CallSummaries>,
    budget: usize,
) -> Option<RuleClaim> {
    let count_calls = |f: &Function| -> DetHashMap<String, usize> {
        let mut m = det_map();
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::Call {
                    *m.entry(inst.target.clone()).or_insert(0) += 1;
                }
            }
        }
        m
    };
    let bc = count_calls(before);
    let ac = count_calls(after);
    let mut inlined_targets = det_set();
    for (name, &cnt) in &bc {
        if ac.get(name).copied().unwrap_or(0) < cnt {
            inlined_targets.insert(name.clone());
        }
    }
    if inlined_targets.is_empty() {
        return prove_value_graph(before, after, calls, budget);
    }
    let expanded_before = expand_calls(before, callees, &inlined_targets);
    let expanded_after = expand_calls(after, callees, &inlined_targets);
    prove_value_graph(&expanded_before, &expanded_after, calls, budget)
}

// ---------------------------------------------------------------------------
// Symbolic BV Equivalence for Acyclic Pure Integer Functions (`symbolic`)
// ---------------------------------------------------------------------------

/// Encodes an acyclic pure integer function into `(kind_expr, value_expr)` bit-vector
/// expressions over its parameters (`Var(i)` = parameter `i`), where `kind = 0` for
/// normal return and `kind = 1` for exit/trap (including checked arithmetic overflow!).
pub fn symbolic_outcome(func: &Function) -> Option<(hi_bv::Expr, hi_bv::Expr)> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = CfgInfo::analyze(func);
    if !cfg.loops.is_empty() {
        return None;
    }

    let n = func.blocks.len();
    let mut regs: DetHashMap<u32, hi_bv::Expr> = det_map();
    let mut reach: Vec<Option<hi_bv::Expr>> = vec![None; n];
    let mut edge: Vec<DetHashMap<usize, hi_bv::Expr>> = vec![det_map(); n];
    let zero = hi_bv::Expr::const_val(0);
    let one = hi_bv::Expr::const_val(1);

    let get = |v: Value, regs: &DetHashMap<u32, hi_bv::Expr>| -> Option<hi_bv::Expr> {
        match v {
            Value::Imm(c) => Some(hi_bv::Expr::const_val(c)),
            Value::None => Some(hi_bv::Expr::const_val(0)),
            Value::VReg(id) => regs.get(&id).cloned(),
            Value::StackSlot(_) => None,
        }
    };
    let bv_cond = |cmp: Cond, a: Value, b: Value, regs: &DetHashMap<u32, hi_bv::Expr>| -> Option<hi_bv::Expr> {
        let ea = get(a, regs)?;
        if cmp == Cond::NZ {
            return Some(hi_bv::Expr::set_ne(ea, hi_bv::Expr::const_val(0)));
        }
        let eb = get(b, regs)?;
        Some(match cmp {
            Cond::TestZ => hi_bv::Expr::set_eq(hi_bv::Expr::and(ea, eb), hi_bv::Expr::const_val(0)),
            Cond::TestNZ => hi_bv::Expr::set_ne(hi_bv::Expr::and(ea, eb), hi_bv::Expr::const_val(0)),
            other => hi_bv::Expr::set(other.as_str(), ea, eb)?,
        })
    };

    let mut exits: Vec<(hi_bv::Expr, hi_bv::Expr, hi_bv::Expr)> = Vec::new(); // (cond, kind, val)

    for &bi in &cfg.rpo {
        let mut cur_reach = if bi == 0 {
            one.clone()
        } else {
            let mut acc: Option<hi_bv::Expr> = None;
            for &p in &cfg.pred[bi] {
                if let Some(ec) = edge[p].get(&bi) {
                    acc = Some(match acc {
                        None => ec.clone(),
                        Some(prev) => hi_bv::Expr::or(prev, ec.clone()),
                    });
                }
            }
            match acc {
                Some(r) => r,
                None => continue,
            }
        };
        reach[bi] = Some(cur_reach.clone());

        let b = &func.blocks[bi];
        for inst in &b.insts {
            let Value::VReg(dst) = inst.dst else {
                return None;
            };
            let expr = match inst.op {
                Opcode::LoadParam => hi_bv::Expr::var(inst.b.as_imm()? as u32),
                Opcode::Mov => get(inst.a, &regs)?,
                Opcode::Phi => {
                    let mut val: Option<hi_bv::Expr> = None;
                    for arg in inst.phi_args() {
                        let Some(&pbi) = cfg.index.get(&arg.pred) else {
                            continue;
                        };
                        let Some(ec) = edge[pbi].get(&bi) else {
                            continue;
                        };
                        let av = get(arg.value, &regs)?;
                        val = Some(match val {
                            None => av,
                            Some(prev) => hi_bv::Expr::select(ec.clone(), av, prev),
                        });
                    }
                    val?
                }
                Opcode::Add => hi_bv::Expr::add(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::Sub => hi_bv::Expr::sub(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::Mul => hi_bv::Expr::mul(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::And => hi_bv::Expr::and(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::Or => hi_bv::Expr::or(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::Xor => hi_bv::Expr::xor(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::AndNot => hi_bv::Expr::and(
                    get(inst.a, &regs)?,
                    hi_bv::Expr::xor(get(inst.b, &regs)?, hi_bv::Expr::const_val(u64::MAX)),
                ),
                Opcode::Shl => hi_bv::Expr::shl(get(inst.a, &regs)?, inst.b.as_imm()? & 63),
                Opcode::Sar => hi_bv::Expr::sar(get(inst.a, &regs)?, inst.b.as_imm()? & 63),
                Opcode::SetEq => hi_bv::Expr::set_eq(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::SetNe => hi_bv::Expr::set_ne(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::SetLt => hi_bv::Expr::set_lt(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::SetLe => hi_bv::Expr::set_le(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::SetGt => hi_bv::Expr::set_gt(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::SetGe => hi_bv::Expr::set_ge(get(inst.a, &regs)?, get(inst.b, &regs)?),
                Opcode::Select => {
                    let c = bv_cond(inst.cmp, inst.a, inst.b, &regs)?;
                    hi_bv::Expr::select(c, get(inst.c, &regs)?, get(inst.d, &regs)?)
                }
                Opcode::AddChecked | Opcode::SubChecked => {
                    let a = get(inst.a, &regs)?;
                    let b_e = get(inst.b, &regs)?;
                    let res = if inst.op == Opcode::AddChecked {
                        hi_bv::Expr::add(a.clone(), b_e.clone())
                    } else {
                        hi_bv::Expr::sub(a.clone(), b_e.clone())
                    };
                    let ov = if inst.op == Opcode::AddChecked {
                        hi_bv::Expr::set_lt(
                            hi_bv::Expr::and(
                                hi_bv::Expr::xor(a, res.clone()),
                                hi_bv::Expr::xor(b_e, res.clone()),
                            ),
                            zero.clone(),
                        )
                    } else {
                        hi_bv::Expr::set_lt(
                            hi_bv::Expr::and(
                                hi_bv::Expr::xor(a.clone(), b_e),
                                hi_bv::Expr::xor(a, res.clone()),
                            ),
                            zero.clone(),
                        )
                    };
                    let trap_cond = hi_bv::Expr::and(cur_reach.clone(), ov.clone());
                    exits.push((
                        trap_cond,
                        one.clone(),
                        hi_bv::Expr::const_val(OVERFLOW_EXIT_CODE),
                    ));
                    cur_reach = hi_bv::Expr::and(cur_reach, hi_bv::Expr::xor(ov, one.clone()));
                    res
                }
                _ => return None,
            };
            regs.insert(dst, expr);
        }

        match b.term.kind {
            TermKind::Return => {
                exits.push((cur_reach, zero.clone(), get(b.term.value, &regs)?));
            }
            TermKind::Exit => {
                exits.push((cur_reach, one.clone(), get(b.term.value, &regs)?));
            }
            TermKind::Branch => {
                let ti = *cfg.index.get(&b.term.then_label)?;
                edge[bi].insert(ti, cur_reach);
            }
            TermKind::If => {
                let ti = *cfg.index.get(&b.term.then_label)?;
                let ei = *cfg.index.get(&b.term.else_label)?;
                let c = bv_cond(b.term.cmp, b.term.a, b.term.b, &regs)?;
                let not_c = hi_bv::Expr::xor(c.clone(), one.clone());
                edge[bi].insert(ti, hi_bv::Expr::and(cur_reach.clone(), c));
                edge[bi].insert(ei, hi_bv::Expr::and(cur_reach, not_c));
            }
        }
    }

    if exits.is_empty() {
        return None;
    }
    let mut k_expr = exits[0].1.clone();
    let mut v_expr = exits[0].2.clone();
    for (cond, k, v) in exits.into_iter().skip(1) {
        k_expr = hi_bv::Expr::select(cond.clone(), k, k_expr);
        v_expr = hi_bv::Expr::select(cond, v, v_expr);
    }
    Some((k_expr, v_expr))
}

/// Proves two acyclic pure integer functions equivalent by symbolic BV
/// equivalence (`hi_bv::equivalent`), emitting BDD/ring claims for `(kind, value)`.
pub fn symbolic_prove(before: &Function, after: &Function) -> Option<Vec<RuleClaim>> {
    if before.signature() != after.signature() {
        return None;
    }
    let (bk, bv) = symbolic_outcome(before)?;
    let (ak, av) = symbolic_outcome(after)?;
    let mut claims = Vec::with_capacity(2);
    for (l, r) in [(&bk, &ak), (&bv, &av)] {
        let (cl, cr, _) = hi_bv::canonical(l, r);
        let rel = hi_bv::equivalent(&cl, &cr, hi_bv::CLAIM_LIMIT)?;
        claims.push(RuleClaim::pair(
            rel.as_str(),
            hi_bv::encode(&cl),
            hi_bv::encode(&cr),
        ));
    }
    Some(claims)
}

// ---------------------------------------------------------------------------
// Witness-Guided Simulation (`witness-simulation` / `REL_WITNESS`)
// ---------------------------------------------------------------------------

/// Produces a `witness` claim when two functions are proved equivalent either
/// by direct value-graph bisimulation or by symbolic BV equivalence.
pub fn witness_prove(
    before: &Function,
    after: &Function,
    calls: Option<&CallSummaries>,
    budget: usize,
) -> Option<RuleClaim> {
    if before.signature() != after.signature() {
        return None;
    }
    // Verify via value-graph or symbolic BV prover before emitting witness claim.
    let ok = prove_value_graph(before, after, calls, budget).is_some()
        || symbolic_prove(before, after).is_some();
    if !ok {
        return None;
    }
    let bt = format_function(before);
    let at = format_function(after);
    let mut payload = Vec::with_capacity(bt.len() + at.len() + 1);
    payload.extend_from_slice(bt.as_bytes());
    payload.push(0);
    payload.extend_from_slice(at.as_bytes());
    Some(RuleClaim::new(REL_WITNESS, payload))
}
