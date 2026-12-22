//! Enumerative peephole window superoptimizer with concrete sampling filter
//! and BCDD / ring equivalence verification (`hi_bv::equivalent`).
//!
//! Supports:
//! - 2-, 3-, and 4-instruction windows
//! - 0-, 1-, and 2-instruction synthesis (when strictly shorter than the window)
//! - `Add`, `Sub`, `Mul`, `And`, `Or`, `Xor`, `AndNot`, `Shl`, `Sar`,
//!   `Popcnt`, `Clz`, `Ctz`, `Select`, and `Set*` (`SetEq`..`SetGe`)

use hi_base::{DetHashMap, det_map};

use crate::ops::{eval_op, for_each_term_use, for_each_use, max_vreg};
use crate::types::{Cond, Function, Inst, Opcode, Report, RuleClaim, Value};

const MAX_SUPEROPT_INPUTS: usize = 4;
const SUPEROPT_BDD_LIMIT: usize = 8192;

const SUPEROPT_BIN_OPS: &[Opcode] = &[
    Opcode::Add,
    Opcode::Sub,
    Opcode::Mul,
    Opcode::And,
    Opcode::Or,
    Opcode::Xor,
    Opcode::AndNot,
    Opcode::Shl,
    Opcode::Sar,
    Opcode::SetEq,
    Opcode::SetNe,
    Opcode::SetLt,
    Opcode::SetLe,
    Opcode::SetGt,
    Opcode::SetGe,
];

const SUPEROPT_UNARY_OPS: &[Opcode] = &[Opcode::Popcnt, Opcode::Clz, Opcode::Ctz];

const SUPEROPT_CONSTANTS: &[u64] = &[0, 1, 2, 3, 4, 8, 9, 16, u64::MAX];

const SUPEROPT_SAMPLES: &[[u64; 4]] = &[
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [0, 1, 2, 3],
    [1, 0, 3, 2],
    [2, 3, 5, 7],
    [5, 7, 11, 13],
    [
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x3333_3333_3333_3333,
        0xCCCC_CCCC_CCCC_CCCC,
    ],
    [u64::MAX, 1, u64::MAX - 1, 0x8000_0000_0000_0001],
    [
        0x8000_0000_0000_0000,
        3,
        0x7FFF_FFFF_FFFF_FFFF,
        0x1234_5678_9ABC_DEF0,
    ],
];

fn bv_op_supported(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::AndNot
            | Opcode::Shl
            | Opcode::Sar
            | Opcode::Popcnt
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::Select
            | Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe
    )
}

fn is_comm(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::SetEq | Opcode::SetNe
    )
}

fn build_op_expr(op: Opcode, ea: hi_bv::Expr, eb: Option<hi_bv::Expr>, imm_b: Option<u64>) -> Option<hi_bv::Expr> {
    Some(match op {
        Opcode::Popcnt => hi_bv::Expr::popcnt(ea),
        Opcode::Clz => hi_bv::Expr::clz(ea),
        Opcode::Ctz => hi_bv::Expr::ctz(ea),
        Opcode::Shl => hi_bv::Expr::shl(ea, imm_b? & 63),
        Opcode::Sar => hi_bv::Expr::sar(ea, imm_b? & 63),
        Opcode::Add => hi_bv::Expr::add(ea, eb?),
        Opcode::Sub => hi_bv::Expr::sub(ea, eb?),
        Opcode::Mul => hi_bv::Expr::mul(ea, eb?),
        Opcode::And => hi_bv::Expr::and(ea, eb?),
        Opcode::Or => hi_bv::Expr::or(ea, eb?),
        Opcode::Xor => hi_bv::Expr::xor(ea, eb?),
        Opcode::AndNot => hi_bv::Expr::and(ea, hi_bv::Expr::xor(eb?, hi_bv::Expr::const_val(u64::MAX))),
        Opcode::SetEq => hi_bv::Expr::set_eq(ea, eb?),
        Opcode::SetNe => hi_bv::Expr::set_ne(ea, eb?),
        Opcode::SetLt => hi_bv::Expr::set_lt(ea, eb?),
        Opcode::SetLe => hi_bv::Expr::set_le(ea, eb?),
        Opcode::SetGt => hi_bv::Expr::set_gt(ea, eb?),
        Opcode::SetGe => hi_bv::Expr::set_ge(ea, eb?),
        _ => return None,
    })
}

fn build_window_expr(insts: &[Inst]) -> Option<(hi_bv::Expr, Vec<Value>)> {
    let mut defs: DetHashMap<u32, usize> = det_map();
    for (i, inst) in insts.iter().enumerate() {
        let Value::VReg(id) = inst.dst else {
            return None;
        };
        if !bv_op_supported(inst.op) {
            return None;
        }
        if matches!(inst.op, Opcode::Shl | Opcode::Sar) && !inst.b.is_imm() {
            return None;
        }
        if inst.op == Opcode::Mul && !inst.a.is_imm() && !inst.b.is_imm() {
            return None;
        }
        defs.insert(id, i);
    }

    let mut free_vals: Vec<Value> = Vec::new();
    let mut free_idx: DetHashMap<u32, usize> = det_map();
    for inst in insts {
        let mut add_free = |v: Value| -> bool {
            if let Value::VReg(id) = v
                && !defs.contains_key(&id)
                && !free_idx.contains_key(&id)
            {
                if free_vals.len() >= MAX_SUPEROPT_INPUTS {
                    return false;
                }
                free_idx.insert(id, free_vals.len());
                free_vals.push(v);
            }
            true
        };
        for v in [inst.a, inst.b, inst.c, inst.d] {
            if !add_free(v) {
                return None;
            }
        }
    }

    let mut exprs: DetHashMap<u32, hi_bv::Expr> = det_map();
    let mut last = None;
    for inst in insts {
        let get = |v: Value, exprs: &DetHashMap<u32, hi_bv::Expr>| -> Option<hi_bv::Expr> {
            match v {
                Value::Imm(c) => Some(hi_bv::Expr::const_val(c)),
                Value::VReg(id) => {
                    if let Some(e) = exprs.get(&id) {
                        Some(e.clone())
                    } else {
                        free_idx.get(&id).map(|&idx| hi_bv::Expr::var(idx as u32))
                    }
                }
                _ => None,
            }
        };
        let ea = get(inst.a, &exprs)?;
        let e = if inst.op == Opcode::Select {
            let cond = match inst.cmp {
                Cond::NZ => hi_bv::Expr::set_ne(ea, hi_bv::Expr::const_val(0)),
                Cond::TestZ => hi_bv::Expr::set_eq(
                    hi_bv::Expr::and(ea, get(inst.b, &exprs)?),
                    hi_bv::Expr::const_val(0),
                ),
                Cond::TestNZ => hi_bv::Expr::set_ne(
                    hi_bv::Expr::and(ea, get(inst.b, &exprs)?),
                    hi_bv::Expr::const_val(0),
                ),
                other => hi_bv::Expr::set(other.as_str(), ea, get(inst.b, &exprs)?)?,
            };
            hi_bv::Expr::select(cond, get(inst.c, &exprs)?, get(inst.d, &exprs)?)
        } else if matches!(inst.op, Opcode::Popcnt | Opcode::Clz | Opcode::Ctz) {
            build_op_expr(inst.op, ea, None, None)?
        } else {
            let eb = get(inst.b, &exprs);
            build_op_expr(inst.op, ea, eb, inst.b.as_imm())?
        };
        if let Value::VReg(id) = inst.dst {
            exprs.insert(id, e.clone());
        }
        last = Some(e);
    }
    Some((last?, free_vals))
}

fn eval_samples(expr: &hi_bv::Expr) -> [u64; 9] {
    let mut out = [0u64; 9];
    for (i, sample) in SUPEROPT_SAMPLES.iter().enumerate() {
        out[i] = hi_bv::eval(expr, sample);
    }
    out
}

/// Collects extra concrete witness vectors from immediates appearing in `win`
/// (plus deterministic 64-bit pseudo-random vectors) so constant comparisons
/// like `x == 17` or `x < 194` reject false-positive candidates in nanoseconds
/// before invoking the BDD prover.
fn build_witness_samples(win: &[Inst]) -> Vec<[u64; 4]> {
    let mut out = vec![
        [0x1357_9BDF_2468_ACE0, 0xFEDC_BA98_7654_3210, 42, 999_999],
        [17, 13, 21, 39],
        [127, 128, 191, 255],
        [0x7FFF_FFFF_FFFF_FFFE, 0x8000_0000_0000_0001, 0xFFFF_FFFF, 63],
    ];
    let mut seen: Vec<u64> = Vec::new();
    for inst in win {
        for v in [inst.a, inst.b, inst.c, inst.d] {
            if let Some(c) = v.as_imm()
                && !seen.contains(&c)
            {
                seen.push(c);
                out.push([c, c, c, c]);
                out.push([c.wrapping_sub(1), c, c.wrapping_add(1), 0]);
                out.push([c.wrapping_add(1), c.wrapping_sub(1), c, 1]);
                if seen.len() >= 8 {
                    return out;
                }
            }
        }
    }
    out
}

/// Searches for a strictly shorter (0-op, 1-op, or 2-op when `win_len >= 3`)
/// sequence equivalent to `target_expr`, verified by `hi_bv::equivalent`.
#[allow(clippy::too_many_arguments)]
fn synthesize_shorter(
    target_expr: &hi_bv::Expr,
    free_vals: &[Value],
    dst: Value,
    win_len: usize,
    witnesses: &[[u64; 4]],
    next_reg: &mut u32,
    candidate_budget: usize,
    allow_andn: bool,
    allow_bitcnt: bool,
    rep: &mut Report,
) -> Option<(Vec<Inst>, RuleClaim)> {
    let want = eval_samples(target_expr);
    let mut evals = 0usize;

    let check = |cand_expr: &hi_bv::Expr,
                 cand_insts: Vec<Inst>,
                 rep: &mut Report|
     -> Option<(Vec<Inst>, RuleClaim)> {
        for w in witnesses {
            if hi_bv::eval(target_expr, w) != hi_bv::eval(cand_expr, w) {
                return None;
            }
        }
        let (cl, cr, _) = hi_bv::canonical(target_expr, cand_expr);
        if let Some(rel) = hi_bv::equivalent(&cl, &cr, SUPEROPT_BDD_LIMIT) {
            let claim = RuleClaim::pair(rel.as_str(), hi_bv::encode(&cl), hi_bv::encode(&cr));
            rep.superopt_rewrites += 1;
            return Some((cand_insts, claim));
        }
        None
    };

    // 0-op: constant mov
    for &c in SUPEROPT_CONSTANTS {
        evals += 1;
        if want.iter().all(|&w| w == c) {
            let ce = hi_bv::Expr::const_val(c);
            if let Some(res) = check(&ce, vec![Inst::mov(dst, Value::Imm(c))], rep) {
                rep.superopt_candidates += evals;
                return Some(res);
            }
        }
    }
    if want.iter().all(|&w| w == want[0]) {
        evals += 1;
        let ce = hi_bv::Expr::const_val(want[0]);
        if let Some(res) = check(&ce, vec![Inst::mov(dst, Value::Imm(want[0]))], rep) {
            rep.superopt_candidates += evals;
            return Some(res);
        }
    }

    // 0-op: identity mov from one of the free inputs
    for (vi, &fv) in free_vals.iter().enumerate() {
        evals += 1;
        if SUPEROPT_SAMPLES
            .iter()
            .enumerate()
            .all(|(si, s)| s[vi] == want[si])
        {
            let ce = hi_bv::Expr::var(vi as u32);
            if let Some(res) = check(&ce, vec![Inst::mov(dst, fv)], rep) {
                rep.superopt_candidates += evals;
                return Some(res);
            }
        }
    }

    // 1-op unary candidates (`Popcnt`, `Clz`, `Ctz`) — only when target CPU supports them
    if allow_bitcnt {
        for &op in SUPEROPT_UNARY_OPS {
            for (vi, &fv) in free_vals.iter().enumerate() {
                evals += 1;
                if evals > candidate_budget {
                    rep.superopt_candidates += evals;
                    rep.superopt_budget_hits += 1;
                    return None;
                }
                if SUPEROPT_SAMPLES
                    .iter()
                    .enumerate()
                    .all(|(si, s)| eval_op(op, s[vi], 0) == Some(want[si]))
                    && let Some(ce) = build_op_expr(op, hi_bv::Expr::var(vi as u32), None, None)
                    && let Some(res) = check(&ce, vec![Inst::new(op, dst, fv, Value::None)], rep)
                {
                    rep.superopt_candidates += evals;
                    return Some(res);
                }
            }
        }
    }

    // 1-op binary candidates over `{free_vals} U {SUPEROPT_CONSTANTS}`
    let mut operands: Vec<(Value, Option<usize>, Option<u64>)> = Vec::new();
    for (vi, &fv) in free_vals.iter().enumerate() {
        operands.push((fv, Some(vi), None));
    }
    for &c in SUPEROPT_CONSTANTS {
        operands.push((Value::Imm(c), None, Some(c)));
    }

    // Record compact intermediate 1-op results for 2-op synthesis when `win_len >= 3`!
    struct OneOpCand {
        op: Opcode,
        va: Value,
        vb: Value,
        expr: hi_bv::Expr,
        vals: [u64; 9],
    }
    let mut stage1: Vec<OneOpCand> = Vec::new();

    for &op in SUPEROPT_BIN_OPS {
        if op == Opcode::AndNot && !allow_andn {
            continue;
        }
        for (i, &(va, vidx_a, imm_a)) in operands.iter().enumerate() {
            for (j, &(vb, vidx_b, imm_b)) in operands.iter().enumerate() {
                if is_comm(op) && j < i {
                    continue;
                }
                if imm_a.is_some() && imm_b.is_some() {
                    continue;
                }
                if matches!(op, Opcode::Shl | Opcode::Sar) && imm_b.is_none() {
                    continue;
                }
                if op == Opcode::Mul && imm_a.is_none() && imm_b.is_none() {
                    continue;
                }
                evals += 1;
                if evals > candidate_budget {
                    rep.superopt_candidates += evals;
                    rep.superopt_budget_hits += 1;
                    return None;
                }

                let mut vals = [0u64; 9];
                let mut matches_all = true;
                let mut valid_all = true;
                for (si, s) in SUPEROPT_SAMPLES.iter().enumerate() {
                    let av = vidx_a.map_or_else(|| imm_a.unwrap(), |k| s[k]);
                    let bv = vidx_b.map_or_else(|| imm_b.unwrap(), |k| s[k]);
                    if let Some(r) = eval_op(op, av, bv) {
                        vals[si] = r;
                        if r != want[si] {
                            matches_all = false;
                        }
                    } else {
                        valid_all = false;
                        matches_all = false;
                        break;
                    }
                }
                if !valid_all {
                    continue;
                }

                let ea = vidx_a
                    .map(|id| hi_bv::Expr::var(id as u32))
                    .unwrap_or_else(|| hi_bv::Expr::const_val(imm_a.unwrap()));
                let eb = vidx_b
                    .map(|id| hi_bv::Expr::var(id as u32))
                    .unwrap_or_else(|| hi_bv::Expr::const_val(imm_b.unwrap()));
                let Some(cand_expr) = build_op_expr(op, ea, Some(eb), imm_b) else {
                    continue;
                };

                if matches_all
                    && let Some(res) = check(&cand_expr, vec![Inst::new(op, dst, va, vb)], rep)
                {
                    rep.superopt_candidates += evals;
                    return Some(res);
                }

                // Keep small set of cheap arithmetic/bitwise 1-op intermediates for 2-op synthesis.
                if win_len >= 3
                    && stage1.len() < 48
                    && matches!(
                        op,
                        Opcode::Add
                            | Opcode::Sub
                            | Opcode::And
                            | Opcode::Or
                            | Opcode::Xor
                            | Opcode::AndNot
                            | Opcode::Shl
                            | Opcode::Sar
                    )
                {
                    stage1.push(OneOpCand {
                        op,
                        va,
                        vb,
                        expr: cand_expr,
                        vals,
                    });
                }
            }
        }
    }

    // 2-op synthesis for 3- and 4-instruction windows: `tmp = op1(a, b); dst = op2(tmp, c)`!
    if win_len >= 3 {
        let two_ops = [
            Opcode::Add,
            Opcode::Sub,
            Opcode::And,
            Opcode::Or,
            Opcode::Xor,
            Opcode::AndNot,
            Opcode::Shl,
            Opcode::Sar,
        ];
        for s1 in &stage1 {
            for &op2 in &two_ops {
                if op2 == Opcode::AndNot && !allow_andn {
                    continue;
                }
                for &(vc, vidx_c, imm_c) in &operands {
                    if matches!(op2, Opcode::Shl | Opcode::Sar) && imm_c.is_none() {
                        continue;
                    }
                    evals += 1;
                    if evals > candidate_budget {
                        rep.superopt_candidates += evals;
                        rep.superopt_budget_hits += 1;
                        return None;
                    }
                    let mut matches_all = true;
                    for (si, s) in SUPEROPT_SAMPLES.iter().enumerate() {
                        let cv = vidx_c.map_or_else(|| imm_c.unwrap(), |k| s[k]);
                        if eval_op(op2, s1.vals[si], cv) != Some(want[si]) {
                            matches_all = false;
                            break;
                        }
                    }
                    if !matches_all {
                        continue;
                    }
                    let ec = vidx_c
                        .map(|id| hi_bv::Expr::var(id as u32))
                        .unwrap_or_else(|| hi_bv::Expr::const_val(imm_c.unwrap()));
                    if let Some(cand_expr) = build_op_expr(op2, s1.expr.clone(), Some(ec), imm_c) {
                        let tmp = Value::VReg(*next_reg);
                        let seq = vec![
                            Inst::new(s1.op, tmp, s1.va, s1.vb),
                            Inst::new(op2, dst, tmp, vc),
                        ];
                        if let Some(res) = check(&cand_expr, seq, rep) {
                            *next_reg += 1;
                            rep.superopt_candidates += evals;
                            return Some(res);
                        }
                    }
                }
            }
        }
    }

    rep.superopt_candidates += evals;
    None
}

/// Runs BDD-verified peephole window superoptimization across all basic blocks of `func`
/// over 4-, 3-, and 2-instruction windows.
pub fn superoptimize_blocks(
    func: &mut Function,
    candidate_budget: usize,
    rep: &mut Report,
) -> bool {
    superoptimize_blocks_for_cpu(func, candidate_budget, false, false, rep)
}

/// CPU-feature-aware BDD-verified peephole window superoptimization.
pub fn superoptimize_blocks_for_cpu(
    func: &mut Function,
    candidate_budget: usize,
    allow_andn: bool,
    allow_bitcnt: bool,
    rep: &mut Report,
) -> bool {
    let mut use_count: DetHashMap<u32, usize> = det_map();
    for b in &func.blocks {
        for inst in &b.insts {
            for_each_use(inst, |v| {
                if let Value::VReg(id) = v {
                    *use_count.entry(id).or_insert(0) += 1;
                }
            });
        }
        for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v {
                *use_count.entry(id).or_insert(0) += 1;
            }
        });
    }

    let mut next_reg = max_vreg(func) + 1;
    let mut any_changed = false;
    for b in &mut func.blocks {
        let mut i = 0usize;
        while i + 2 <= b.insts.len() {
            let mut replaced = false;
            for win_len in [4usize, 3usize, 2usize] {
                if i + win_len > b.insts.len() {
                    continue;
                }
                let win = &b.insts[i..i + win_len];
                let mut internal_ok = true;
                for k in 0..win_len - 1 {
                    let Value::VReg(id) = win[k].dst else {
                        internal_ok = false;
                        break;
                    };
                    let mut in_win_uses = 0usize;
                    for later in &win[k + 1..] {
                        for_each_use(later, |v| {
                            if v == Value::VReg(id) {
                                in_win_uses += 1;
                            }
                        });
                    }
                    if use_count.get(&id).copied().unwrap_or(0) != in_win_uses {
                        internal_ok = false;
                        break;
                    }
                }
                if !internal_ok {
                    continue;
                }
                if let Some((expr, free_vals)) = build_window_expr(win)
                    && let witnesses = build_witness_samples(win)
                    && let Some((new_insts, claim)) = synthesize_shorter(
                        &expr,
                        &free_vals,
                        win[win_len - 1].dst,
                        win_len,
                        &witnesses,
                        &mut next_reg,
                        candidate_budget,
                        allow_andn,
                        allow_bitcnt,
                        rep,
                    )
                    && new_insts.len() < win_len
                {
                    b.insts.splice(i..i + win_len, new_insts);
                    rep.rule_claims.push(claim);
                    any_changed = true;
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                i += 1;
            }
        }
    }
    any_changed
}
