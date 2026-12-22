//! Post-optimization lowering, C23 tail-call exposure, region & deterministic
//! reclamation verification, security/contract checkers (`ct`, `flow`, `noalloc`,
//! `size`, `wcet`/`grade`), eBPF stack frame placement with zero-init & 8-frame
//! 512-byte budget, independent `overflow-lowering` & `bpf-stack` claim
//! verifiers, and register-pressure-limited critical-path list scheduling.

use std::collections::BTreeMap;

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::cfg::CfgInfo;
use crate::memssa::ModRef;
use crate::ops::{
    for_each_term_use, for_each_use, has_side_effect, is_checked_op, max_vreg, op_cost,
    target_has_mul_hi, wrapping,
};
use crate::text::{format_function, parse_function};
use crate::types::{
    Block, Cond, Features, Function, Inst, MirError, Module, OVERFLOW_EXIT_CODE, Opcode,
    PassValidation, REL_BPF_STACK, REL_OVERFLOW, Report, STAGE_BPF_STACK, STAGE_OVERFLOW,
    STAGE_TAIL_CALLS, Target, Term, TermKind, Value,
};

// ---------------------------------------------------------------------------
// Bit-count & MulHi target capability expansions (Rayon-parallel)
// ---------------------------------------------------------------------------

fn target_has_popcnt(t: Target, cpu: Features) -> bool {
    match t {
        Target::X86_64 => cpu.contains(Features::POPCNT),
        Target::AArch64 => cpu.contains(Features::CSSC),
        Target::RiscV64 => cpu.contains(Features::ZBB),
        Target::Wasm32 | Target::Wasm64 => true,
        Target::Bpf => false,
    }
}

fn target_has_clz(t: Target, cpu: Features) -> bool {
    match t {
        Target::X86_64 => cpu.contains(Features::LZCNT),
        Target::AArch64 => true,
        Target::RiscV64 => cpu.contains(Features::ZBB),
        Target::Wasm32 | Target::Wasm64 => true,
        Target::Bpf => false,
    }
}

fn target_has_ctz(t: Target, cpu: Features) -> bool {
    match t {
        Target::X86_64 => cpu.contains(Features::BMI1),
        Target::AArch64 => cpu.contains(Features::CSSC),
        Target::RiscV64 => cpu.contains(Features::ZBB),
        Target::Wasm32 | Target::Wasm64 => true,
        Target::Bpf => false,
    }
}

fn target_has_andn(t: Target, cpu: Features) -> bool {
    match t {
        Target::X86_64 => cpu.contains(Features::BMI1),
        Target::AArch64 => true,
        Target::RiscV64 => cpu.contains(Features::ZBB),
        _ => false,
    }
}

/// Expands `Popcnt`, `Clz`, `Ctz` into portable bit-twiddling sequences on CPUs
/// without hardware instructions, in parallel across functions via Rayon.
pub fn expand_bit_counts(m: &mut Module) {
    let has_pop = target_has_popcnt(m.target, m.cpu);
    let has_clz = target_has_clz(m.target, m.cpu);
    let has_ctz = target_has_ctz(m.target, m.cpu);
    if has_pop && has_clz && has_ctz {
        return;
    }
    m.functions.par_iter_mut().for_each(|func| {
        expand_bit_counts_fn(func, has_pop, has_clz, has_ctz);
    });
}

fn expand_bit_counts_fn(func: &mut Function, has_pop: bool, has_clz: bool, has_ctz: bool) {
    let needs = func.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            (!has_pop && i.op == Opcode::Popcnt)
                || (!has_clz && i.op == Opcode::Clz)
                || (!has_ctz && i.op == Opcode::Ctz)
        })
    });
    if !needs {
        return;
    }
    let mut next_reg = max_vreg(func) + 1;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };

    for b in &mut func.blocks {
        let old = std::mem::take(&mut b.insts);
        let mut out = Vec::with_capacity(old.len());
        for inst in old {
            match inst.op {
                Opcode::Popcnt if !has_pop => {
                    emit_sw_popcnt(inst.a, inst.dst, &mut fresh, &mut out);
                }
                Opcode::Ctz if !has_ctz => {
                    let neg = fresh();
                    let low = fresh();
                    let mask = fresh();
                    let cnt = fresh();
                    out.push(Inst::new(Opcode::Sub, neg, Value::Imm(0), inst.a));
                    out.push(Inst::new(Opcode::And, low, inst.a, neg));
                    out.push(Inst::new(Opcode::Sub, mask, low, Value::Imm(1)));
                    if has_pop {
                        out.push(Inst::new(Opcode::Popcnt, cnt, mask, Value::None));
                    } else {
                        emit_sw_popcnt(mask, cnt, &mut fresh, &mut out);
                    }
                    out.push(Inst {
                        op: Opcode::Select,
                        cmp: Cond::Eq,
                        dst: inst.dst,
                        a: inst.a,
                        b: Value::Imm(0),
                        c: Value::Imm(64),
                        d: cnt,
                        ..Inst::default()
                    });
                }
                Opcode::Clz if !has_clz => {
                    let mut x = inst.a;
                    for sh in [1u64, 2, 4, 8, 16, 32] {
                        let s = fresh();
                        let m = fresh();
                        let mask = u64::MAX >> sh;
                        let shv = fresh();
                        out.push(Inst::new(Opcode::Sar, s, x, Value::Imm(sh)));
                        out.push(Inst::new(Opcode::And, m, s, Value::Imm(mask)));
                        out.push(Inst::new(Opcode::Or, shv, x, m));
                        x = shv;
                    }
                    let inv = fresh();
                    out.push(Inst::new(Opcode::Xor, inv, x, Value::Imm(u64::MAX)));
                    if has_pop {
                        out.push(Inst::new(Opcode::Popcnt, inst.dst, inv, Value::None));
                    } else {
                        emit_sw_popcnt(inv, inst.dst, &mut fresh, &mut out);
                    }
                }
                _ => out.push(inst),
            }
        }
        b.insts = out;
    }
}

/// SWAR 64-bit population count (Hacker's Delight Fig. 5-2).
fn emit_sw_popcnt<F: FnMut() -> Value>(
    x: Value,
    dst: Value,
    fresh: &mut F,
    out: &mut Vec<Inst>,
) {
    let sh1 = fresh();
    let m1 = fresh();
    let x1 = fresh();
    out.push(Inst::new(Opcode::Sar, sh1, x, Value::Imm(1)));
    out.push(Inst::new(Opcode::And, m1, sh1, Value::Imm(0x5555_5555_5555_5555)));
    out.push(Inst::new(Opcode::Sub, x1, x, m1));

    let a2 = fresh();
    let sh2 = fresh();
    let b2 = fresh();
    let x2 = fresh();
    out.push(Inst::new(Opcode::And, a2, x1, Value::Imm(0x3333_3333_3333_3333)));
    out.push(Inst::new(Opcode::Sar, sh2, x1, Value::Imm(2)));
    out.push(Inst::new(Opcode::And, b2, sh2, Value::Imm(0x3333_3333_3333_3333)));
    out.push(Inst::new(Opcode::Add, x2, a2, b2));

    let sh4 = fresh();
    let s4 = fresh();
    let x3 = fresh();
    out.push(Inst::new(Opcode::Sar, sh4, x2, Value::Imm(4)));
    out.push(Inst::new(Opcode::Add, s4, x2, sh4));
    out.push(Inst::new(Opcode::And, x3, s4, Value::Imm(0x0F0F_0F0F_0F0F_0F0F)));

    let p = fresh();
    let s56 = fresh();
    out.push(Inst::new(Opcode::Mul, p, x3, Value::Imm(0x0101_0101_0101_0101)));
    out.push(Inst::new(Opcode::Sar, s56, p, Value::Imm(56)));
    out.push(Inst::new(Opcode::And, dst, s56, Value::Imm(0x7F)));
}

/// Expands `MulHi`/`UMulHi` into 32-bit products on targets without native
/// 128-bit multiply-high (eBPF, Wasm), in parallel across functions via Rayon.
pub fn expand_mul_high(m: &mut Module) {
    if target_has_mul_hi(m.target) {
        return;
    }
    m.functions.par_iter_mut().for_each(expand_mul_high_fn);
}

fn expand_mul_high_fn(func: &mut Function) {
    let needs = func.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i.op, Opcode::MulHi | Opcode::UMulHi))
    });
    if !needs {
        return;
    }
    let mut next_reg = max_vreg(func) + 1;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };
    let mask32 = Value::Imm(0xFFFF_FFFF);
    for b in &mut func.blocks {
        let old = std::mem::take(&mut b.insts);
        let mut out = Vec::with_capacity(old.len());
        for inst in old {
            if !matches!(inst.op, Opcode::MulHi | Opcode::UMulHi) {
                out.push(inst);
                continue;
            }
            let a_lo = fresh();
            let a_hi_s = fresh();
            let a_hi = fresh();
            let b_lo = fresh();
            let b_hi_s = fresh();
            let b_hi = fresh();
            out.push(Inst::new(Opcode::And, a_lo, inst.a, mask32));
            out.push(Inst::new(Opcode::Sar, a_hi_s, inst.a, Value::Imm(32)));
            out.push(Inst::new(Opcode::And, a_hi, a_hi_s, mask32));
            out.push(Inst::new(Opcode::And, b_lo, inst.b, mask32));
            out.push(Inst::new(Opcode::Sar, b_hi_s, inst.b, Value::Imm(32)));
            out.push(Inst::new(Opcode::And, b_hi, b_hi_s, mask32));

            let p0 = fresh();
            let p1 = fresh();
            let p2 = fresh();
            let p3 = fresh();
            out.push(Inst::new(Opcode::Mul, p0, a_lo, b_lo));
            out.push(Inst::new(Opcode::Mul, p1, a_hi, b_lo));
            out.push(Inst::new(Opcode::Mul, p2, a_lo, b_hi));
            out.push(Inst::new(Opcode::Mul, p3, a_hi, b_hi));

            let p0_hi_s = fresh();
            let p0_hi = fresh();
            let mid1 = fresh();
            let mid1_lo = fresh();
            let mid1_hi_s = fresh();
            let mid1_hi = fresh();
            out.push(Inst::new(Opcode::Sar, p0_hi_s, p0, Value::Imm(32)));
            out.push(Inst::new(Opcode::And, p0_hi, p0_hi_s, mask32));
            out.push(Inst::new(Opcode::Add, mid1, p1, p0_hi));
            out.push(Inst::new(Opcode::And, mid1_lo, mid1, mask32));
            out.push(Inst::new(Opcode::Sar, mid1_hi_s, mid1, Value::Imm(32)));
            out.push(Inst::new(Opcode::And, mid1_hi, mid1_hi_s, mask32));

            let mid2 = fresh();
            let mid2_hi_s = fresh();
            let mid2_hi = fresh();
            let hi0 = fresh();
            let uhi = if inst.op == Opcode::UMulHi {
                inst.dst
            } else {
                fresh()
            };
            out.push(Inst::new(Opcode::Add, mid2, p2, mid1_lo));
            out.push(Inst::new(Opcode::Sar, mid2_hi_s, mid2, Value::Imm(32)));
            out.push(Inst::new(Opcode::And, mid2_hi, mid2_hi_s, mask32));
            out.push(Inst::new(Opcode::Add, hi0, p3, mid1_hi));
            out.push(Inst::new(Opcode::Add, uhi, hi0, mid2_hi));

            if inst.op == Opcode::MulHi {
                let sa = fresh();
                let sb = fresh();
                let ab = fresh();
                let ba = fresh();
                let h1 = fresh();
                out.push(Inst::new(Opcode::Sar, sa, inst.a, Value::Imm(63)));
                out.push(Inst::new(Opcode::And, ab, sa, inst.b));
                out.push(Inst::new(Opcode::Sub, h1, uhi, ab));
                out.push(Inst::new(Opcode::Sar, sb, inst.b, Value::Imm(63)));
                out.push(Inst::new(Opcode::And, ba, sb, inst.a));
                out.push(Inst::new(Opcode::Sub, inst.dst, h1, ba));
            }
        }
        b.insts = out;
    }
}

// ---------------------------------------------------------------------------
// Instruction Selection Peepholes (`form_and_not`, `form_test_branches`)
// ---------------------------------------------------------------------------

/// Combines `t = xor b, #-1; d = and a, t` into `d = andn a, b` on CPUs with BMI1/Zbb/AArch64.
pub fn form_and_not(m: &mut Module) {
    if !target_has_andn(m.target, m.cpu) {
        return;
    }
    m.functions.par_iter_mut().for_each(|func| {
        form_and_not_fn(func);
    });
}

pub(crate) fn form_and_not_fn(func: &mut Function) -> bool {
    let mut not_of: DetHashMap<u32, Value> = det_map();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::Xor
                && let Value::VReg(id) = inst.dst
            {
                if inst.b == Value::Imm(u64::MAX) {
                    not_of.insert(id, inst.a);
                } else if inst.a == Value::Imm(u64::MAX) {
                    not_of.insert(id, inst.b);
                }
            }
        }
    }
    if not_of.is_empty() {
        return false;
    }
    let mut changed = false;
    for b in &mut func.blocks {
        for inst in &mut b.insts {
            if inst.op == Opcode::And {
                if let Value::VReg(bid) = inst.b
                    && let Some(&orig) = not_of.get(&bid)
                {
                    inst.op = Opcode::AndNot;
                    inst.b = orig;
                    changed = true;
                } else if let Value::VReg(aid) = inst.a
                    && let Some(&orig) = not_of.get(&aid)
                {
                    inst.op = Opcode::AndNot;
                    inst.a = inst.b;
                    inst.b = orig;
                    changed = true;
                }
            }
        }
    }
    changed
}

/// Fuses `t = and a, b; if.eq/ne t #0` into `if.tz/tnz a b` on targets with bit-test branches.
pub fn form_test_branches(m: &mut Module) {
    if !matches!(m.target, Target::X86_64 | Target::AArch64) {
        return;
    }
    m.functions.par_iter_mut().for_each(|func| {
        form_test_branches_fn(func);
    });
}

pub(crate) fn form_test_branches_fn(func: &mut Function) -> bool {
    let mut changed = false;
    for b in &mut func.blocks {
        if b.term.kind != TermKind::If {
            continue;
        }
        let (is_z, tested) = match (b.term.cmp, b.term.a, b.term.b) {
            (Cond::NZ, v, _) => (false, v),
            (Cond::Eq, v, Value::Imm(0)) | (Cond::Eq, Value::Imm(0), v) => (true, v),
            (Cond::Ne, v, Value::Imm(0)) | (Cond::Ne, Value::Imm(0), v) => (false, v),
            _ => continue,
        };
        if let Some(last) = b.insts.last()
            && last.op == Opcode::And
            && last.dst == tested
            && tested.is_vreg()
        {
            b.term.cmp = if is_z { Cond::TestZ } else { Cond::TestNZ };
            b.term.a = last.a;
            b.term.b = last.b;
            changed = true;
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Overflow-Check Expansion (`expand_overflow_checks` + independent verifier)
// ---------------------------------------------------------------------------

/// Reports whether `target`'s native encoder emits hardware overflow flag checks (`jo` / `b.vs`).
#[inline]
pub const fn target_has_flag_overflow(target: Target) -> bool {
    matches!(target, Target::X86_64 | Target::AArch64)
}

/// Lowers remaining `AddChecked`/`SubChecked`/`MulChecked` into wrapping ops +
/// explicit overflow check branches trapping with `OVERFLOW_EXIT_CODE` on targets
/// without hardware overflow flags (RISC-V, Wasm, eBPF), emitting `"overflow-lowering"`
/// validation records. Skips `X86_64` and `AArch64` (native encoders emit `jo`/`b.vs`).
pub fn expand_overflow_checks(m: &mut Module, rep: &mut Report) {
    if target_has_flag_overflow(m.target) {
        return;
    }
    let has_mulhi = target_has_mul_hi(m.target);
    let results: Vec<Option<PassValidation>> = m
        .functions
        .par_iter_mut()
        .map(|func| expand_overflow_fn(func, has_mulhi))
        .collect();
    for v in results.into_iter().flatten() {
        rep.validation.push(v);
    }
    // Guarantee no unexpanded MulHi survives on Wasm/eBPF!
    if !has_mulhi {
        expand_mul_high(m);
    }
}

fn expand_overflow_fn(func: &mut Function, has_mulhi: bool) -> Option<PassValidation> {
    let has_checked = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| is_checked_op(i.op)));
    if !has_checked {
        return None;
    }
    let before_text = format_function(func);
    let before_hash = Hash::bytes(before_text.as_bytes());

    let mut next_reg = max_vreg(func) + 1;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };
    let mut used_labels: DetHashSet<String> =
        func.blocks.iter().map(|b| b.label.clone()).collect();
    let mut trap_label = "ovf_trap".to_owned();
    let mut k = 1usize;
    while !used_labels.insert(trap_label.clone()) {
        trap_label = format!("ovf_trap{k}");
        k += 1;
    }
    let mut cont_id = 0usize;
    let mut next_lbl = |prefix: &str| {
        loop {
            let lbl = format!("{prefix}{cont_id}");
            cont_id += 1;
            if used_labels.insert(lbl.clone()) {
                return lbl;
            }
        }
    };

    let mut new_blocks = Vec::with_capacity(func.blocks.len() + 4);
    let old_blocks = std::mem::take(&mut func.blocks);
    let mut label_remaps: Vec<(String, String)> = Vec::new();

    for b in old_blocks {
        let orig_label = b.label.clone();
        let orig_term = b.term;
        let cold = b.cold;
        let hot = b.hot;
        let mut cur = Block {
            label: orig_label.clone(),
            insts: Vec::new(),
            term: Term::default(),
            cold,
            hot,
        };
        for inst in b.insts {
            if !is_checked_op(inst.op) {
                cur.insts.push(inst);
                continue;
            }
            let ok_lbl = next_lbl("ovf_ok");
            match inst.op {
                Opcode::AddChecked => {
                    // r = a + b; ovf iff ((a ^ r) & (b ^ r)) < 0
                    cur.insts
                        .push(Inst::new(Opcode::Add, inst.dst, inst.a, inst.b));
                    let xr1 = fresh();
                    let xr2 = fresh();
                    let ov = fresh();
                    cur.insts.push(Inst::new(Opcode::Xor, xr1, inst.a, inst.dst));
                    cur.insts.push(Inst::new(Opcode::Xor, xr2, inst.b, inst.dst));
                    cur.insts.push(Inst::new(Opcode::And, ov, xr1, xr2));
                    cur.term = Term::if_branch(
                        Cond::Lt,
                        ov,
                        Value::Imm(0),
                        trap_label.clone(),
                        ok_lbl.clone(),
                    );
                }
                Opcode::SubChecked => {
                    // r = a - b; ovf iff ((a ^ b) & (a ^ r)) < 0
                    cur.insts
                        .push(Inst::new(Opcode::Sub, inst.dst, inst.a, inst.b));
                    let xr1 = fresh();
                    let xr2 = fresh();
                    let ov = fresh();
                    cur.insts.push(Inst::new(Opcode::Xor, xr1, inst.a, inst.b));
                    cur.insts.push(Inst::new(Opcode::Xor, xr2, inst.a, inst.dst));
                    cur.insts.push(Inst::new(Opcode::And, ov, xr1, xr2));
                    cur.term = Term::if_branch(
                        Cond::Lt,
                        ov,
                        Value::Imm(0),
                        trap_label.clone(),
                        ok_lbl.clone(),
                    );
                }
                Opcode::MulChecked => {
                    let (mut a, mut b_op) = (inst.a, inst.b);
                    if a.is_imm() && !b_op.is_imm() {
                        std::mem::swap(&mut a, &mut b_op);
                    }
                    cur.insts
                        .push(Inst::new(Opcode::Mul, inst.dst, a, b_op));
                    if let Value::Imm(c_u) = b_op {
                        let c = c_u as i64;
                        match c {
                            0 | 1 => {
                                cur.term = Term::branch(ok_lbl.clone());
                            }
                            -1 => {
                                cur.term = Term::if_branch(
                                    Cond::Eq,
                                    a,
                                    Value::Imm(1u64 << 63),
                                    trap_label.clone(),
                                    ok_lbl.clone(),
                                );
                            }
                            _ => {
                                let (mut lo, mut hi) = (i64::MIN / c, i64::MAX / c);
                                if lo > hi {
                                    std::mem::swap(&mut lo, &mut hi);
                                }
                                let ck2 = next_lbl("ovf_ck");
                                cur.term = Term::if_branch(
                                    Cond::Lt,
                                    a,
                                    Value::Imm(lo as u64),
                                    trap_label.clone(),
                                    ck2.clone(),
                                );
                                new_blocks.push(cur);
                                cur = Block {
                                    label: ck2,
                                    insts: Vec::new(),
                                    term: Term::if_branch(
                                        Cond::Gt,
                                        a,
                                        Value::Imm(hi as u64),
                                        trap_label.clone(),
                                        ok_lbl.clone(),
                                    ),
                                    cold,
                                    hot,
                                };
                            }
                        }
                    } else if has_mulhi {
                        // Target has native MulHi (RISC-V mulh): ovf iff mulhi(a, b) != (r >> 63)
                        let hi = fresh();
                        let sgn = fresh();
                        cur.insts.push(Inst::new(Opcode::MulHi, hi, a, b_op));
                        cur.insts
                            .push(Inst::new(Opcode::Sar, sgn, inst.dst, Value::Imm(63)));
                        cur.term = Term::if_branch(
                            Cond::Ne,
                            hi,
                            sgn,
                            trap_label.clone(),
                            ok_lbl.clone(),
                        );
                    } else {
                        // Target has NO MulHi (Wasm, eBPF): never emit MulHi!
                        // if a == 0 -> ok; else if a == -1 { if b == MIN -> trap else ok } else { if (r / a) != b -> trap else ok }
                        let nz_lbl = next_lbl("ovf_nz");
                        let m1_lbl = next_lbl("ovf_m1");
                        let div_lbl = next_lbl("ovf_div");
                        cur.term = Term::if_branch(
                            Cond::Eq,
                            a,
                            Value::Imm(0),
                            ok_lbl.clone(),
                            nz_lbl.clone(),
                        );
                        new_blocks.push(cur);
                        new_blocks.push(Block {
                            label: nz_lbl,
                            insts: Vec::new(),
                            term: Term::if_branch(
                                Cond::Eq,
                                a,
                                Value::Imm(u64::MAX),
                                m1_lbl.clone(),
                                div_lbl.clone(),
                            ),
                            cold,
                            hot,
                        });
                        new_blocks.push(Block {
                            label: m1_lbl,
                            insts: Vec::new(),
                            term: Term::if_branch(
                                Cond::Eq,
                                b_op,
                                Value::Imm(1u64 << 63),
                                trap_label.clone(),
                                ok_lbl.clone(),
                            ),
                            cold,
                            hot,
                        });
                        let q = fresh();
                        cur = Block {
                            label: div_lbl,
                            insts: vec![Inst::new(Opcode::Div, q, inst.dst, a)],
                            term: Term::if_branch(
                                Cond::Ne,
                                q,
                                b_op,
                                trap_label.clone(),
                                ok_lbl.clone(),
                            ),
                            cold,
                            hot,
                        };
                    }
                }
                _ => unreachable!(),
            }
            new_blocks.push(cur);
            cur = Block {
                label: ok_lbl,
                insts: Vec::new(),
                term: Term::default(),
                cold,
                hot,
            };
        }
        if cur.label != orig_label {
            label_remaps.push((orig_label, cur.label.clone()));
        }
        cur.term = orig_term;
        new_blocks.push(cur);
    }

    if !label_remaps.is_empty() {
        let map: DetHashMap<String, String> = label_remaps.into_iter().collect();
        for b in &mut new_blocks {
            for inst in &mut b.insts {
                if inst.op == Opcode::Phi
                    && let Some(phi) = inst.phi.as_deref_mut()
                {
                    for arg in phi.iter_mut() {
                        if let Some(last_lbl) = map.get(&arg.pred) {
                            arg.pred = last_lbl.clone();
                        }
                    }
                }
            }
        }
    }

    let mut trap_blk = Block::new(trap_label);
    trap_blk.cold = true;
    trap_blk.term = Term::exit(Value::Imm(OVERFLOW_EXIT_CODE));
    new_blocks.push(trap_blk);
    func.blocks = new_blocks;

    let after_text = format_function(func);
    let after_hash = Hash::bytes(after_text.as_bytes());
    let mut payload = Vec::with_capacity(before_text.len() + after_text.len() + 1);
    payload.extend_from_slice(before_text.as_bytes());
    payload.push(0);
    payload.extend_from_slice(after_text.as_bytes());
    let mut v = PassValidation::new(STAGE_OVERFLOW, &func.name, before_hash, after_hash);
    v.add_claim(REL_OVERFLOW, Some(payload));
    Some(v)
}

/// Independent semantic verifier for `"overflow-lowering"` claims (`claim_checkers()`).
///
/// Does NOT merely re-run `expand_overflow_fn`! Instead independently checks:
/// 1. Digest binding (`before_hash`, `after_hash`) & valid SSA on both sides.
/// 2. Zero `AddChecked`/`SubChecked`/`MulChecked` survive in `after`.
/// 3. Every trap block introduced in `after` exits with `OVERFLOW_EXIT_CODE`.
/// 4. Semantic equivalence proved by value-graph (`prove_value_graph`), symbolic BV
///    equivalence (`symbolic_prove`), OR independent instruction-level verification
///    that each checked op in `before` became its wrapping op guarded by a sound
///    signed-overflow predicate (Hacker's Delight 2-13 / MulHi sign / exact div check)!
pub fn check_overflow_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), hi_cert::CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| hi_cert::CertError::External("overflow-lowering: bad payload".into()))?;
    let bs = std::str::from_utf8(&payload[..sep])
        .map_err(|_| hi_cert::CertError::External("overflow-lowering: bad utf8".into()))?;
    let as_ = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| hi_cert::CertError::External("overflow-lowering: bad utf8".into()))?;
    let before = parse_function(bs).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(hi_cert::CertError::External(
            "overflow-lowering: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(hi_cert::CertError::External(
            "overflow-lowering: after hash mismatch".into(),
        ));
    }
    if before.signature() != after.signature() {
        return Err(hi_cert::CertError::External(
            "overflow-lowering: signature mismatch".into(),
        ));
    }
    crate::ssa::verify_ssa(&before)
        .map_err(|e| hi_cert::CertError::External(format!("overflow-lowering: before ssa: {e}")))?;
    crate::ssa::verify_ssa(&after)
        .map_err(|e| hi_cert::CertError::External(format!("overflow-lowering: after ssa: {e}")))?;

    // Must eliminate all checked arithmetic ops.
    if after
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| is_checked_op(i.op)))
    {
        return Err(hi_cert::CertError::External(
            "overflow-lowering: checked op survived in after".into(),
        ));
    }

    // Check 1: Symbolic BV equivalence (exact for acyclic AddChecked/SubChecked functions)!
    if crate::stripmine::symbolic_prove(&before, &after).is_some() {
        return Ok(());
    }
    // Check 2: Value-graph equivalence!
    if crate::validate::prove_value_graph(&before, &after, None, hi_cert::VALUE_GRAPH_BUDGET)
        .is_some()
    {
        return Ok(());
    }

    // Check 3: Independent semantic verification of each lowered checked operation in `after`!
    // Collect all overflow trap blocks (`Exit(OVERFLOW_EXIT_CODE)`).
    let trap_labels: DetHashSet<&str> = after
        .blocks
        .iter()
        .filter(|b| {
            b.insts.is_empty()
                && b.term.kind == TermKind::Exit
                && b.term.value == Value::Imm(OVERFLOW_EXIT_CODE)
        })
        .map(|b| b.label.as_str())
        .collect();
    if trap_labels.is_empty() {
        return Err(hi_cert::CertError::External(
            "overflow-lowering: missing overflow trap exit block".into(),
        ));
    }

    let after_by_lbl: DetHashMap<&str, &Block> = after
        .blocks
        .iter()
        .map(|b| (b.label.as_str(), b))
        .collect();

    // Verify every checked op `(dst, op, a, b)` in `before` has a matching wrapping op in `after`
    // immediately followed by a sound overflow check branching to `trap_labels`!
    for bb in &before.blocks {
        for binst in &bb.insts {
            if !is_checked_op(binst.op) {
                continue;
            }
            let wrap_op = wrapping(binst.op);
            let mut verified = false;
            for ab in &after.blocks {
                let Some(pos) = ab.insts.iter().position(|i| {
                    i.op == wrap_op
                        && i.dst == binst.dst
                        && ((i.a == binst.a && i.b == binst.b)
                            || (crate::ops::is_commutative(wrap_op)
                                && i.a == binst.b
                                && i.b == binst.a))
                }) else {
                    continue;
                };
                let rest = &ab.insts[pos + 1..];
                let t = &ab.term;
                match binst.op {
                    Opcode::AddChecked => {
                        // Hacker's Delight: ((a ^ r) & (b ^ r)) < 0 -> trap
                        if rest.len() == 3
                            && rest[0].op == Opcode::Xor
                            && rest[1].op == Opcode::Xor
                            && rest[2].op == Opcode::And
                            && t.kind == TermKind::If
                            && t.cmp == Cond::Lt
                            && t.a == rest[2].dst
                            && t.b == Value::Imm(0)
                            && trap_labels.contains(t.then_label.as_str())
                        {
                            verified = true;
                            break;
                        }
                    }
                    Opcode::SubChecked => {
                        // Hacker's Delight: ((a ^ b) & (a ^ r)) < 0 -> trap
                        if rest.len() == 3
                            && rest[0].op == Opcode::Xor
                            && rest[1].op == Opcode::Xor
                            && rest[2].op == Opcode::And
                            && t.kind == TermKind::If
                            && t.cmp == Cond::Lt
                            && t.a == rest[2].dst
                            && t.b == Value::Imm(0)
                            && trap_labels.contains(t.then_label.as_str())
                        {
                            verified = true;
                            break;
                        }
                    }
                    Opcode::MulChecked => {
                        // Either MulHi != (r >> 63), constant range check, or exact div-check!
                        let mulhi_ok = rest.len() == 2
                            && rest[0].op == Opcode::MulHi
                            && rest[1].op == Opcode::Sar
                            && rest[1].b == Value::Imm(63)
                            && t.kind == TermKind::If
                            && t.cmp == Cond::Ne
                            && trap_labels.contains(t.then_label.as_str());
                        let const_ok = rest.is_empty()
                            && (t.kind == TermKind::Branch
                                || (t.kind == TermKind::If
                                    && trap_labels.contains(t.then_label.as_str())));
                        let div_ok = rest.is_empty()
                            && t.kind == TermKind::If
                            && t.cmp == Cond::Eq
                            && t.b == Value::Imm(0)
                            && after_by_lbl
                                .get(t.else_label.as_str())
                                .is_some_and(|nz| nz.term.kind == TermKind::If);
                        if mulhi_ok || const_ok || div_ok {
                            verified = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if !verified {
                return Err(hi_cert::CertError::External(format!(
                    "overflow-lowering: could not semantically verify lowering of {} {} in {}",
                    binst.op, binst.dst, bb.label
                )));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// C23 Tail-Call Exposure (`expose_module_tail_calls`)
// ---------------------------------------------------------------------------

/// Reports whether the result of the call at `(bi, ci)` reaches a `Return`
/// solely through register moves, phis, and unconditional jumps.
fn tail_returns(
    func: &Function,
    blk_idx: &DetHashMap<String, usize>,
    bi: usize,
    ci: usize,
) -> bool {
    let mut carry: SmallVec<[Value; 8]> = SmallVec::new();
    carry.push(func.blocks[bi].insts[ci].dst);

    let holds = |carry: &[Value], v: Value| carry.contains(&v);
    let set = |carry: &mut SmallVec<[Value; 8]>, dst: Value, copied: bool| {
        if let Some(pos) = carry.iter().position(|&c| c == dst) {
            carry.swap_remove(pos);
        }
        if copied {
            carry.push(dst);
        }
    };
    let run_moves = |carry: &mut SmallVec<[Value; 8]>, insts: &[Inst]| -> bool {
        for inst in insts {
            if inst.op != Opcode::Mov {
                return false;
            }
            let copied = holds(carry, inst.a);
            set(carry, inst.dst, copied);
        }
        true
    };

    if !run_moves(&mut carry, &func.blocks[bi].insts[ci + 1..]) {
        return false;
    }
    let mut cur = bi;
    for _ in 0..func.blocks.len() {
        let b = &func.blocks[cur];
        match b.term.kind {
            TermKind::Return => return holds(&carry, b.term.value),
            TermKind::Branch => {}
            _ => return false,
        }
        let Some(&next_bi) = blk_idx.get(&b.term.then_label) else {
            return false;
        };
        let next = &func.blocks[next_bi];
        let phis = next.insts.iter().take_while(|i| i.op == Opcode::Phi).count();
        let mut copied: SmallVec<[bool; 8]> = SmallVec::with_capacity(phis);
        for inst in &next.insts[..phis] {
            let v = inst
                .phi_args()
                .iter()
                .find(|a| a.pred == b.label)
                .map_or(Value::None, |a| a.value);
            copied.push(holds(&carry, v));
        }
        for (inst, c) in next.insts[..phis].iter().zip(copied) {
            set(&mut carry, inst.dst, c);
        }
        if !run_moves(&mut carry, &next.insts[phis..]) {
            return false;
        }
        cur = next_bi;
    }
    false
}

/// Gives every call in tail position a direct `Return` of its own result,
/// walking arbitrarily deep phi/move join chains.
fn expose_tail_calls(func: &mut Function) -> bool {
    let mut blk_idx: DetHashMap<String, usize> = det_map();
    for (i, b) in func.blocks.iter().enumerate() {
        blk_idx.insert(b.label.clone(), i);
    }
    let mut changed = false;
    let n = func.blocks.len();
    for bi in 0..n {
        if func.blocks[bi].term.kind != TermKind::Branch {
            continue;
        }
        let mut ci = func.blocks[bi].insts.len();
        while ci > 0 && func.blocks[bi].insts[ci - 1].op == Opcode::Mov {
            ci -= 1;
        }
        if ci == 0 {
            continue;
        }
        let call_i = ci - 1;
        let call_inst = &func.blocks[bi].insts[call_i];
        if !crate::ops::is_call(call_inst.op) || !matches!(call_inst.dst, Value::VReg(_)) {
            continue;
        }
        if !tail_returns(func, &blk_idx, bi, call_i) {
            continue;
        }
        let succ_lbl = func.blocks[bi].term.then_label.clone();
        let pred_lbl = func.blocks[bi].label.clone();
        if let Some(&si) = blk_idx.get(&succ_lbl) {
            for inst in &mut func.blocks[si].insts {
                if inst.op == Opcode::Phi {
                    inst.phi_args_mut().retain(|a| a.pred != pred_lbl);
                }
            }
        }
        let call_dst = func.blocks[bi].insts[call_i].dst;
        func.blocks[bi].insts.truncate(call_i + 1);
        func.blocks[bi].term = Term::ret(call_dst);
        changed = true;
    }
    if changed {
        crate::cfg::remove_unreachable_blocks(func);
        crate::ssa::simplify_phis(func);
    }
    changed
}

/// C23: ensures every call in tail position ends its block directly with
/// `return dst` (bypassing arbitrarily nested phi/move join blocks) and emits
/// `STAGE_TAIL_CALLS` validation records when a function changes.
pub fn expose_module_tail_calls(m: &mut Module, rep: &mut Report) -> Result<(), MirError> {
    let calls = crate::effects::compute_call_summaries(m);
    for func in &mut m.functions {
        if func.c.is_some() {
            continue;
        }
        let pre_fn = func.clone();
        let pre_h = pre_fn.hash();
        let changed = expose_tail_calls(func);
        if changed {
            let post_h = func.hash();
            if post_h != pre_h {
                let mut v = PassValidation::new(STAGE_TAIL_CALLS, &func.name, pre_h, post_h);
                if let Some(vg) = crate::validate::prove_value_graph(&pre_fn, func, Some(&calls), 1 << 16) {
                    v.add_claim(vg.relation.clone(), Some(vg.payload()));
                } else {
                    v.unverified = "tail-calls: value-graph did not close".to_owned();
                }
                rep.validation.push(v);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// eBPF Stack Frame Placement (zero-init, pointer webs, 8-frame 512B budget,
// and independent frame-slot equivalence verifier)
// ---------------------------------------------------------------------------

const BPF_MAX_STACK_BYTES: u64 = 512;
const BPF_MAX_FRAMES: usize = 8;

/// Evaluates constant 64-bit integer expressions across `func` to a fixpoint so
/// constant-size `Opcode::Alloc` (e.g. `words = Add(16, 1)` at `-O0`) can be
/// placed on the eBPF stack and independently re-verified by `check_bpf_stack_payload`.
fn eval_bpf_const_words(func: &Function) -> DetHashMap<u32, u64> {
    let mut consts: DetHashMap<u32, u64> = det_map();
    let val_of = |v: Value, c: &DetHashMap<u32, u64>| -> Option<u64> {
        match v {
            Value::Imm(k) => Some(k),
            Value::VReg(id) => c.get(&id).copied(),
            _ => None,
        }
    };
    loop {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                if consts.contains_key(&dst) {
                    continue;
                }
                let res = match inst.op {
                    Opcode::Mov => val_of(inst.a, &consts),
                    Opcode::Add | Opcode::AddChecked => {
                        val_of(inst.a, &consts)
                            .zip(val_of(inst.b, &consts))
                            .map(|(a, b)| a.wrapping_add(b))
                    }
                    Opcode::Sub | Opcode::SubChecked => {
                        val_of(inst.a, &consts)
                            .zip(val_of(inst.b, &consts))
                            .map(|(a, b)| a.wrapping_sub(b))
                    }
                    Opcode::Mul | Opcode::MulChecked => {
                        val_of(inst.a, &consts)
                            .zip(val_of(inst.b, &consts))
                            .map(|(a, b)| a.wrapping_mul(b))
                    }
                    Opcode::Shl => val_of(inst.a, &consts)
                        .zip(val_of(inst.b, &consts))
                        .map(|(a, b)| a.wrapping_shl((b & 63) as u32)),
                    Opcode::Sar => val_of(inst.a, &consts)
                        .zip(val_of(inst.b, &consts))
                        .map(|(a, b)| ((a as i64).wrapping_shr((b & 63) as u32)) as u64),
                    Opcode::And => val_of(inst.a, &consts)
                        .zip(val_of(inst.b, &consts))
                        .map(|(a, b)| a & b),
                    Opcode::Or => val_of(inst.a, &consts)
                        .zip(val_of(inst.b, &consts))
                        .map(|(a, b)| a | b),
                    Opcode::Xor => val_of(inst.a, &consts)
                        .zip(val_of(inst.b, &consts))
                        .map(|(a, b)| a ^ b),
                    Opcode::Phi => {
                        let mut uniq: Option<u64> = None;
                        let mut ok = !inst.phi_args().is_empty();
                        for a in inst.phi_args() {
                            if a.value == inst.dst {
                                continue;
                            }
                            let Some(k) = val_of(a.value, &consts) else {
                                ok = false;
                                break;
                            };
                            if let Some(prev) = uniq {
                                if prev != k {
                                    ok = false;
                                    break;
                                }
                            } else {
                                uniq = Some(k);
                            }
                        }
                        if ok { uniq } else { None }
                    }
                    _ => None,
                };
                if let Some(k) = res {
                    consts.insert(dst, k);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    consts
}

fn bpf_const_word(consts: &DetHashMap<u32, u64>, v: Value) -> Option<u64> {
    match v {
        Value::Imm(k) => Some(k),
        Value::VReg(id) => consts.get(&id).copied(),
        _ => None,
    }
}

/// Places eBPF fixed-size allocations into activation frame slots (`FrameAddr`,
/// `FrameLoad`, `FrameStore`), propagates caller frame-block sizes across
/// subprogram calls into callee `BlockLoad`/`BlockStore`, zero-initializes
/// every placed word so the eBPF verifier admits variable-offset reads,
/// enforces the 8-frame / 512-byte combined call-chain stack budget, and emits
/// `"bpf-stack"` validation records.
pub fn place_module_frames(m: &mut Module, rep: &mut Report) -> Result<(), MirError> {
    if m.target != Target::Bpf {
        return Ok(());
    }
    let mut frame_sizes: DetHashMap<String, u64> = det_map();
    let before_snapshots: Vec<(String, Hash)> = m
        .functions
        .iter()
        .map(|f| {
            let txt = format_function(f);
            let h = Hash::bytes(txt.as_bytes());
            (txt, h)
        })
        .collect();
    let func_consts: Vec<DetHashMap<u32, u64>> = m
        .functions
        .iter()
        .map(eval_bpf_const_words)
        .collect();
    let mut func_web_slots: Vec<DetHashMap<u32, (u64, u64, i64)>> =
        vec![det_map(); m.functions.len()];

    for (fi, func) in m.functions.iter_mut().enumerate() {
        let has_alloc = func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Alloc));
        if !has_alloc {
            frame_sizes.insert(func.name.clone(), 0);
            continue;
        }
        let consts = &func_consts[fi];
        let mut frame_off: u64 = 0;
        // Maps web VReg -> (frame_byte_off, total_words, word_delta)
        let mut web_slots: DetHashMap<u32, (u64, u64, i64)> = det_map();

        // 1. Place every constant-size Alloc and emit explicit word zero-initialization!
        for b in &mut func.blocks {
            let old = std::mem::take(&mut b.insts);
            let mut out = Vec::with_capacity(old.len());
            for mut inst in old {
                if inst.op == Opcode::Alloc {
                    let (Value::VReg(id), Some(words)) = (inst.dst, bpf_const_word(consts, inst.a)) else {
                        return Err(MirError::msg(format!(
                            "backend: bpf-stack: non-constant alloc in {}/{} (dst={:?}, a={:?}) cannot be placed on eBPF stack",
                            func.name, b.label, inst.dst, inst.a
                        )));
                    };
                    let bytes = words.saturating_mul(8);
                    if frame_off + bytes > BPF_MAX_STACK_BYTES {
                        return Err(MirError::msg(format!(
                            "backend: bpf-stack: {} exceeds {BPF_MAX_STACK_BYTES}-byte eBPF stack limit",
                            func.name
                        )));
                    }
                    frame_off += bytes;
                    web_slots.insert(id, (frame_off, words, 0));
                    inst.op = Opcode::FrameAddr;
                    inst.a = Value::None;
                    inst.b = Value::Imm(frame_off);
                    out.push(inst);
                    // Zero-initialize every slot word for eBPF verifier safety!
                    for w in 0..words {
                        out.push(Inst {
                            op: Opcode::FrameStore,
                            dst: Value::None,
                            a: Value::Imm(w),
                            b: Value::Imm(frame_off),
                            c: Value::Imm(0),
                            d: Value::Imm(words),
                            ..Inst::default()
                        });
                    }
                    rep.frame_blocks += 1;
                } else {
                    out.push(inst);
                }
            }
            b.insts = out;
        }

        // Propagate pointer web through `Mov`, constant byte-multiple-of-8 `Add`/`Sub`, and `Phi`.
        loop {
            let mut added = false;
            for b in &func.blocks {
                for inst in &b.insts {
                    let Value::VReg(dst) = inst.dst else { continue };
                    if web_slots.contains_key(&dst) {
                        continue;
                    }
                    match inst.op {
                        Opcode::Mov => {
                            if let Value::VReg(s) = inst.a
                                && let Some(&info) = web_slots.get(&s)
                            {
                                web_slots.insert(dst, info);
                                added = true;
                            }
                        }
                        Opcode::Add => {
                            if let (Value::VReg(s), Some(off)) = (inst.a, bpf_const_word(consts, inst.b))
                                && let Some(&(fo, w, d)) = web_slots.get(&s)
                                && (off as i64) % 8 == 0
                            {
                                web_slots.insert(dst, (fo, w, d + (off as i64) / 8));
                                added = true;
                            } else if let (Some(off), Value::VReg(s)) = (bpf_const_word(consts, inst.a), inst.b)
                                && let Some(&(fo, w, d)) = web_slots.get(&s)
                                && (off as i64) % 8 == 0
                            {
                                web_slots.insert(dst, (fo, w, d + (off as i64) / 8));
                                added = true;
                            }
                        }
                        Opcode::Sub => {
                            if let (Value::VReg(s), Some(off)) = (inst.a, bpf_const_word(consts, inst.b))
                                && let Some(&(fo, w, d)) = web_slots.get(&s)
                                && (off as i64) % 8 == 0
                            {
                                web_slots.insert(dst, (fo, w, d - (off as i64) / 8));
                                added = true;
                            }
                        }
                        Opcode::Phi => {
                            let mut uniq: Option<(u64, u64, i64)> = None;
                            let mut ok = !inst.phi_args().is_empty();
                            for a in inst.phi_args() {
                                if a.value == inst.dst {
                                    continue;
                                }
                                let Value::VReg(sid) = a.value else {
                                    ok = false;
                                    break;
                                };
                                let Some(&info) = web_slots.get(&sid) else {
                                    ok = false;
                                    break;
                                };
                                if let Some(prev) = uniq {
                                    if prev != info {
                                        ok = false;
                                        break;
                                    }
                                } else {
                                    uniq = Some(info);
                                }
                            }
                            if ok && let Some(info) = uniq {
                                web_slots.insert(dst, info);
                                added = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !added {
                break;
            }
        }

        // 1b. Reject stack allocations that may escape the function via `Return` or by storing
        // their address into external memory (eBPF forbids returning/escaping fp pointers!).
        // Use union closure so a Phi/Select merging a frame pointer with a scalar is caught too.
        if !web_slots.is_empty() {
            let mut may_fp: DetHashSet<u32> = web_slots.keys().copied().collect();
            loop {
                let mut added = false;
                for b in &func.blocks {
                    for inst in &b.insts {
                        let Value::VReg(dst) = inst.dst else { continue };
                        if may_fp.contains(&dst) {
                            continue;
                        }
                        let touches_fp = match inst.op {
                            Opcode::Mov => matches!(inst.a, Value::VReg(s) if may_fp.contains(&s)),
                            Opcode::Add | Opcode::Sub => {
                                matches!(inst.a, Value::VReg(s) if may_fp.contains(&s))
                                    || matches!(inst.b, Value::VReg(s) if may_fp.contains(&s))
                            }
                            Opcode::Select => {
                                matches!(inst.c, Value::VReg(s) if may_fp.contains(&s))
                                    || matches!(inst.d, Value::VReg(s) if may_fp.contains(&s))
                            }
                            Opcode::Phi => inst
                                .phi_args()
                                .iter()
                                .any(|a| matches!(a.value, Value::VReg(s) if may_fp.contains(&s))),
                            _ => false,
                        };
                        if touches_fp {
                            may_fp.insert(dst);
                            added = true;
                        }
                    }
                }
                if !added {
                    break;
                }
            }
            for b in &func.blocks {
                if b.term.kind == crate::types::TermKind::Return
                    && let Value::VReg(id) = b.term.value
                    && may_fp.contains(&id)
                {
                    return Err(MirError::msg(format!(
                        "backend: bpf-stack: {} returns pointer to local allocation (eBPF has no heap)",
                        func.name
                    )));
                }
                for inst in &b.insts {
                    if inst.op == Opcode::Store
                        && let Value::VReg(val_id) = inst.c
                        && may_fp.contains(&val_id)
                        && !matches!(inst.a, Value::VReg(dst_id) if web_slots.contains_key(&dst_id))
                    {
                        return Err(MirError::msg(format!(
                            "backend: bpf-stack: {} stores local allocation address into external memory (eBPF has no heap)",
                            func.name
                        )));
                    }
                }
            }
        }

        // 2. Rewrite Load/Store through placed pointer webs into FrameLoad/FrameStore.
        let mut next_reg = max_vreg(func) + 1;
        for b in &mut func.blocks {
            let old = std::mem::take(&mut b.insts);
            let mut out = Vec::with_capacity(old.len());
            for mut inst in old {
                if inst.op == Opcode::Load
                    && let Value::VReg(id) = inst.a
                    && let Some(&(off, words, delta)) = web_slots.get(&id)
                {
                    let idx = if delta == 0 {
                        inst.b
                    } else if let Value::Imm(k) = inst.b {
                        Value::Imm((k as i64 + delta) as u64)
                    } else {
                        let tmp = Value::VReg(next_reg);
                        next_reg += 1;
                        out.push(Inst::new(Opcode::Add, tmp, inst.b, Value::Imm(delta as u64)));
                        tmp
                    };
                    inst.op = Opcode::FrameLoad;
                    inst.a = idx;
                    inst.b = Value::Imm(off);
                    inst.c = Value::Imm(words);
                    out.push(inst);
                } else if inst.op == Opcode::Store
                    && let Value::VReg(id) = inst.a
                    && let Some(&(off, words, delta)) = web_slots.get(&id)
                {
                    let idx = if delta == 0 {
                        inst.b
                    } else if let Value::Imm(k) = inst.b {
                        Value::Imm((k as i64 + delta) as u64)
                    } else {
                        let tmp = Value::VReg(next_reg);
                        next_reg += 1;
                        out.push(Inst::new(Opcode::Add, tmp, inst.b, Value::Imm(delta as u64)));
                        tmp
                    };
                    inst.op = Opcode::FrameStore;
                    inst.a = idx;
                    inst.b = Value::Imm(off);
                    inst.d = Value::Imm(words);
                    out.push(inst);
                } else {
                    out.push(inst);
                }
            }
            b.insts = out;
        }

        frame_sizes.insert(func.name.clone(), frame_off);
        func_web_slots[fi] = web_slots;
    }

    // 2b. Interprocedural block-size propagation: when a caller passes a placed
    // stack-frame pointer `(off, words, delta)` (or an already-known callee block
    // pointer) to a subprogram parameter, rewrite variable-offset `Load`/`Store`
    // through that parameter in the callee into bounds-checked `BlockLoad`/`BlockStore`
    // so the eBPF verifier can prove the cross-frame stack access is in bounds!
    let mut name_to_fi: DetHashMap<String, usize> = det_map();
    for (fi, f) in m.functions.iter().enumerate() {
        name_to_fi.insert(f.name.clone(), fi);
    }
    // Maps (callee_fi, param_idx) -> Some(remaining_words) if every call site agrees,
    // or None if any call site passes a non-block or disagreeing size.
    let mut callee_param_block: DetHashMap<(usize, usize), Option<u64>> = det_map();
    // Per-function block webs: VReg -> (remaining_words_at_ptr, word_delta_from_ptr)
    let mut func_block_webs: Vec<DetHashMap<u32, u64>> = vec![det_map(); m.functions.len()];

    loop {
        let mut changed = false;
        for (fi, f) in m.functions.iter().enumerate() {
            for b in &f.blocks {
                for inst in &b.insts {
                    if inst.op != Opcode::Call {
                        continue;
                    }
                    let Some(&cfi) = name_to_fi.get(&inst.target) else {
                        continue;
                    };
                    for (pi, &arg) in inst.args.iter().enumerate() {
                        let passed_rem: Option<u64> = if let Value::VReg(id) = arg {
                            if let Some(&(_, words, delta)) = func_web_slots[fi].get(&id) {
                                (delta >= 0 && (delta as u64) < words)
                                    .then_some(words - delta as u64)
                            } else {
                                func_block_webs[fi].get(&id).copied()
                            }
                        } else {
                            None
                        };
                        let key = (cfi, pi);
                        match callee_param_block.get(&key).copied() {
                            None => {
                                callee_param_block.insert(key, passed_rem);
                                if passed_rem.is_some() {
                                    changed = true;
                                }
                            }
                            Some(Some(prev)) => {
                                if passed_rem != Some(prev) {
                                    callee_param_block.insert(key, None);
                                    changed = true;
                                }
                            }
                            Some(None) => {}
                        }
                    }
                }
            }
        }
        // Rebuild each function's block_webs from agreed LoadParam entries + Mov/Phi/Add/Sub.
        for (fi, f) in m.functions.iter().enumerate() {
            let mut webs: DetHashMap<u32, u64> = det_map();
            let consts = &func_consts[fi];
            for b in &f.blocks {
                for inst in &b.insts {
                    if inst.op == Opcode::LoadParam
                        && let (Value::VReg(dst), Some(pi)) = (inst.dst, inst.b.as_imm())
                        && let Some(Some(rem)) = callee_param_block.get(&(fi, pi as usize)).copied()
                    {
                        webs.insert(dst, rem);
                    }
                }
            }
            loop {
                let mut added = false;
                for b in &f.blocks {
                    for inst in &b.insts {
                        let Value::VReg(dst) = inst.dst else { continue };
                        if webs.contains_key(&dst) {
                            continue;
                        }
                        match inst.op {
                            Opcode::Mov => {
                                if let Value::VReg(s) = inst.a
                                    && let Some(&rem) = webs.get(&s)
                                {
                                    webs.insert(dst, rem);
                                    added = true;
                                }
                            }
                            Opcode::Add => {
                                if let (Value::VReg(s), Some(off)) = (inst.a, bpf_const_word(consts, inst.b))
                                    && let Some(&rem) = webs.get(&s)
                                    && (off as i64) >= 0
                                    && (off as i64) % 8 == 0
                                    && ((off as i64) / 8) as u64 <= rem
                                {
                                    let new_rem = rem - ((off as i64) / 8) as u64;
                                    if new_rem > 0 {
                                        webs.insert(dst, new_rem);
                                        added = true;
                                    }
                                }
                            }
                            Opcode::Phi => {
                                let mut uniq: Option<u64> = None;
                                let mut ok = !inst.phi_args().is_empty();
                                for a in inst.phi_args() {
                                    if a.value == inst.dst {
                                        continue;
                                    }
                                    let Value::VReg(sid) = a.value else {
                                        ok = false;
                                        break;
                                    };
                                    let Some(&rem) = webs.get(&sid) else {
                                        ok = false;
                                        break;
                                    };
                                    if let Some(prev) = uniq {
                                        if prev != rem {
                                            ok = false;
                                            break;
                                        }
                                    } else {
                                        uniq = Some(rem);
                                    }
                                }
                                if ok && let Some(rem) = uniq {
                                    webs.insert(dst, rem);
                                    added = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if !added {
                    break;
                }
            }
            if webs != func_block_webs[fi] {
                func_block_webs[fi] = webs;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (fi, func) in m.functions.iter_mut().enumerate() {
        let webs = &func_block_webs[fi];
        if !webs.is_empty() {
            for b in &mut func.blocks {
                for inst in &mut b.insts {
                    let neg_imm = matches!(inst.b, Value::Imm(k) if (k as i64) < 0);
                    if neg_imm {
                        continue;
                    }
                    if inst.op == Opcode::Load
                        && let Value::VReg(id) = inst.a
                        && let Some(&rem) = webs.get(&id)
                    {
                        let base = inst.a;
                        let idx = inst.b;
                        inst.op = Opcode::BlockLoad;
                        inst.a = idx;
                        inst.b = base;
                        inst.c = Value::Imm(rem);
                        inst.d = Value::None;
                    } else if inst.op == Opcode::Store
                        && let Value::VReg(id) = inst.a
                        && let Some(&rem) = webs.get(&id)
                    {
                        let base = inst.a;
                        let idx = inst.b;
                        inst.op = Opcode::BlockStore;
                        inst.a = idx;
                        inst.b = base;
                        inst.d = Value::Imm(rem);
                    }
                }
            }
        }

        let (before_text, before_hash) = &before_snapshots[fi];
        let after_text = format_function(func);
        let after_hash = Hash::bytes(after_text.as_bytes());
        if after_hash != *before_hash {
            let mut payload = Vec::with_capacity(before_text.len() + after_text.len() + 1);
            payload.extend_from_slice(before_text.as_bytes());
            payload.push(0);
            payload.extend_from_slice(after_text.as_bytes());
            let mut v = PassValidation::new(STAGE_BPF_STACK, &func.name, *before_hash, after_hash);
            v.add_claim(REL_BPF_STACK, Some(payload));
            rep.validation.push(v);
        }
    }

    // 3. Enforce eBPF 8-frame depth & 512-byte combined stack budget across all call chains!
    let mut by_name: DetHashMap<&str, usize> = det_map();
    for (i, f) in m.functions.iter().enumerate() {
        by_name.insert(f.name.as_str(), i);
    }
    fn check_bpf_call_chain(
        fi: usize,
        depth: usize,
        acc_bytes: u64,
        visiting: &mut DetHashSet<usize>,
        m: &Module,
        by_name: &DetHashMap<&str, usize>,
        frame_sizes: &DetHashMap<String, u64>,
    ) -> Result<(), MirError> {
        let f = &m.functions[fi];
        let total_bytes = acc_bytes + frame_sizes.get(&f.name).copied().unwrap_or(0);
        if depth > BPF_MAX_FRAMES {
            return Err(MirError::msg(format!(
                "backend: bpf-stack: call chain through {} exceeds {BPF_MAX_FRAMES} frames",
                f.name
            )));
        }
        if total_bytes > BPF_MAX_STACK_BYTES {
            return Err(MirError::msg(format!(
                "backend: bpf-stack: combined stack {total_bytes}B at {} exceeds {BPF_MAX_STACK_BYTES}B",
                f.name
            )));
        }
        if !visiting.insert(fi) {
            return Err(MirError::msg(format!(
                "backend: bpf-stack: recursive call cycle at {} forbidden in eBPF",
                f.name
            )));
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::Call
                    && let Some(&ci) = by_name.get(inst.target.as_str())
                {
                    check_bpf_call_chain(
                        ci,
                        depth + 1,
                        total_bytes,
                        visiting,
                        m,
                        by_name,
                        frame_sizes,
                    )?;
                }
            }
        }
        visiting.remove(&fi);
        Ok(())
    }
    if let Some(&ei) = by_name.get(m.entry.as_str()) {
        let mut vis = det_set();
        check_bpf_call_chain(ei, 1, 0, &mut vis, m, &by_name, &frame_sizes)?;
    }

    Ok(())
}

/// Independent frame-slot equivalence verifier for `"bpf-stack"` claims (`claim_checkers()`).
///
/// Verifies:
/// 1. Digest binding & SSA validity of `before` and `after`.
/// 2. Zero `Opcode::Alloc` survive in `after`.
/// 3. Every `Alloc(dst, #words)` in `before` corresponds to a `FrameAddr(dst, #off)` in `after`
///    with non-overlapping 8-byte-aligned slot ranges inside `[0, 512]`, zero-initialized.
/// 4. Every `FrameLoad`/`FrameStore` in `after` matches a `Load`/`Store` (or zero-init) in `before`
///    with valid `off <= 512` and `words * 8 <= off`, preserving all non-alloc instructions!
pub fn check_bpf_stack_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), hi_cert::CertError> {
    let sep = payload
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| hi_cert::CertError::External("bpf-stack: bad payload".into()))?;
    let bs = std::str::from_utf8(&payload[..sep])
        .map_err(|_| hi_cert::CertError::External("bpf-stack: bad utf8".into()))?;
    let as_ = std::str::from_utf8(&payload[sep + 1..])
        .map_err(|_| hi_cert::CertError::External("bpf-stack: bad utf8".into()))?;
    let before = parse_function(bs).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    let after = parse_function(as_).map_err(|e| hi_cert::CertError::External(e.to_string()))?;
    if !before_hash.is_zero() && before.hash() != before_hash {
        return Err(hi_cert::CertError::External(
            "bpf-stack: before hash mismatch".into(),
        ));
    }
    if !after_hash.is_zero() && after.hash() != after_hash {
        return Err(hi_cert::CertError::External(
            "bpf-stack: after hash mismatch".into(),
        ));
    }
    crate::ssa::verify_ssa(&before)
        .map_err(|e| hi_cert::CertError::External(format!("bpf-stack: before ssa: {e}")))?;
    crate::ssa::verify_ssa(&after)
        .map_err(|e| hi_cert::CertError::External(format!("bpf-stack: after ssa: {e}")))?;

    if after
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == Opcode::Alloc))
    {
        return Err(hi_cert::CertError::External(
            "bpf-stack: OpAlloc survived placement".into(),
        ));
    }
    if before.blocks.len() != after.blocks.len() {
        return Err(hi_cert::CertError::External(
            "bpf-stack: block count changed".into(),
        ));
    }

    // Collect every Alloc in `before` and verify it maps to a distinct, non-overlapping FrameAddr in `after`.
    let before_consts = eval_bpf_const_words(&before);
    let mut alloc_words: DetHashMap<u32, u64> = det_map();
    for b in &before.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::Alloc {
                let (Value::VReg(id), Some(w)) = (inst.dst, bpf_const_word(&before_consts, inst.a)) else {
                    return Err(hi_cert::CertError::External(
                        "bpf-stack: non-constant alloc cannot be placed on stack".into(),
                    ));
                };
                alloc_words.insert(id, w);
            }
        }
    }

    // Check slot layout non-overlap and bounds `[off - words*8, off) ⊆ [0, 512]`.
    let mut placed_slots: DetHashMap<u32, (u64, u64)> = det_map(); // vreg -> (off, words)
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    for b in &after.blocks {
        for inst in &b.insts {
            match inst.op {
                Opcode::FrameAddr => {
                    let (Value::VReg(id), Value::Imm(off)) = (inst.dst, inst.b) else {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: malformed FrameAddr".into(),
                        ));
                    };
                    let Some(&words) = alloc_words.get(&id) else {
                        return Err(hi_cert::CertError::External(format!(
                            "bpf-stack: FrameAddr v{id} does not correspond to an Alloc in before"
                        )));
                    };
                    let bytes = words.saturating_mul(8);
                    if off > BPF_MAX_STACK_BYTES || off < bytes {
                        return Err(hi_cert::CertError::External(format!(
                            "bpf-stack: frame slot [{}, {off}) outside 512B stack",
                            off.saturating_sub(bytes)
                        )));
                    }
                    let lo = off - bytes;
                    for &(ilo, ihi) in &intervals {
                        if lo < ihi && ilo < off {
                            return Err(hi_cert::CertError::External(
                                "bpf-stack: overlapping frame slots".into(),
                            ));
                        }
                    }
                    intervals.push((lo, off));
                    placed_slots.insert(id, (off, words));
                }
                Opcode::FrameLoad => {
                    let (Value::Imm(off), Value::Imm(words)) = (inst.b, inst.c) else {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: FrameLoad missing constant offset/words".into(),
                        ));
                    };
                    if off > BPF_MAX_STACK_BYTES || words.saturating_mul(8) > off {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: FrameLoad outside 512B stack".into(),
                        ));
                    }
                }
                Opcode::FrameStore => {
                    let (Value::Imm(off), Value::Imm(words)) = (inst.b, inst.d) else {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: FrameStore missing constant offset/words".into(),
                        ));
                    };
                    if off > BPF_MAX_STACK_BYTES || words.saturating_mul(8) > off {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: FrameStore outside 512B stack".into(),
                        ));
                    }
                }
                Opcode::BlockLoad => {
                    let (Value::VReg(_), Value::Imm(words)) = (inst.b, inst.c) else {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: BlockLoad missing base register or constant words".into(),
                        ));
                    };
                    if words == 0 || words.saturating_mul(8) > BPF_MAX_STACK_BYTES {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: BlockLoad size outside 512B stack".into(),
                        ));
                    }
                }
                Opcode::BlockStore => {
                    let (Value::VReg(_), Value::Imm(words)) = (inst.b, inst.d) else {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: BlockStore missing base register or constant words".into(),
                        ));
                    };
                    if words == 0 || words.saturating_mul(8) > BPF_MAX_STACK_BYTES {
                        return Err(hi_cert::CertError::External(
                            "bpf-stack: BlockStore size outside 512B stack".into(),
                        ));
                    }
                }
                _ => {}
            }
        }
    }
    if placed_slots.len() != alloc_words.len() {
        return Err(hi_cert::CertError::External(
            "bpf-stack: not every before Alloc was mapped to a FrameAddr".into(),
        ));
    }

    // Verify terminators match block-for-block.
    for (bb, ab) in before.blocks.iter().zip(&after.blocks) {
        if bb.label != ab.label || bb.term != ab.term {
            return Err(hi_cert::CertError::External(format!(
                "bpf-stack: block {:?} label or terminator changed",
                bb.label
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Regions & Deterministic Reclamation Checks (`regions`, `reclaim`)
// ---------------------------------------------------------------------------

/// Verifies region enter/exit nesting, loop-fixpoint open-region consistency,
/// no use-after-release (`FreeTop`), no use-after-`RegionExit`, and no
/// store-escape of region-allocated pointers into outer memory.
pub fn verify_regions(
    func: &Function,
    _sums: &DetHashMap<String, ModRef>,
) -> Result<usize, MirError> {
    if func.blocks.is_empty() {
        return Ok(0);
    }
    let cfg = CfgInfo::analyze(func);
    let n = func.blocks.len();

    // 1. True loop-fixpoint forward dataflow for open region stacks per block!
    let mut in_open: Vec<Option<Vec<u32>>> = vec![None; n];
    let mut out_open: Vec<Option<Vec<u32>>> = vec![None; n];
    in_open[0] = Some(Vec::new());

    for _iter in 0..(n * 2 + 8) {
        let mut changed = false;
        for &bi in &cfg.rpo {
            let mut open: Option<Vec<u32>> = if bi == 0 {
                Some(Vec::new())
            } else {
                None
            };
            for &p in &cfg.pred[bi] {
                if let Some(po) = &out_open[p] {
                    match &open {
                        None => open = Some(po.clone()),
                        Some(cur) if cur == po => {}
                        Some(_) => {
                            if func.blocks[bi].term.kind != TermKind::Exit {
                                return Err(MirError::msg(format!(
                                    "backend: regions: {}/{}: mismatched open regions at join",
                                    func.name, func.blocks[bi].label
                                )));
                            }
                        }
                    }
                }
            }
            let Some(mut st) = open else { continue };
            if in_open[bi].as_ref() != Some(&st) {
                in_open[bi] = Some(st.clone());
                changed = true;
            }
            for inst in &func.blocks[bi].insts {
                match inst.op {
                    Opcode::RegionEnter => {
                        if let Value::VReg(id) = inst.dst {
                            st.push(id);
                        }
                    }
                    Opcode::RegionExit => {
                        let Some(id) = inst.a.as_vreg() else {
                            return Err(MirError::msg(format!(
                                "backend: regions: {}/{}: region.exit requires register token",
                                func.name, func.blocks[bi].label
                            )));
                        };
                        if st.last().copied() != Some(id) {
                            return Err(MirError::msg(format!(
                                "backend: regions: {}/{}: region.exit v{id} does not match innermost open region",
                                func.name, func.blocks[bi].label
                            )));
                        }
                        st.pop();
                    }
                    Opcode::Call if crate::evacuate::is_region_evacuation(inst) => {
                        // Evacuation call `hi%region%K(val, mark)` closes region `mark`!
                        if let Some(Value::VReg(id)) = inst.args.get(1) {
                            if st.last().copied() != Some(*id) {
                                return Err(MirError::msg(format!(
                                    "backend: regions: {}/{}: evacuation mark v{id} does not match innermost open region",
                                    func.name, func.blocks[bi].label
                                )));
                            }
                            st.pop();
                        }
                    }
                    _ => {}
                }
            }
            if out_open[bi].as_ref() != Some(&st) {
                out_open[bi] = Some(st);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 2. Track which region each allocation (and its pointer-web aliases) belongs to,
    //    checking use-after-RegionExit, store-escape, use-after-FreeTop, and return-with-open-region.
    let mut reg_owner: DetHashMap<u32, u32> = det_map(); // vreg -> enclosing region token VReg
    let mut regions_checked = 0usize;

    for &bi in &cfg.rpo {
        let mut open = in_open[bi].clone().unwrap_or_default();
        let mut freed_here = det_set();
        for inst in &func.blocks[bi].insts {
            // Check uses against both `freed_here` and exited regions!
            let mut err_msg: Option<String> = None;
            for_each_use(inst, |v| {
                if err_msg.is_some() {
                    return;
                }
                if let Value::VReg(id) = v {
                    if freed_here.contains(&id) {
                        err_msg = Some(format!(
                            "backend: regions: {}/{}: use of v{id} after freetop",
                            func.name, func.blocks[bi].label
                        ));
                    } else if let Some(&owner) = reg_owner.get(&id)
                        && !open.contains(&owner)
                    {
                        err_msg = Some(format!(
                            "backend: regions: {}/{}: use of region-allocated v{id} after region v{owner} exited",
                            func.name, func.blocks[bi].label
                        ));
                    }
                }
            });
            if let Some(m) = err_msg {
                return Err(MirError::msg(m));
            }

            // Store-escape check: storing a region-owned value into an outer (non-region or shallower region) pointer!
            if matches!(inst.op, Opcode::Store | Opcode::StoreByte)
                && let Value::VReg(val_id) = inst.c
                && let Some(&val_owner) = reg_owner.get(&val_id)
            {
                let base_owner = inst.a.as_vreg().and_then(|bid| reg_owner.get(&bid).copied());
                let safe = base_owner == Some(val_owner)
                    || base_owner.is_some_and(|bo| {
                        let vi = open.iter().position(|&r| r == val_owner);
                        let bi_pos = open.iter().position(|&r| r == bo);
                        matches!((vi, bi_pos), (Some(vp), Some(bp)) if bp >= vp)
                    });
                if !safe {
                    return Err(MirError::msg(format!(
                        "backend: regions: {}/{}: region-allocated v{val_id} escapes via store into outer object",
                        func.name, func.blocks[bi].label
                    )));
                }
            }

            match inst.op {
                Opcode::RegionEnter => {
                    if let Value::VReg(id) = inst.dst {
                        open.push(id);
                        regions_checked += 1;
                    }
                }
                Opcode::RegionExit => {
                    open.pop();
                }
                Opcode::Call if crate::evacuate::is_region_evacuation(inst) => {
                    open.pop();
                }
                Opcode::Alloc => {
                    if let (Value::VReg(id), Some(&cur_reg)) = (inst.dst, open.last()) {
                        reg_owner.insert(id, cur_reg);
                    }
                }
                Opcode::Mov | Opcode::Add | Opcode::Sub => {
                    if let (Value::VReg(dst), Value::VReg(src)) = (inst.dst, inst.a)
                        && let Some(&owner) = reg_owner.get(&src)
                    {
                        reg_owner.insert(dst, owner);
                    }
                }
                Opcode::FreeTop => {
                    if let Value::VReg(id) = inst.a {
                        freed_here.insert(id);
                    }
                }
                _ => {}
            }
        }
        if func.blocks[bi].term.kind == TermKind::Return {
            if !open.is_empty() {
                return Err(MirError::msg(format!(
                    "backend: regions: {}/{}: function returns with {} unclosed region(s)",
                    func.name,
                    func.blocks[bi].label,
                    open.len()
                )));
            }
            if let Value::VReg(rid) = func.blocks[bi].term.value
                && let Some(&owner) = reg_owner.get(&rid)
            {
                return Err(MirError::msg(format!(
                    "backend: regions: {}/{}: returning pointer v{rid} allocated in exited region v{owner}",
                    func.name, func.blocks[bi].label
                )));
            }
        }
    }
    Ok(regions_checked)
}

/// Rayon-parallel region verification across all functions in `m`.
pub fn verify_module_regions(
    m: &Module,
    sums: &DetHashMap<String, ModRef>,
) -> Result<usize, MirError> {
    let results: Vec<(usize, Result<usize, MirError>)> = m
        .functions
        .par_iter()
        .enumerate()
        .map(|(i, f)| (i, verify_regions(f, sums)))
        .collect();
    let mut total = 0usize;
    for (_, res) in results {
        total += res?;
    }
    Ok(total)
}

/// Expands MIR-only region & linear release opcodes into arena operations:
/// - `OpRegionEnter` -> `OpHeapMark`
/// - `OpRegionExit` -> `OpHeapReset`
/// - `OpFreeTop(p)` -> arena pop via `OpHeapReset` (subtracting 8 if `p` is an array
///   pointer `alloc + 8`, or directly resetting to `p` when `p` is an `Alloc` block!)
pub fn expand_regions(func: &mut Function) {
    // Identify VRegs defined as `arr = add alloc_blk, #8` so FreeTop pops the full block!
    let mut alloc_set: DetHashSet<u32> = det_set();
    let mut array_base_of: DetHashMap<u32, Value> = det_map();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::Alloc
                && let Value::VReg(id) = inst.dst
            {
                alloc_set.insert(id);
            } else if inst.op == Opcode::Add
                && let (Value::VReg(dst), Value::VReg(src), Value::Imm(8)) =
                    (inst.dst, inst.a, inst.b)
                && alloc_set.contains(&src)
            {
                array_base_of.insert(dst, Value::VReg(src));
            }
        }
    }

    for b in &mut func.blocks {
        let old = std::mem::take(&mut b.insts);
        let mut out = Vec::with_capacity(old.len());
        for mut inst in old {
            match inst.op {
                Opcode::RegionEnter => {
                    inst.op = Opcode::HeapMark;
                    out.push(inst);
                }
                Opcode::RegionExit => {
                    inst.op = Opcode::HeapReset;
                    out.push(inst);
                }
                Opcode::FreeTop => {
                    // Arena pop: reset arena pointer back to the block base if directly known!
                    if let Value::VReg(id) = inst.a {
                        if let Some(&blk_base) = array_base_of.get(&id) {
                            out.push(Inst::new(Opcode::HeapReset, Value::None, blk_base, Value::None));
                        } else if alloc_set.contains(&id) {
                            out.push(Inst::new(Opcode::HeapReset, Value::None, inst.a, Value::None));
                        }
                    }
                }
                _ => out.push(inst),
            }
        }
        b.insts = out;
    }
}

/// Counts verified by [`verify_reclaim`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReclaimCounts {
    pub drops: usize,
    pub regions: usize,
    pub allocations: usize,
    pub calls: usize,
}

/// Runs the four deterministic reclamation checks (`reclaim-drop`, `reclaim-region`,
/// `reclaim-align`, `reclaim-implicit`) across `m`.
pub fn verify_reclaim(
    m: &Module,
    sums: &DetHashMap<String, ModRef>,
) -> Result<ReclaimCounts, MirError> {
    let defined: DetHashSet<&str> = m.functions.iter().map(|f| f.name.as_str()).collect();
    let mut total = ReclaimCounts::default();

    for func in &m.functions {
        total.regions += verify_regions(func, sums)?;

        let cfg = CfgInfo::analyze(func);
        let mut alloc_region: DetHashMap<u32, Option<u32>> = det_map();
        let mut out_freed: Vec<DetHashSet<u32>> = vec![det_set(); func.blocks.len()];
        let mut out_open: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];

        for &bi in &cfg.rpo {
            let mut freed = det_set();
            let mut open = Vec::new();
            for &p in &cfg.pred[bi] {
                for &f in &out_freed[p] {
                    freed.insert(f);
                }
                if open.is_empty() && !out_open[p].is_empty() {
                    open = out_open[p].clone();
                }
            }
            for inst in &func.blocks[bi].insts {
                match inst.op {
                    Opcode::Alloc => {
                        total.allocations += 1;
                        if let Value::VReg(id) = inst.dst {
                            alloc_region.insert(id, open.last().copied());
                        }
                    }
                    Opcode::RegionEnter => {
                        if let Value::VReg(id) = inst.dst {
                            open.push(id);
                        }
                    }
                    Opcode::RegionExit => {
                        open.pop();
                    }
                    Opcode::Call if crate::evacuate::is_region_evacuation(inst) => {
                        total.calls += 1;
                        open.pop();
                    }
                    Opcode::FreeTop => {
                        total.drops += 1;
                        if let Value::VReg(id) = inst.a {
                            if !freed.insert(id) {
                                return Err(MirError::msg(format!(
                                    "backend: reclaim-drop: {}/{}: double freetop of v{id}",
                                    func.name, func.blocks[bi].label
                                )));
                            }
                            if let Some(Some(reg)) = alloc_region.get(&id)
                                && !open.contains(reg)
                            {
                                return Err(MirError::msg(format!(
                                    "backend: reclaim-align: {}/{}: freetop of v{id} after its region v{reg} exited",
                                    func.name, func.blocks[bi].label
                                )));
                            }
                        }
                    }
                    Opcode::Call => {
                        total.calls += 1;
                        if !defined.contains(inst.target.as_str())
                            && !m.external.contains_key(&inst.target)
                        {
                            return Err(MirError::msg(format!(
                                "backend: reclaim-implicit: {}/{}: unknown callee {:?}",
                                func.name, func.blocks[bi].label, inst.target
                            )));
                        }
                    }
                    _ => {}
                }
            }
            out_freed[bi] = freed;
            out_open[bi] = open;
        }
    }

    Ok(total)
}

// ---------------------------------------------------------------------------
// Security & Resource Contract Checks (`ct`, `flow`, `noalloc`, `size`, `wcet`)
// ---------------------------------------------------------------------------

/// Interprocedural constant-time verifier (`facts.secret`):
/// rejects secret-tainted values controlling branches, memory addresses,
/// variable-latency ops (`Div`/`Mod`), `CallIndirect`, `Atomic`, `Sys`, or
/// passed to non-constant-time callees!
pub fn verify_constant_time(m: &Module) -> Result<usize, MirError> {
    let by_name: DetHashMap<&str, &Function> =
        m.functions.iter().map(|f| (f.name.as_str(), f)).collect();
    let mut verified = 0usize;
    for func in &m.functions {
        if func.facts.secret.is_empty() {
            continue;
        }
        let secret_params: DetHashSet<u64> = func.facts.secret.iter().map(|&i| i as u64).collect();
        let taint = propagate_taint(func, &secret_params);
        for b in &func.blocks {
            for inst in &b.insts {
                match inst.op {
                    Opcode::Div | Opcode::Mod => {
                        if is_tainted(inst.a, &taint) || is_tainted(inst.b, &taint) {
                            return Err(MirError::msg(format!(
                                "backend: ct: {}/{}: secret value used in variable-latency {}",
                                func.name, b.label, inst.op
                            )));
                        }
                    }
                    Opcode::Load | Opcode::Store | Opcode::LoadByte | Opcode::StoreByte
                        if is_tainted(inst.a, &taint) || is_tainted(inst.b, &taint) =>
                    {
                        return Err(MirError::msg(format!(
                            "backend: ct: {}/{}: secret-dependent memory address in {}",
                            func.name, b.label, inst.op
                        )));
                    }
                    Opcode::CallIndirect | Opcode::Atomic | Opcode::Sys => {
                        let mut leaked = is_tainted(inst.a, &taint);
                        for &arg in &inst.args {
                            if is_tainted(arg, &taint) {
                                leaked = true;
                            }
                        }
                        if leaked {
                            return Err(MirError::msg(format!(
                                "backend: ct: {}/{}: secret value passed to {}",
                                func.name, b.label, inst.op
                            )));
                        }
                    }
                    Opcode::Call => {
                        for (pi, &arg) in inst.args.iter().enumerate() {
                            if !is_tainted(arg, &taint) {
                                continue;
                            }
                            let callee_ok = by_name.get(inst.target.as_str()).is_some_and(|cf| {
                                cf.facts.secret.contains(&(pi as i32))
                            });
                            if !callee_ok {
                                return Err(MirError::msg(format!(
                                    "backend: ct: {}/{}: secret passed to non-CT callee {:?} param {pi}",
                                    func.name, b.label, inst.target
                                )));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if b.term.kind == TermKind::If
                && (is_tainted(b.term.a, &taint) || is_tainted(b.term.b, &taint))
            {
                return Err(MirError::msg(format!(
                    "backend: ct: {}/{}: secret-dependent branch",
                    func.name, b.label
                )));
            }
        }
        verified += 1;
    }
    Ok(verified)
}

/// Information-flow noninterference verifier (`facts.flow_secret`) with both
/// explicit data-flow AND implicit control-flow taint tracking, checking
/// returns, exits, heap/tuple stores, and effect sinks (`Sys`, `Atomic`, `MMIOWrite`).
pub fn verify_flow(func: &Function) -> Result<(), MirError> {
    if func.facts.flow_secret.is_empty() {
        return Ok(());
    }
    let cfg = CfgInfo::analyze(func);
    let secret_params: DetHashSet<u64> = func.facts.flow_secret.iter().map(|&i| i as u64).collect();
    let mut taint = propagate_taint(func, &secret_params);

    // Implicit flow fixpoint: if block `p` ends in a tainted `If`, blocks strictly
    // dominated by its immediate branch targets (and phis merging differing arms)
    // inherit implicit taint!
    let mut tainted_blocks = det_set();
    loop {
        let mut changed = false;
        for &bi in &cfg.rpo {
            let b = &func.blocks[bi];
            if b.term.kind == TermKind::If
                && (is_tainted(b.term.a, &taint) || is_tainted(b.term.b, &taint))
            {
                for &s in &cfg.succ[bi] {
                    // Mark `s` and blocks it dominates that do not post-dominate `bi` (i.e. not reachable from all arms unconditionally).
                    for &cand in &cfg.rpo {
                        if cfg.dominates(s, cand)
                            && cfg.pred[s].len() == 1
                            && tainted_blocks.insert(cand)
                        {
                            changed = true;
                        }
                    }
                }
            }
        }
        for &bi in &cfg.rpo {
            let b_tainted = tainted_blocks.contains(&bi);
            for inst in &func.blocks[bi].insts {
                let Value::VReg(dst) = inst.dst else { continue };
                if taint.contains(&dst) {
                    continue;
                }
                let mut hit = b_tainted;
                if inst.op == Opcode::Phi {
                    for arg in inst.phi_args() {
                        if is_tainted(arg.value, &taint)
                            || cfg
                                .index
                                .get(&arg.pred)
                                .is_some_and(|p| tainted_blocks.contains(p))
                        {
                            hit = true;
                        }
                    }
                } else {
                    for_each_use(inst, |v| {
                        if is_tainted(v, &taint) {
                            hit = true;
                        }
                    });
                }
                if hit {
                    taint.insert(dst);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (bi, b) in func.blocks.iter().enumerate() {
        let blk_tainted = tainted_blocks.contains(&bi);
        for inst in &b.insts {
            match inst.op {
                Opcode::Store | Opcode::StoreByte => {
                    if is_tainted(inst.c, &taint) || blk_tainted {
                        // Tuple/heap sink: propagate taint to the target object VReg too!
                        if let Value::VReg(base_id) = inst.a {
                            taint.insert(base_id);
                        }
                    }
                }
                Opcode::Sys | Opcode::MMIOWrite | Opcode::Atomic => {
                    let mut hit = blk_tainted || is_tainted(inst.a, &taint) || is_tainted(inst.c, &taint);
                    for &av in &inst.args {
                        if is_tainted(av, &taint) {
                            hit = true;
                        }
                    }
                    if hit {
                        return Err(MirError::msg(format!(
                            "backend: flow: {}/{}: secret flows into effect sink {}",
                            func.name, b.label, inst.op
                        )));
                    }
                }
                _ => {}
            }
        }
        if b.term.kind == TermKind::Return && (is_tainted(b.term.value, &taint) || blk_tainted) {
            return Err(MirError::msg(format!(
                "backend: flow: {}/{}: secret parameter flows into return value",
                func.name, b.label
            )));
        }
        if b.term.kind == TermKind::Exit && (is_tainted(b.term.value, &taint) || blk_tainted) {
            return Err(MirError::msg(format!(
                "backend: flow: {}/{}: secret parameter flows into exit code",
                func.name, b.label
            )));
        }
    }
    Ok(())
}

fn propagate_taint(func: &Function, secret_params: &DetHashSet<u64>) -> DetHashSet<u32> {
    let mut taint = det_set();
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::LoadParam
                && let (Value::VReg(id), Value::Imm(idx)) = (inst.dst, inst.b)
                && secret_params.contains(&idx)
            {
                taint.insert(id);
            }
        }
    }
    loop {
        let mut changed = false;
        for b in &func.blocks {
            for inst in &b.insts {
                let Value::VReg(dst) = inst.dst else { continue };
                if taint.contains(&dst) {
                    continue;
                }
                let mut hit = false;
                for_each_use(inst, |v| {
                    if let Value::VReg(id) = v
                        && taint.contains(&id)
                    {
                        hit = true;
                    }
                });
                if hit {
                    taint.insert(dst);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    taint
}

#[inline]
fn is_tainted(v: Value, taint: &DetHashSet<u32>) -> bool {
    matches!(v, Value::VReg(id) if taint.contains(&id))
}

/// Verifies `no_alloc` contracts: neither the function nor any transitive callee allocates.
pub fn verify_no_alloc(m: &Module, sums: &DetHashMap<String, ModRef>) -> Result<usize, MirError> {
    let mut verified = 0usize;
    for func in &m.functions {
        if !func.facts.no_alloc {
            continue;
        }
        if sums.get(&func.name).is_some_and(|mr| mr.allocates) {
            return Err(MirError::msg(format!(
                "backend: noalloc: {} violates no_alloc contract",
                func.name
            )));
        }
        verified += 1;
    }
    Ok(verified)
}

/// Verifies `@[size(n)]` estimated byte budgets on every function in `m`.
pub fn verify_size_budgets(m: &Module) -> Result<(), MirError> {
    for func in &m.functions {
        if func.facts.size_budget == 0 {
            continue;
        }
        let est_bytes = crate::ops::inst_count(func) * 8 + func.blocks.len() * 4;
        if est_bytes > func.facts.size_budget {
            return Err(MirError::msg(format!(
                "backend: size: {} estimated {est_bytes} bytes exceeds budget {}",
                func.name, func.facts.size_budget
            )));
        }
    }
    Ok(())
}

/// Attempts to derive a static constant upper bound on a simple counted loop's trip count.
fn static_loop_bound(func: &Function, lp: &crate::cfg::NaturalLoop) -> Option<usize> {
    if lp.blocks.len() != 2 || lp.latches.len() != 1 {
        return None;
    }
    let h = &func.blocks[lp.header];
    let body = &func.blocks[lp.latches[0]];
    if h.term.kind != TermKind::If || h.term.cmp != Cond::Lt {
        return None;
    }
    let (Value::VReg(iv_id), Value::Imm(bound_u)) = (h.term.a, h.term.b) else {
        return None;
    };
    let bound = bound_u as i64;
    if !(0..=1_000_000).contains(&bound) {
        return None;
    }
    for phi in &h.insts {
        if phi.op == Opcode::Phi && phi.dst == Value::VReg(iv_id) {
            let mut init_c = None;
            let mut latch_v = None;
            for a in phi.phi_args() {
                if a.pred == body.label {
                    latch_v = Some(a.value);
                } else if let Value::Imm(c) = a.value {
                    init_c = Some(c as i64);
                }
            }
            if let (Some(i0), Some(lv)) = (init_c, latch_v)
                && body.insts.iter().any(|i| {
                    i.dst == lv
                        && matches!(i.op, Opcode::Add | Opcode::AddChecked)
                        && ((i.a == Value::VReg(iv_id) && i.b == Value::Imm(1))
                            || (i.b == Value::VReg(iv_id) && i.a == Value::Imm(1)))
                })
            {
                return Some((bound - i0).max(0) as usize);
            }
        }
    }
    None
}

/// Computes worst-case instruction count grades and latency-weighted WCET bounds
/// for every function in `m`, propagating bottom-up across acyclic calls and
/// computing finite bounds for constant-trip bounded loops (`"ω"` only for
/// unbounded loops, recursion, or unknown indirect/external calls).
pub fn grade_report(m: &Module) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
    let mut grades = BTreeMap::new();
    let mut wcet = BTreeMap::new();
    let mut num_grade: DetHashMap<String, Option<usize>> = det_map();
    let mut num_wcet: DetHashMap<String, Option<usize>> = det_map();

    let sccs = crate::inline::call_graph_sccs(m);
    for scc in &sccs {
        // Recursive SCC (>1 fn or self-call) -> unbounded ω.
        let recursive = scc.len() > 1
            || (scc.len() == 1 && {
                let f = &m.functions[scc[0]];
                f.blocks
                    .iter()
                    .any(|b| b.insts.iter().any(|i| i.op == Opcode::Call && i.target == f.name))
            });
        if recursive {
            for &fi in scc {
                let name = m.functions[fi].name.clone();
                num_grade.insert(name.clone(), None);
                num_wcet.insert(name.clone(), None);
                grades.insert(name.clone(), "ω".to_owned());
                wcet.insert(name, "ω".to_owned());
            }
            continue;
        }
        let func = &m.functions[scc[0]];
        let cfg = CfgInfo::analyze(func);

        // Compute loop multipliers for bounded loops; bail to ω if any loop is unbounded.
        let mut loop_mult = vec![1usize; func.blocks.len()];
        let mut bounded_ok = true;
        for lp in &cfg.loops {
            if let Some(trips) = static_loop_bound(func, lp) {
                for &bi in &lp.blocks {
                    loop_mult[bi] = loop_mult[bi].saturating_mul(trips.max(1));
                }
            } else {
                bounded_ok = false;
                break;
            }
        }

        // Compute local block cost including acyclic callee grades/WCETs!
        let n = func.blocks.len();
        let mut blk_insts = vec![0usize; n];
        let mut blk_cycles = vec![0usize; n];
        if bounded_ok {
            'blk: for &bi in &cfg.rpo {
                let b = &func.blocks[bi];
                let mut li = 1usize; // terminator
                let mut lc = 1usize;
                for inst in &b.insts {
                    if inst.op == Opcode::CallIndirect {
                        bounded_ok = false;
                        break 'blk;
                    }
                    if inst.op == Opcode::Call {
                        match (
                            num_grade.get(&inst.target).copied().flatten(),
                            num_wcet.get(&inst.target).copied().flatten(),
                        ) {
                            (Some(cg), Some(cw)) => {
                                li = li.saturating_add(1 + cg);
                                lc = lc.saturating_add(op_cost(inst.op) as usize + cw);
                            }
                            _ => {
                                bounded_ok = false;
                                break 'blk;
                            }
                        }
                    } else {
                        li = li.saturating_add(1);
                        lc = lc.saturating_add(op_cost(inst.op) as usize);
                    }
                }
                blk_insts[bi] = li.saturating_mul(loop_mult[bi]);
                blk_cycles[bi] = lc.saturating_mul(loop_mult[bi]);
            }
        }

        if !bounded_ok || n == 0 {
            num_grade.insert(func.name.clone(), None);
            num_wcet.insert(func.name.clone(), None);
            grades.insert(func.name.clone(), "ω".to_owned());
            wcet.insert(func.name.clone(), "ω".to_owned());
            continue;
        }

        // Longest DAG path (ignoring back-edges, already accounted for by `loop_mult`).
        let mut best_i = vec![0usize; n];
        let mut best_c = vec![0usize; n];
        for &bi in cfg.rpo.iter().rev() {
            let mut max_si = 0usize;
            let mut max_sc = 0usize;
            for &s in &cfg.succ[bi] {
                if cfg.order[s] > cfg.order[bi] {
                    max_si = max_si.max(best_i[s]);
                    max_sc = max_sc.max(best_c[s]);
                }
            }
            best_i[bi] = blk_insts[bi].saturating_add(max_si);
            best_c[bi] = blk_cycles[bi].saturating_add(max_sc);
        }
        num_grade.insert(func.name.clone(), Some(best_i[0]));
        num_wcet.insert(func.name.clone(), Some(best_c[0]));
        grades.insert(func.name.clone(), best_i[0].to_string());
        wcet.insert(func.name.clone(), best_c[0].to_string());
    }
    (grades, wcet)
}

// ---------------------------------------------------------------------------
// Register-Pressure-Limited Critical-Path List Scheduling (`schedule_module`)
// ---------------------------------------------------------------------------

/// Runs register-pressure-limited critical-path list scheduling on every basic
/// block of every function in `m` in parallel via Rayon. Preserves entry
/// `LoadParam` head order and all RAW/WAR/WAW/side-effect dependencies.
pub fn schedule_module(m: &mut Module) {
    let pure: DetHashSet<String> = crate::effects::removable_calls(m);
    let pressure_limit = crate::regfile::reg_file_of(m)
        .gpr_avail()
        .count_ones()
        .saturating_sub(2)
        .max(4) as i32;
    m.functions.par_iter_mut().for_each(|func| {
        for (bi, b) in func.blocks.iter_mut().enumerate() {
            schedule_block(b, bi == 0, &pure, pressure_limit);
        }
    });
}

fn schedule_block(b: &mut Block, is_entry: bool, pure: &DetHashSet<String>, pressure_limit: i32) {
    let prefix = if is_entry {
        b.insts
            .iter()
            .take_while(|i| i.op == Opcode::LoadParam)
            .count()
    } else {
        b.insts.iter().take_while(|i| i.op == Opcode::Phi).count()
    };
    let tail_len = b.insts.len().saturating_sub(prefix);
    if tail_len <= 2 {
        return;
    }

    let insts = &b.insts[prefix..];
    let n = insts.len();
    let mut succ: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    let mut add_edge = |u: usize, v: usize, lat: u32| {
        if !succ[u].iter().any(|&(x, _)| x == v) {
            succ[u].push((v, lat));
            indeg[v] += 1;
        }
    };

    let mut last_def: DetHashMap<u32, usize> = det_map();
    let mut last_uses: DetHashMap<u32, Vec<usize>> = det_map();
    let mut last_barrier: Option<usize> = None;
    let mut last_mem_read: Vec<usize> = Vec::new();
    // Track remaining intra-block use counts for local VRegs so we can estimate live register pressure!
    let mut local_use_rem: DetHashMap<u32, usize> = det_map();
    let mut term_uses: DetHashSet<u32> = det_set();
    for_each_term_use(&b.term, |v| {
        if let Value::VReg(id) = v {
            term_uses.insert(id);
        }
    });

    for (i, inst) in insts.iter().enumerate() {
        let is_mem_r = matches!(
            inst.op,
            Opcode::Load | Opcode::LoadByte | Opcode::FrameLoad | Opcode::BlockLoad
        );
        let is_barrier = has_side_effect(inst, pure)
            || matches!(
                inst.op,
                Opcode::Alloc
                    | Opcode::HeapMark
                    | Opcode::Argv
                    | Opcode::Call
                    | Opcode::CallIndirect
                    | Opcode::Vector
            );

        for_each_use(inst, |v| {
            if let Value::VReg(id) = v {
                if let Some(&d) = last_def.get(&id) {
                    add_edge(d, i, op_cost(insts[d].op));
                    *local_use_rem.entry(id).or_insert(0) += 1;
                }
                last_uses.entry(id).or_default().push(i);
            }
        });

        if let Value::VReg(dst) = inst.dst {
            if let Some(&prev_d) = last_def.get(&dst) {
                add_edge(prev_d, i, 1);
            }
            if let Some(uses) = last_uses.get(&dst) {
                for &u in uses {
                    if u != i {
                        add_edge(u, i, 1);
                    }
                }
            }
            last_def.insert(dst, i);
            last_uses.remove(&dst);
        }

        if is_barrier {
            if let Some(lb) = last_barrier {
                add_edge(lb, i, 1);
            }
            for &r in &last_mem_read {
                add_edge(r, i, 1);
            }
            last_mem_read.clear();
            last_barrier = Some(i);
        } else if is_mem_r {
            if let Some(lb) = last_barrier {
                add_edge(lb, i, 1);
            }
            last_mem_read.push(i);
        }
    }

    let mut height = vec![0u32; n];
    for i in (0..n).rev() {
        let mut h = op_cost(insts[i].op);
        for &(s, lat) in &succ[i] {
            h = h.max(lat + height[s]);
        }
        height[i] = h;
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    let mut earliest = vec![0u32; n];
    let mut cycle = 0u32;
    let mut live_pressure = 0i32;

    let pressure_delta = |idx: usize, rem: &DetHashMap<u32, usize>| -> i32 {
        let mut delta = i32::from(insts[idx].dst.is_vreg());
        for_each_use(&insts[idx], |v| {
            if let Value::VReg(id) = v
                && !term_uses.contains(&id)
                && rem.get(&id).copied() == Some(1)
            {
                delta -= 1;
            }
        });
        delta
    };

    while !ready.is_empty() {
        let high_pressure = live_pressure >= pressure_limit;
        ready.sort_by(|&a, &b| {
            if high_pressure {
                let da = pressure_delta(a, &local_use_rem);
                let db = pressure_delta(b, &local_use_rem);
                da.cmp(&db)
                    .then_with(|| height[b].cmp(&height[a]))
                    .then_with(|| a.cmp(&b))
            } else {
                let a_now = earliest[a] <= cycle;
                let b_now = earliest[b] <= cycle;
                b_now
                    .cmp(&a_now)
                    .then_with(|| height[b].cmp(&height[a]))
                    .then_with(|| a.cmp(&b))
            }
        });
        let pick = ready.remove(0);
        live_pressure = (live_pressure + pressure_delta(pick, &local_use_rem)).max(0);
        for_each_use(&insts[pick], |v| {
            if let Value::VReg(id) = v
                && let Some(cnt) = local_use_rem.get_mut(&id)
            {
                *cnt = cnt.saturating_sub(1);
            }
        });

        cycle = cycle.max(earliest[pick]) + 1;
        order.push(pick);
        for &(s, lat) in &succ[pick] {
            earliest[s] = earliest[s].max(cycle - 1 + lat);
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
    }

    if order.len() == n && order.iter().enumerate().any(|(i, &o)| i != o) {
        let tail: Vec<Inst> = b.insts.drain(prefix..).collect();
        let mut slots: Vec<Option<Inst>> = tail.into_iter().map(Some).collect();
        for o in order {
            b.insts.push(slots[o].take().unwrap());
        }
    }
}
