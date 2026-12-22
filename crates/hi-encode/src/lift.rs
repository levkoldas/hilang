//! Level-2 machine-code lifters for all 5 targets (`x86-64`, `AArch64`,
//! `RISC-V 64`, `WebAssembly`, `eBPF`).
//!
//! Each lifter decodes machine instructions strictly by their architectural
//! semantics into an allocated `hi_mir::Function` over hardware register colors
//! and temporaries (`LIFT_TEMP0 = 1024+`), ready for gated-SSA value-graph
//! equivalence proving via [`crate::vg_alloc::prove_lifted`].

use std::collections::{HashMap, HashSet};

use hi_mir::{
    Block, Cond, FENCE_IO, FuncMap, FuncMapExt, Function, Inst, Module, Opcode, RegFile, Reloc,
    Signature, Target, Term, Value,
};
use iced_x86::{Mnemonic, OpKind, Register};
use smallvec::SmallVec;
use wasmparser::{Operator, Parser, Payload};

use crate::common::{
    ALLOC_TRAP_CODE, X86_EXIT_GROUP, call_sig, outgoing_bytes, parse_indirect_sig, spill_bytes,
};
use crate::decode::{DecodedArm64, DecodedBpf, DecodedRiscv64, DecodedX86};
use crate::encode_aarch64::arm_decode_bitmask;
use crate::encode_bpf;
use crate::encode_x86_64::{R10, R11, R13, R14, R15, RAX, RBP, RCX, RDI, RDX, RSI, RSP, XMM0_COLOR};
use crate::vg_alloc::{LIFTED_ENTRY_SPAN, NON_TAIL_CALL_SCOPE, TAIL_JUMP_SCOPE};

const LIFT_TEMP0: u32 = 1024;

#[inline]
fn lift_label(at: usize) -> String {
    format!("m{at:x}")
}

/// Reverse-maps a Linux syscall number (x86-64 or generic AArch64/RISC-V) and
/// constant argument hints back to a HILANG `Opcode::Sys` target name + operands.
fn reverse_linux_syscall(
    target: Target,
    num: u64,
    arg_regs: &[u32; 6],
    konst: &HashMap<u32, u64>,
) -> Option<(String, SmallVec<[Value; 4]>)> {
    let reg = |i: usize| Value::VReg(arg_regs[i]);
    let c = |i: usize| konst.get(&arg_regs[i]).copied();
    let is_gen = matches!(target, Target::AArch64 | Target::RiscV64);
    let (name, args): (&str, SmallVec<[Value; 4]>) = match (is_gen, num) {
        (false, 1) | (true, 64) => ("write", smallvec::smallvec![reg(0), reg(1), reg(2)]),
        (false, 0) | (true, 63) => ("read", smallvec::smallvec![reg(0), reg(1), reg(2)]),
        (false, 3) | (true, 57) => ("close", smallvec::smallvec![reg(0)]),
        (false, 257) | (true, 56) => {
            let kind = match c(2) {
                Some(0x241) => "create",
                Some(0x441) => "append",
                Some(0x10000) | Some(0x4000) => "opendir",
                _ => "open",
            };
            (kind, smallvec::smallvec![reg(1)])
        }
        (false, 263) | (true, 35) => {
            let kind = if c(2) == Some(0x200) { "rmdir" } else { "unlink" };
            (kind, smallvec::smallvec![reg(1)])
        }
        (false, 258) | (true, 34) => ("mkdir", smallvec::smallvec![reg(1)]),
        (false, 316) | (true, 276) => ("rename", smallvec::smallvec![reg(1), Value::Imm(0), reg(3)]),
        (false, 332) | (true, 291) => ("statx", smallvec::smallvec![reg(1), Value::Imm(0), reg(4)]),
        (false, 217) | (true, 61) => ("getdents", smallvec::smallvec![reg(0), reg(1), reg(2)]),
        (false, 228) | (true, 113) => ("clock_gettime", smallvec::smallvec![reg(0), reg(1)]),
        (false, 35) | (true, 101) => ("nanosleep", smallvec::smallvec![reg(0)]),
        (false, 237) | (true, 235) => ("mbind", smallvec::smallvec![reg(0), reg(1), reg(3)]),
        (false, 271) | (true, 73) => ("poll", smallvec::smallvec![reg(0), reg(2)]),
        (false, 202) | (true, 98) => {
            if c(1) == Some(129) {
                ("futex_wake", smallvec::smallvec![reg(0)])
            } else {
                ("futex_wait", smallvec::smallvec![reg(0), reg(2)])
            }
        }
        _ => return None,
    };
    Some((name.to_owned(), args))
}

/// Builds the synthetic `entry` block that binds ABI register parameters and
/// compacts reachable lifted basic blocks.
fn finalize_lifted(
    orig: &Function,
    is_entry: bool,
    rf: &RegFile,
    mut blocks: Vec<Block>,
) -> Result<Function, String> {
    if blocks.is_empty() {
        return Err("no machine blocks".to_owned());
    }
    let first_label = blocks[0].label.clone();
    let mut entry = Block::new("entry");
    entry.term = Term::branch(first_label);
    if !is_entry {
        let locs = rf.arg_locs(&orig.signature());
        for (i, &loc) in locs.iter().enumerate() {
            if loc >= 0 {
                entry.insts.push(Inst {
                    op: Opcode::LoadParam,
                    dst: Value::VReg(loc as u32),
                    b: Value::Imm(i as u64),
                    ..Inst::default()
                });
            }
        }
    }

    let mut all = Vec::with_capacity(blocks.len() + 1);
    all.push(entry);
    all.append(&mut blocks);

    let mut index: HashMap<String, usize> = HashMap::with_capacity(all.len());
    for (i, b) in all.iter().enumerate() {
        index.insert(b.label.clone(), i);
    }
    let mut reached = vec![false; all.len()];
    reached[0] = true;
    let mut stack = vec![1usize];
    reached[1] = true;
    while let Some(u) = stack.pop() {
        for s in all[u].term.successors() {
            let Some(&v) = index.get(s) else {
                return Err(format!("branch to unknown lifted block {s:?}"));
            };
            if !reached[v] {
                reached[v] = true;
                stack.push(v);
            }
        }
    }
    let compact: Vec<Block> = all
        .into_iter()
        .enumerate()
        .filter(|(i, _)| reached[*i])
        .map(|(_, b)| b)
        .collect();

    let mut fn_out = Function {
        name: orig.name.clone(),
        params: orig.params.clone(),
        result: orig.result,
        blocks: compact,
        ..Function::default()
    };
    if is_entry {
        fn_out.src.span = LIFTED_ENTRY_SPAN;
    }
    Ok(fn_out)
}

fn split_leaders(
    len: usize,
    addr_at: impl Fn(usize) -> usize,
    target_of: impl Fn(usize) -> Option<usize>,
    is_call: impl Fn(usize) -> bool,
    ends_block: impl Fn(usize) -> bool,
    start: usize,
    end: usize,
) -> Vec<usize> {
    let mut addr_to_idx = HashMap::with_capacity(len);
    for i in 0..len {
        addr_to_idx.insert(addr_at(i), i);
    }
    let mut leaders = vec![false; len];
    if len > 0 {
        leaders[0] = true;
    }
    for i in 0..len {
        if !is_call(i)
            && let Some(t) = target_of(i)
            && t >= start
            && t < end
            && let Some(&ti) = addr_to_idx.get(&t)
        {
            leaders[ti] = true;
        }
        if ends_block(i) && i + 1 < len {
            leaders[i + 1] = true;
        }
    }
    leaders
        .into_iter()
        .enumerate()
        .filter_map(|(i, is_l)| is_l.then_some(i))
        .collect()
}

// ===========================================================================
// 1. x86-64 Lifter (`iced-x86`)
// ===========================================================================

fn iced_gpr_color(r: Register) -> Option<u32> {
    Some(match r {
        Register::RAX | Register::EAX | Register::AX | Register::AL => 0,
        Register::RCX | Register::ECX | Register::CX | Register::CL => 1,
        Register::RDX | Register::EDX | Register::DX | Register::DL => 2,
        Register::RBX | Register::EBX | Register::BX | Register::BL => 3,
        Register::RSP | Register::ESP | Register::SP | Register::SPL => 4,
        Register::RBP | Register::EBP | Register::BP | Register::BPL => 5,
        Register::RSI | Register::ESI | Register::SI | Register::SIL => 6,
        Register::RDI | Register::EDI | Register::DI | Register::DIL => 7,
        Register::R8 | Register::R8D | Register::R8W | Register::R8L => 8,
        Register::R9 | Register::R9D | Register::R9W | Register::R9L => 9,
        Register::R10 | Register::R10D | Register::R10W | Register::R10L => 10,
        Register::R11 | Register::R11D | Register::R11W | Register::R11L => 11,
        Register::R12 | Register::R12D | Register::R12W | Register::R12L => 12,
        Register::R13 | Register::R13D | Register::R13W | Register::R13L => 13,
        Register::R14 | Register::R14D | Register::R14W | Register::R14L => 14,
        Register::R15 | Register::R15D | Register::R15W | Register::R15L => 15,
        _ => return None,
    })
}

fn iced_xmm_color(r: Register) -> Option<u32> {
    let base = match r {
        Register::XMM0 | Register::YMM0 => 0,
        Register::XMM1 | Register::YMM1 => 1,
        Register::XMM2 | Register::YMM2 => 2,
        Register::XMM3 | Register::YMM3 => 3,
        Register::XMM4 | Register::YMM4 => 4,
        Register::XMM5 | Register::YMM5 => 5,
        Register::XMM6 | Register::YMM6 => 6,
        Register::XMM7 | Register::YMM7 => 7,
        Register::XMM8 | Register::YMM8 => 8,
        Register::XMM9 | Register::YMM9 => 9,
        Register::XMM10 | Register::YMM10 => 10,
        Register::XMM11 | Register::YMM11 => 11,
        Register::XMM12 | Register::YMM12 => 12,
        Register::XMM13 | Register::YMM13 => 13,
        Register::XMM14 | Register::YMM14 => 14,
        Register::XMM15 | Register::YMM15 => 15,
        _ => return None,
    };
    Some(XMM0_COLOR + base)
}

fn iced_reg_color(r: Register) -> Option<u32> {
    iced_gpr_color(r).or_else(|| iced_xmm_color(r))
}

fn iced_jcc_cond(m: Mnemonic) -> Option<Cond> {
    Some(match m {
        Mnemonic::Je | Mnemonic::Sete | Mnemonic::Cmove => Cond::Eq,
        Mnemonic::Jne | Mnemonic::Setne | Mnemonic::Cmovne => Cond::Ne,
        Mnemonic::Jl | Mnemonic::Setl | Mnemonic::Cmovl => Cond::Lt,
        Mnemonic::Jle | Mnemonic::Setle | Mnemonic::Cmovle => Cond::Le,
        Mnemonic::Jg | Mnemonic::Setg | Mnemonic::Cmovg => Cond::Gt,
        Mnemonic::Jge | Mnemonic::Setge | Mnemonic::Cmovge => Cond::Ge,
        _ => return None,
    })
}

fn iced_imm(insn: &iced_x86::Instruction, op: u32) -> Option<u64> {
    Some(match insn.op_kind(op) {
        OpKind::Immediate8 => insn.immediate8() as u64,
        OpKind::Immediate8to16 => insn.immediate8to16() as i64 as u64,
        OpKind::Immediate8to32 => insn.immediate8to32() as i64 as u64,
        OpKind::Immediate8to64 => insn.immediate8to64() as u64,
        OpKind::Immediate16 => insn.immediate16() as u64,
        OpKind::Immediate32 => insn.immediate32() as u64,
        OpKind::Immediate32to64 => insn.immediate32to64() as u64,
        OpKind::Immediate64 => insn.immediate64(),
        _ => return None,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn lift_x86_64(
    code: &[u8],
    insts: &[DecodedX86],
    fm: &FuncMap,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    lift_x86_64_ext(code, insts, fm, None, orig, m, starts, relocs, rf)
}

#[allow(clippy::too_many_arguments)]
pub fn lift_x86_64_ext(
    code: &[u8],
    insts: &[DecodedX86],
    fm: &FuncMap,
    ext: Option<&FuncMapExt>,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    if insts.is_empty() {
        return Err("no x86-64 instructions".to_owned());
    }
    let is_entry = !m.entry.is_empty() && orig.name == m.entry;
    let has_heap = m.heap
        || hi_mir::uses_op(orig, Opcode::HeapMark)
        || hi_mir::uses_op(orig, Opcode::HeapReset);
    if orig.c.is_some() {
        return Err("C ABI callback function kept at level-1".to_owned());
    }
    let sigs = m.signatures();

    // Parse prologue: optional endbr64, callee-saved pushes, optional sub rsp / >4096B probe loop.
    let mut body = 0usize;
    if insts[body].is_endbr64 {
        body += 1;
    }
    let mut pushed = Vec::new();
    while body < insts.len() && insts[body].insn.mnemonic() == Mnemonic::Push {
        let Some(r) = iced_gpr_color(insts[body].insn.op0_register()) else {
            return Err("unexpected prologue push".to_owned());
        };
        pushed.push(r);
        body += 1;
    }
    let mut frame: i64 = 0;
    // Recognize >4096-byte stack-probe loop:
    //   mov r11, pages; .lp: sub rsp, 4096; mov [rsp], 0; sub r11, 1; jnz .lp; [sub rsp, tail; mov [rsp], 0]
    if body + 4 < insts.len()
        && insts[body].insn.mnemonic() == Mnemonic::Mov
        && iced_gpr_color(insts[body].insn.op0_register()) == Some(R11 as u32)
        && let Some(pages) = iced_imm(&insts[body].insn, 1)
        && insts[body + 1].insn.mnemonic() == Mnemonic::Sub
        && insts[body + 1].insn.op0_register() == Register::RSP
        && iced_imm(&insts[body + 1].insn, 1) == Some(4096)
        && insts[body + 2].insn.mnemonic() == Mnemonic::Mov
        && insts[body + 3].insn.mnemonic() == Mnemonic::Sub
        && insts[body + 4].insn.mnemonic() == Mnemonic::Jne
    {
        frame = (pages as i64) * 4096;
        body += 5;
        if body + 1 < insts.len()
            && insts[body].insn.mnemonic() == Mnemonic::Sub
            && insts[body].insn.op0_register() == Register::RSP
            && let Some(tail) = iced_imm(&insts[body].insn, 1)
            && insts[body + 1].insn.mnemonic() == Mnemonic::Mov
        {
            frame += tail as i64;
            body += 2;
        }
    } else if body < insts.len()
        && insts[body].insn.mnemonic() == Mnemonic::Sub
        && insts[body].insn.op0_register() == Register::RSP
        && let Some(imm) = iced_imm(&insts[body].insn, 1)
    {
        frame = imm as i64;
        body += 1;
    }
    if is_entry && !m.freestanding {
        let Some(prefix) = crate::encode_x86_64::entry_runtime_prefix(m) else {
            return Err("entry startup runtime prologue kept at level-1".to_owned());
        };
        if body >= insts.len() {
            return Err("empty entry after prologue".to_owned());
        }
        let start_at = insts[body].at;
        let end_at = start_at + prefix.len();
        if end_at > fm.offset + fm.size || &code[start_at..end_at] != prefix.as_slice() {
            return Err("entry startup runtime prologue mismatch".to_owned());
        }
        while body < insts.len() && insts[body].at < end_at {
            body += 1;
        }
        if body >= insts.len() || insts[body].at != end_at {
            return Err("entry startup runtime prologue boundary mismatch".to_owned());
        }
    }
    if body >= insts.len() {
        return Err("no x86-64 body instructions".to_owned());
    }
    let insts = &insts[body..];

    let out_bytes = outgoing_bytes(orig, rf, &sigs) as i64;
    let spill = spill_bytes(orig) as i64;
    let slot_base: i64 = if frame == 0 && !is_entry && spill > 0 {
        -spill
    } else {
        out_bytes
    };
    let incoming_stack_base = frame + 8 * pushed.len() as i64 + 8;

    let start = insts[0].at;
    let end = fm.offset + fm.size;

    // Pre-pass: collapse multi-instruction x86-64 macro sequences with internal
    // control flow (`Opcode::Alloc`, `Opcode::FloatToInt`, `Opcode::Vector`,
    // `Opcode::Spawn`, `Opcode::Join`, `AddChecked`/`SubChecked`/`MulChecked`).
    let (macros, macro_internal) = collapse_x86_macros(
        code,
        insts,
        orig,
        m,
        starts,
        start,
        end,
        slot_base,
        out_bytes,
        incoming_stack_base,
    );

    let leaders = split_leaders(
        insts.len(),
        |i| insts[i].at,
        |i| {
            if macro_internal.contains(&i) {
                None
            } else {
                insts[i].target
            }
        },
        |i| insts[i].is_call,
        |i| {
            if macro_internal.contains(&i) {
                return false;
            }
            let m = insts[i].insn.mnemonic();
            insts[i].is_jump
                || iced_jcc_cond(m).is_some()
                || matches!(
                    m,
                    Mnemonic::Ret | Mnemonic::Syscall | Mnemonic::Jb | Mnemonic::Jae | Mnemonic::Jo
                )
        },
        start,
        end,
    );

    let mut temp = LIFT_TEMP0;
    let mut fresh = || -> Value {
        let v = Value::VReg(temp);
        temp += 1;
        v
    };

    let mut lifted_blocks = Vec::with_capacity(leaders.len());
    for (k, &first) in leaders.iter().enumerate() {
        let last = if k + 1 < leaders.len() {
            leaders[k + 1]
        } else {
            insts.len()
        };
        let next_label = if last < insts.len() {
            Some(lift_label(insts[last].at))
        } else {
            None
        };
        let blk_label = lift_label(insts[first].at);
        let mut blk = Block::new(blk_label);

        let mut flags: Option<(Cond, Value, Value)> = None;
        let mut konst: HashMap<u32, u64> = HashMap::new();
        let mut out_args: HashMap<usize, Value> = HashMap::new();
        let mut cqo = false;
        let mut unwound = false;
        let mut term: Option<Term> = None;

        let mut idx = first;
        while idx < last {
            if let Some((macro_end, macro_insts)) = macros.get(&idx) {
                for mi_inst in macro_insts {
                    if let Value::VReg(d) = mi_inst.dst {
                        konst.remove(&d);
                    }
                    if matches!(mi_inst.op, Opcode::Alloc | Opcode::FloatToInt) {
                        konst.remove(&(R10 as u32));
                        konst.remove(&(R11 as u32));
                    } else if mi_inst.op == Opcode::Vector {
                        konst.clear();
                    }
                    blk.insts.push(mi_inst.clone());
                }
                flags = None;
                cqo = false;
                idx = *macro_end;
                continue;
            }
            let mi = &insts[idx];
            let insn = &mi.insn;
            let mn = insn.mnemonic();

            // Skip NOPs / ENDBR64
            if matches!(mn, Mnemonic::Nop | Mnemonic::Endbr64 | Mnemonic::Vzeroupper) {
                idx += 1;
                continue;
            }

            // Tail-shuffle epilogue detection:
            //   mov r11, [rsp + s]                        (s = frame + 8 * pushed.len())
            //   mov saved_r, [rsp + frame + 8*(n-1-i)]    (for each callee-saved reg)
            //   mov r10, [rsp + 8*j]; mov [rsp + shift + 8 + 8*j], r10  (for j in (0..words).rev())
            //   mov [rsp + shift], r11
            //   add rsp, shift
            //   jmp target
            {
                let s = frame + 8 * pushed.len() as i64;
                if mn == Mnemonic::Mov
                    && insn.op0_kind() == OpKind::Register
                    && insn.op0_register() == Register::R11
                    && insn.op1_kind() == OpKind::Memory
                    && insn.memory_base() == Register::RSP
                    && insn.memory_index() == Register::None
                    && insn.memory_displacement64() as i64 == s
                {
                    let mut scan = idx + 1;
                    // Skip callee-saved reloads: mov saved_r, [rsp + ...]
                    let mut ok = true;
                    for (si, &pr) in pushed.iter().enumerate() {
                        let expect_disp = frame + 8 * (pushed.len() - 1 - si) as i64;
                        if scan < insts.len()
                            && insts[scan].insn.mnemonic() == Mnemonic::Mov
                            && insts[scan].insn.op0_kind() == OpKind::Register
                            && iced_gpr_color(insts[scan].insn.op0_register()) == Some(pr)
                            && insts[scan].insn.op1_kind() == OpKind::Memory
                            && insts[scan].insn.memory_base() == Register::RSP
                            && insts[scan].insn.memory_index() == Register::None
                            && insts[scan].insn.memory_displacement64() as i64 == expect_disp
                        {
                            scan += 1;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    // Skip stack-arg shuffle pairs: mov r10, [rsp + 8*j]; mov [rsp + shift + 8 + 8*j], r10
                    if ok {
                        while scan + 1 < insts.len()
                            && insts[scan].insn.mnemonic() == Mnemonic::Mov
                            && insts[scan].insn.op0_kind() == OpKind::Register
                            && insts[scan].insn.op0_register() == Register::R10
                            && insts[scan].insn.op1_kind() == OpKind::Memory
                            && insts[scan].insn.memory_base() == Register::RSP
                            && insts[scan + 1].insn.mnemonic() == Mnemonic::Mov
                            && insts[scan + 1].insn.op0_kind() == OpKind::Memory
                            && insts[scan + 1].insn.memory_base() == Register::RSP
                            && insts[scan + 1].insn.op1_kind() == OpKind::Register
                            && insts[scan + 1].insn.op1_register() == Register::R10
                        {
                            scan += 2;
                        }
                        // Match: mov [rsp + shift], r11; add rsp, shift; jmp ...
                        if scan + 2 < insts.len()
                            && insts[scan].insn.mnemonic() == Mnemonic::Mov
                            && insts[scan].insn.op0_kind() == OpKind::Memory
                            && insts[scan].insn.memory_base() == Register::RSP
                            && insts[scan].insn.op1_kind() == OpKind::Register
                            && insts[scan].insn.op1_register() == Register::R11
                            && insts[scan + 1].insn.mnemonic() == Mnemonic::Add
                            && insts[scan + 1].insn.op0_register() == Register::RSP
                            && insts[scan + 2].insn.mnemonic() == Mnemonic::Jmp
                        {
                            unwound = true;
                            idx = scan + 2;
                            continue;
                        }
                    }
                }
            }

            // Epilogue detection: `add rsp, frame` followed by `pop`s and `ret`/`jmp`
            if mn == Mnemonic::Add
                && insn.op0_register() == Register::RSP
                && iced_imm(insn, 1) == Some(frame as u64)
                && frame > 0
            {
                unwound = true;
                idx += 1;
                continue;
            }
            if mn == Mnemonic::Pop && unwound {
                idx += 1;
                continue;
            }
            if mn == Mnemonic::Pop && frame == 0 && !pushed.is_empty() {
                unwound = true;
                idx += 1;
                continue;
            }
            // Callee-popped outgoing stack restoration: `sub rsp, pops`
            if mn == Mnemonic::Sub && insn.op0_register() == Register::RSP {
                idx += 1;
                continue;
            }

            // Helper to read an operand (register, immediate, stack slot, or [base+idx*scale+disp])
            let read_mem = |insn: &iced_x86::Instruction| -> Result<X86MemKind, String> {
                if insn.is_ip_rel_memory_operand() {
                    return Err("RIP-relative memory operand".to_owned());
                }
                let base = insn.memory_base();
                let index = insn.memory_index();
                let scale = insn.memory_index_scale();
                let disp = insn.memory_displacement64() as i64;
                if base == Register::RSP && index == Register::None {
                    if unwound && disp >= 8 && (disp - 8) % 8 == 0 {
                        let word = ((disp - 8) / 8) as usize;
                        return Ok(X86MemKind::IncomingArg(word));
                    }
                    if disp >= incoming_stack_base {
                        let word = ((disp - incoming_stack_base) / 8) as usize;
                        return Ok(X86MemKind::IncomingArg(word));
                    }
                    if disp >= slot_base && (disp - slot_base) % 8 == 0 {
                        return Ok(X86MemKind::Slot((disp - slot_base) as u32));
                    }
                    if disp >= 0 && disp < out_bytes && disp % 8 == 0 {
                        return Ok(X86MemKind::OutArg((disp / 8) as usize));
                    }
                }
                let Some(br) = iced_gpr_color(base) else {
                    return Err(format!("unsupported memory base {base:?}"));
                };
                if index == Register::None {
                    Ok(X86MemKind::Elem {
                        base: Value::VReg(br),
                        index: if disp % 8 == 0 {
                            Value::Imm((disp / 8) as u64)
                        } else {
                            Value::Imm(disp as u64)
                        },
                        scale: if disp % 8 == 0 { 8 } else { 1 },
                        disp,
                    })
                } else {
                    let Some(ir) = iced_gpr_color(index) else {
                        return Err(format!("unsupported memory index {index:?}"));
                    };
                    Ok(X86MemKind::Elem {
                        base: Value::VReg(br),
                        index: Value::VReg(ir),
                        scale,
                        disp,
                    })
                }
            };

            let read_op = |op_idx: u32,
                           blk: &mut Block,
                           fresh: &mut dyn FnMut() -> Value|
             -> Result<Value, String> {
                match insn.op_kind(op_idx) {
                    OpKind::Register => {
                        let r = insn.op_register(op_idx);
                        let c = iced_reg_color(r)
                            .ok_or_else(|| format!("unsupported register {r:?}"))?;
                        Ok(Value::VReg(c))
                    }
                    OpKind::Memory => match read_mem(insn)? {
                        X86MemKind::Slot(s) => Ok(Value::StackSlot(s)),
                        X86MemKind::IncomingArg(w) => {
                            let locs = rf.arg_locs(&orig.signature());
                            let param_idx = locs
                                .iter()
                                .position(|&l| l == -1 - w as i32)
                                .ok_or_else(|| format!("unknown incoming stack arg {w}"))?;
                            let t = fresh();
                            blk.insts.push(Inst {
                                op: Opcode::LoadParam,
                                dst: t,
                                b: Value::Imm(param_idx as u64),
                                ..Inst::default()
                            });
                            Ok(t)
                        }
                        X86MemKind::OutArg(w) => out_args
                            .get(&w)
                            .copied()
                            .ok_or_else(|| format!("unread outgoing arg {w}")),
                        X86MemKind::Elem {
                            base,
                            index,
                            scale,
                            disp,
                        } => {
                            if scale == 8 && (disp == 0 || index.is_imm()) {
                                let t = fresh();
                                blk.insts.push(Inst::new(Opcode::Load, t, base, index));
                                Ok(t)
                            } else {
                                Err("unsupported complex memory read".to_owned())
                            }
                        }
                    },
                    _ => iced_imm(insn, op_idx)
                        .map(Value::Imm)
                        .ok_or_else(|| format!("unsupported operand kind {:?}", insn.op_kind(op_idx))),
                }
            };

            match mn {
                Mnemonic::Mov | Mnemonic::Movq | Mnemonic::Movapd | Mnemonic::Movsd => {
                    let is_device = ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset)));
                    if insn.op0_kind() == OpKind::Memory {
                        let src = read_op(1, &mut blk, &mut fresh)?;
                        if is_device
                            && let Some(br) = iced_gpr_color(insn.memory_base())
                        {
                            let sz = insn.memory_size().size().max(1) as u64;
                            blk.insts.push(Inst {
                                op: Opcode::MMIOWrite,
                                a: Value::VReg(br),
                                b: Value::Imm(sz),
                                c: src,
                                ..Inst::default()
                            });
                            cqo = false;
                            idx += 1;
                            continue;
                        }
                        match read_mem(insn)? {
                            X86MemKind::Slot(s) => {
                                if has_heap && src == Value::VReg(R15 as u32) {
                                    blk.insts.push(Inst::new(
                                        Opcode::HeapMark,
                                        Value::StackSlot(s),
                                        Value::None,
                                        Value::None,
                                    ));
                                } else if m.profile_bytes > 0 && src == Value::VReg(R13 as u32) {
                                    blk.insts.push(Inst::new(
                                        Opcode::ProfileBase,
                                        Value::StackSlot(s),
                                        Value::None,
                                        Value::None,
                                    ));
                                } else {
                                    blk.insts.push(Inst::mov(Value::StackSlot(s), src));
                                }
                            }
                            X86MemKind::OutArg(w) | X86MemKind::IncomingArg(w) => {
                                let t = fresh();
                                blk.insts.push(Inst::mov(t, src));
                                out_args.insert(w, t);
                            }
                            X86MemKind::Elem {
                                base,
                                index,
                                scale,
                                disp,
                            } if scale == 8 && (disp == 0 || index.is_imm()) => {
                                blk.insts.push(Inst {
                                    op: Opcode::Store,
                                    a: base,
                                    b: index,
                                    c: src,
                                    ..Inst::default()
                                });
                            }
                            _ => return Err("unsupported x86 store".to_owned()),
                        }
                    } else {
                        let dst = read_op(0, &mut blk, &mut fresh)?;
                        if is_device
                            && insn.op1_kind() == OpKind::Memory
                            && let Some(br) = iced_gpr_color(insn.memory_base())
                        {
                            let sz = insn.memory_size().size().max(1) as u64;
                            blk.insts.push(Inst::new(
                                Opcode::MMIORead,
                                dst,
                                Value::VReg(br),
                                Value::Imm(sz),
                            ));
                            if let Value::VReg(d) = dst {
                                konst.remove(&d);
                            }
                            cqo = false;
                            idx += 1;
                            continue;
                        }
                        let src = read_op(1, &mut blk, &mut fresh)?;
                        if has_heap && dst == Value::VReg(R15 as u32) {
                            blk.insts.push(Inst::new(Opcode::HeapReset, Value::None, src, Value::None));
                        } else if has_heap && src == Value::VReg(R15 as u32) {
                            if let Value::VReg(d) = dst {
                                konst.remove(&d);
                            }
                            blk.insts.push(Inst::new(Opcode::HeapMark, dst, Value::None, Value::None));
                        } else if m.profile_bytes > 0 && src == Value::VReg(R13 as u32) {
                            if let Value::VReg(d) = dst {
                                konst.remove(&d);
                            }
                            blk.insts.push(Inst::new(Opcode::ProfileBase, dst, Value::None, Value::None));
                        } else {
                            if let (Value::VReg(d), Value::Imm(v)) = (dst, src) {
                                konst.insert(d, v);
                            } else if let Value::VReg(d) = dst {
                                konst.remove(&d);
                            }
                            blk.insts.push(Inst::mov(dst, src));
                        }
                    }
                    cqo = false;
                }
                Mnemonic::Mfence => {
                    let kind = if ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset))) {
                        FENCE_IO.to_owned()
                    } else {
                        String::new()
                    };
                    blk.insts.push(Inst {
                        op: Opcode::Fence,
                        target: kind,
                        ..Inst::default()
                    });
                    cqo = false;
                }
                Mnemonic::Xchg | Mnemonic::Xadd | Mnemonic::Cmpxchg => {
                    // Atomic memory op on `[r10]`: base+index*8 already computed in r10
                    let base = Value::VReg(R10 as u32);
                    let idx_v = Value::Imm(0);
                    match mn {
                        Mnemonic::Xchg => {
                            let val = read_op(1, &mut blk, &mut fresh)?;
                            blk.insts.push(Inst {
                                op: Opcode::Atomic,
                                dst: Value::VReg(R11 as u32),
                                target: hi_mir::ATOMIC_SET.to_owned(),
                                args: smallvec::smallvec![base, idx_v, val],
                                ..Inst::default()
                            });
                        }
                        Mnemonic::Xadd => {
                            let delta = read_op(1, &mut blk, &mut fresh)?;
                            blk.insts.push(Inst {
                                op: Opcode::Atomic,
                                dst: Value::VReg(R11 as u32),
                                target: hi_mir::ATOMIC_ADD.to_owned(),
                                args: smallvec::smallvec![base, idx_v, delta],
                                ..Inst::default()
                            });
                        }
                        Mnemonic::Cmpxchg => {
                            let nv = read_op(1, &mut blk, &mut fresh)?;
                            blk.insts.push(Inst {
                                op: Opcode::Atomic,
                                dst: Value::VReg(RAX as u32),
                                target: hi_mir::ATOMIC_CAS.to_owned(),
                                args: smallvec::smallvec![base, idx_v, Value::VReg(RAX as u32), nv],
                                ..Inst::default()
                            });
                        }
                        _ => unreachable!(),
                    }
                    flags = None;
                    cqo = false;
                }
                Mnemonic::Prefetcht0 | Mnemonic::Prefetcht1 | Mnemonic::Prefetchnta => {
                    // Prefetch is a no-op semantically
                }
                Mnemonic::Movzx => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    if insn.op1_kind() == OpKind::Register {
                        let src = read_op(1, &mut blk, &mut fresh)?;
                        if dst != src {
                            blk.insts.push(Inst::mov(dst, src));
                        }
                    } else if insn.op1_kind() == OpKind::Memory {
                        let base = insn.memory_base();
                        let index = insn.memory_index();
                        let scale = insn.memory_index_scale();
                        let disp = insn.memory_displacement64() as i64;
                        let Some(br) = iced_gpr_color(base) else {
                            return Err("movzx memory without base".to_owned());
                        };
                        let idx_val = if index != Register::None {
                            if scale != 1 || disp != 0 {
                                return Err("unsupported movzx memory scale/disp".to_owned());
                            }
                            let Some(ir) = iced_gpr_color(index) else {
                                return Err("movzx memory bad index".to_owned());
                            };
                            Value::VReg(ir)
                        } else {
                            Value::Imm(disp as u64)
                        };
                        blk.insts.push(Inst::new(Opcode::LoadByte, dst, Value::VReg(br), idx_val));
                    } else {
                        return Err("unsupported movzx memory".to_owned());
                    }
                    if let Value::VReg(r) = dst {
                        konst.remove(&r);
                    }
                    cqo = false;
                }
                Mnemonic::Lea => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    if insn.is_ip_rel_memory_operand() {
                        let disp_off = mi.at + mi.size - 4;
                        if let Some(rel) = relocs.get(&disp_off) {
                            let is_data = m.rodata.symbol(&rel.symbol).is_some()
                                || rel.symbol.starts_with(".L")
                                || rel.symbol.starts_with("__hi_");
                            let op = if is_data {
                                Opcode::DataAddr
                            } else {
                                Opcode::FuncAddr
                            };
                            blk.insts.push(Inst {
                                op,
                                dst,
                                target: rel.symbol.clone(),
                                ..Inst::default()
                            });
                        } else {
                            let target_addr = insn.ip_rel_memory_address() as usize;
                            let Some(callee_fm) = starts.get(&target_addr) else {
                                return Err(format!(
                                    "RIP-relative lea to unknown target {target_addr:#x}"
                                ));
                            };
                            blk.insts.push(Inst {
                                op: Opcode::FuncAddr,
                                dst,
                                target: callee_fm.name.clone(),
                                ..Inst::default()
                            });
                        }
                        if let Value::VReg(d) = dst {
                            konst.remove(&d);
                        }
                        cqo = false;
                        idx += 1;
                        continue;
                    }
                    let base = insn.memory_base();
                    let index = insn.memory_index();
                    let scale = insn.memory_index_scale();
                    let disp = insn.memory_displacement64() as i64;
                    if base == Register::RSP {
                        if is_entry
                            && index == Register::None
                            && (disp == frame || disp == frame + 8 * pushed.len() as i64)
                        {
                            blk.insts.push(Inst::new(Opcode::Argv, dst, Value::None, Value::None));
                            if let Value::VReg(r) = dst {
                                konst.remove(&r);
                            }
                            cqo = false;
                            idx += 1;
                            continue;
                        }
                        return Err("stack lea".to_owned());
                    }
                    let Some(br) = iced_gpr_color(base) else {
                        return Err("lea without base".to_owned());
                    };
                    let mut val = Value::VReg(br);
                    if index != Register::None {
                        let Some(ir) = iced_gpr_color(index) else {
                            return Err("lea bad index".to_owned());
                        };
                        let scaled = if scale == 1 {
                            Value::VReg(ir)
                        } else {
                            let sh = scale.trailing_zeros() as u64;
                            let t = fresh();
                            blk.insts
                                .push(Inst::new(Opcode::Shl, t, Value::VReg(ir), Value::Imm(sh)));
                            t
                        };
                        let t = if disp == 0 { dst } else { fresh() };
                        blk.insts.push(Inst::new(Opcode::Add, t, val, scaled));
                        val = t;
                    }
                    if disp != 0 {
                        blk.insts
                            .push(Inst::new(Opcode::Add, dst, val, Value::Imm(disp as u64)));
                    } else if val != dst {
                        blk.insts.push(Inst::mov(dst, val));
                    }
                    if let Value::VReg(d) = dst {
                        konst.remove(&d);
                    }
                    cqo = false;
                }
                Mnemonic::Add | Mnemonic::Sub | Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let rhs = read_op(1, &mut blk, &mut fresh)?;
                    if mn == Mnemonic::Xor && dst == rhs {
                        // xor r, r -> mov r, #0
                        blk.insts.push(Inst::mov(dst, Value::Imm(0)));
                        if let Value::VReg(d) = dst {
                            konst.insert(d, 0);
                        }
                    } else {
                        let op = match mn {
                            Mnemonic::Add => Opcode::Add,
                            Mnemonic::Sub => Opcode::Sub,
                            Mnemonic::And => Opcode::And,
                            Mnemonic::Or => Opcode::Or,
                            _ => Opcode::Xor,
                        };
                        blk.insts.push(Inst::new(op, dst, dst, rhs));
                        if let Value::VReg(d) = dst {
                            konst.remove(&d);
                        }
                    }
                    flags = None;
                    cqo = false;
                }
                Mnemonic::Neg => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    blk.insts.push(Inst::new(Opcode::Sub, dst, Value::Imm(0), dst));
                    if let Value::VReg(d) = dst {
                        konst.remove(&d);
                    }
                    flags = None;
                    cqo = false;
                }
                Mnemonic::Imul => {
                    if insn.op_count() == 1 {
                        let rhs = read_op(0, &mut blk, &mut fresh)?;
                        blk.insts.push(Inst::new(
                            Opcode::MulHi,
                            Value::VReg(RDX as u32),
                            Value::VReg(RAX as u32),
                            rhs,
                        ));
                    } else if insn.op_count() == 2 {
                        let dst = read_op(0, &mut blk, &mut fresh)?;
                        let rhs = read_op(1, &mut blk, &mut fresh)?;
                        blk.insts.push(Inst::new(Opcode::Mul, dst, dst, rhs));
                    } else {
                        let dst = read_op(0, &mut blk, &mut fresh)?;
                        let a = read_op(1, &mut blk, &mut fresh)?;
                        let b = read_op(2, &mut blk, &mut fresh)?;
                        blk.insts.push(Inst::new(Opcode::Mul, dst, a, b));
                    }
                    flags = None;
                    cqo = false;
                }
                Mnemonic::Mul => {
                    let rhs = read_op(0, &mut blk, &mut fresh)?;
                    blk.insts.push(Inst::new(
                        Opcode::UMulHi,
                        Value::VReg(RDX as u32),
                        Value::VReg(RAX as u32),
                        rhs,
                    ));
                    flags = None;
                    cqo = false;
                }
                Mnemonic::Cqo => {
                    cqo = true;
                }
                Mnemonic::Idiv => {
                    if !cqo {
                        return Err("idiv without cqo".to_owned());
                    }
                    let rhs = read_op(0, &mut blk, &mut fresh)?;
                    let a_copy = fresh();
                    let b_copy = fresh();
                    blk.insts.push(Inst::mov(a_copy, Value::VReg(RAX as u32)));
                    blk.insts.push(Inst::mov(b_copy, rhs));
                    blk.insts.push(Inst::new(
                        Opcode::Div,
                        Value::VReg(RAX as u32),
                        a_copy,
                        b_copy,
                    ));
                    blk.insts.push(Inst::new(
                        Opcode::Mod,
                        Value::VReg(RDX as u32),
                        a_copy,
                        b_copy,
                    ));
                    cqo = false;
                }
                Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Sar => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let cnt = read_op(1, &mut blk, &mut fresh)?;
                    let op = if mn == Mnemonic::Sar {
                        Opcode::Sar
                    } else {
                        Opcode::Shl
                    };
                    blk.insts.push(Inst::new(op, dst, dst, cnt));
                    flags = None;
                }
                Mnemonic::Shlx | Mnemonic::Sarx => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let src = read_op(1, &mut blk, &mut fresh)?;
                    let cnt = read_op(2, &mut blk, &mut fresh)?;
                    let op = if mn == Mnemonic::Sarx {
                        Opcode::Sar
                    } else {
                        Opcode::Shl
                    };
                    blk.insts.push(Inst::new(op, dst, src, cnt));
                }
                Mnemonic::Andn => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let inv = read_op(1, &mut blk, &mut fresh)?;
                    let keep = read_op(2, &mut blk, &mut fresh)?;
                    blk.insts.push(Inst::new(Opcode::AndNot, dst, keep, inv));
                }
                Mnemonic::Popcnt | Mnemonic::Lzcnt | Mnemonic::Tzcnt => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let src = read_op(1, &mut blk, &mut fresh)?;
                    let op = match mn {
                        Mnemonic::Popcnt => Opcode::Popcnt,
                        Mnemonic::Lzcnt => Opcode::Clz,
                        _ => Opcode::Ctz,
                    };
                    blk.insts.push(Inst::new(op, dst, src, Value::None));
                }
                Mnemonic::Cmp => {
                    let a = read_op(0, &mut blk, &mut fresh)?;
                    let b = read_op(1, &mut blk, &mut fresh)?;
                    let ta = fresh();
                    let tb = fresh();
                    blk.insts.push(Inst::mov(ta, a));
                    blk.insts.push(Inst::mov(tb, b));
                    flags = Some((Cond::Eq, ta, tb));
                }
                Mnemonic::Test => {
                    let a = read_op(0, &mut blk, &mut fresh)?;
                    let b = read_op(1, &mut blk, &mut fresh)?;
                    let ta = fresh();
                    blk.insts.push(Inst::mov(ta, a));
                    if a == b {
                        flags = Some((Cond::Eq, ta, Value::Imm(0)));
                    } else {
                        let tb = fresh();
                        blk.insts.push(Inst::mov(tb, b));
                        flags = Some((Cond::TestZ, ta, tb));
                    }
                }
                Mnemonic::Sete
                | Mnemonic::Setne
                | Mnemonic::Setl
                | Mnemonic::Setle
                | Mnemonic::Setg
                | Mnemonic::Setge => {
                    let Some((fkind, fa, fb)) = flags else {
                        return Err("setcc without flags".to_owned());
                    };
                    let mut c = iced_jcc_cond(mn).unwrap();
                    if fkind == Cond::TestZ {
                        c = if c == Cond::Eq {
                            Cond::TestZ
                        } else {
                            Cond::TestNZ
                        };
                    }
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    if let Some(set_op) = c.to_set_op() {
                        blk.insts.push(Inst::new(set_op, dst, fa, fb));
                    } else {
                        blk.insts.push(Inst {
                            op: Opcode::Select,
                            cmp: c,
                            dst,
                            a: fa,
                            b: fb,
                            c: Value::Imm(1),
                            d: Value::Imm(0),
                            ..Inst::default()
                        });
                    }
                }
                Mnemonic::Cmove
                | Mnemonic::Cmovne
                | Mnemonic::Cmovl
                | Mnemonic::Cmovle
                | Mnemonic::Cmovg
                | Mnemonic::Cmovge => {
                    let Some((fkind, fa, fb)) = flags else {
                        return Err("cmovcc without flags".to_owned());
                    };
                    let mut c = iced_jcc_cond(mn).unwrap();
                    if fkind == Cond::TestZ {
                        c = if c == Cond::Eq {
                            Cond::TestZ
                        } else {
                            Cond::TestNZ
                        };
                    }
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let src = read_op(1, &mut blk, &mut fresh)?;
                    blk.insts.push(Inst {
                        op: Opcode::Select,
                        cmp: c,
                        dst,
                        a: fa,
                        b: fb,
                        c: src,
                        d: dst,
                        ..Inst::default()
                    });
                }
                Mnemonic::Call => {
                    if let Some(tgt) = mi.target {
                        let Some(callee_fm) = starts.get(&tgt) else {
                            return Err(format!("call to unknown target {tgt:#x}"));
                        };
                        let Some(sig) = sigs.get(&callee_fm.name) else {
                            return Err(format!("call to {:?} lacks signature", callee_fm.name));
                        };
                        if sig.c.is_some() {
                            return Err("C ABI call kept at level-1".to_owned());
                        }
                        let locs = rf.arg_locs(sig);
                        let mut args = SmallVec::with_capacity(locs.len());
                        for &l in &locs {
                            if l >= 0 {
                                args.push(Value::VReg(l as u32));
                            } else {
                                let w = (-1 - l) as usize;
                                let v = out_args
                                    .get(&w)
                                    .copied()
                                    .ok_or_else(|| format!("missing outgoing arg {w}"))?;
                                args.push(v);
                            }
                        }
                        let rc = rf.result_color(sig);
                        let dst = if rc >= 0 {
                            Value::VReg(rc as u32)
                        } else {
                            Value::None
                        };
                        let mut ci = Inst::call(dst, &callee_fm.name, args);
                        ci.scope = NON_TAIL_CALL_SCOPE;
                        blk.insts.push(ci);
                    } else {
                        // Indirect call (`call r/m64`): look up signature in FuncMapExt or orig.
                        let sig_text = ext
                            .and_then(|e| e.indirect.get(&(mi.at - fm.offset)).cloned())
                            .or_else(|| {
                                orig.blocks
                                    .iter()
                                    .flat_map(|b| &b.insts)
                                    .find(|i| i.op == Opcode::CallIndirect)
                                    .map(|i| i.target.clone())
                            })
                            .ok_or_else(|| "indirect call missing signature metadata".to_owned())?;
                        let sig = parse_indirect_sig(&sig_text)
                            .map_err(|e| format!("bad indirect sig {sig_text:?}: {e}"))?;
                        let callee_val = read_op(0, &mut blk, &mut fresh)?;
                        let locs = rf.arg_locs(&sig);
                        let mut args = SmallVec::with_capacity(locs.len());
                        for &l in &locs {
                            if l >= 0 {
                                args.push(Value::VReg(l as u32));
                            } else {
                                let w = (-1 - l) as usize;
                                let v = out_args
                                    .get(&w)
                                    .copied()
                                    .ok_or_else(|| format!("missing indirect stack arg {w}"))?;
                                args.push(v);
                            }
                        }
                        let rc = rf.result_color(&sig);
                        let dst = if rc >= 0 {
                            Value::VReg(rc as u32)
                        } else {
                            Value::None
                        };
                        blk.insts.push(Inst {
                            op: Opcode::CallIndirect,
                            dst,
                            a: callee_val,
                            target: sig_text,
                            args,
                            scope: NON_TAIL_CALL_SCOPE,
                            ..Inst::default()
                        });
                    }
                    flags = None;
                    konst.clear();
                    out_args.clear();
                }
                Mnemonic::Ret => {
                    let rc = rf.result_color(&orig.signature());
                    let rv = if rc >= 0 {
                        Value::VReg(rc as u32)
                    } else {
                        Value::Imm(0)
                    };
                    term = Some(Term::ret(rv));
                    break;
                }
                Mnemonic::Syscall => {
                    if konst.get(&(RAX as u32)).copied() == Some(X86_EXIT_GROUP) {
                        let code = konst
                            .get(&(RDI as u32))
                            .map_or(Value::VReg(RDI as u32), |&v| Value::Imm(v));
                        term = Some(Term::exit(code));
                        break;
                    }
                    if let Some(&num) = konst.get(&(RAX as u32))
                        && let Some((name, args)) = reverse_linux_syscall(
                            Target::X86_64,
                            num,
                            &[RDI as u32, RSI as u32, RDX as u32, R10 as u32, 8, 9],
                            &konst,
                        )
                    {
                        blk.insts.push(Inst {
                            op: Opcode::Sys,
                            dst: Value::VReg(RAX as u32),
                            target: name,
                            args,
                            ..Inst::default()
                        });
                        konst.remove(&(RAX as u32));
                        flags = None;
                        cqo = false;
                        idx += 1;
                        continue;
                    }
                    return Err("non-exit syscall kept at level-1".to_owned());
                }
                Mnemonic::Jmp => {
                    if mi.target.is_none() {
                        // Indirect tail jump (`jmp rax`)
                        let sig_text = ext
                            .and_then(|e| e.indirect.get(&(mi.at - fm.offset)).cloned())
                            .or_else(|| {
                                orig.blocks
                                    .iter()
                                    .flat_map(|b| &b.insts)
                                    .find(|i| i.op == Opcode::CallIndirect)
                                    .map(|i| i.target.clone())
                            })
                            .ok_or_else(|| "indirect tail jmp missing signature".to_owned())?;
                        let sig = parse_indirect_sig(&sig_text)
                            .map_err(|e| format!("bad indirect tail sig: {e}"))?;
                        let callee_val = read_op(0, &mut blk, &mut fresh)?;
                        let locs = rf.arg_locs(&sig);
                        let mut args = SmallVec::with_capacity(locs.len());
                        for &l in &locs {
                            if l >= 0 {
                                args.push(Value::VReg(l as u32));
                            } else {
                                let w = (-1 - l) as usize;
                                let v = out_args
                                    .get(&w)
                                    .copied()
                                    .ok_or_else(|| format!("missing indirect tail stack arg {w}"))?;
                                args.push(v);
                            }
                        }
                        let rc = rf.result_color(&sig);
                        let dst = if rc >= 0 {
                            Value::VReg(rc as u32)
                        } else {
                            Value::None
                        };
                        blk.insts.push(Inst {
                            op: Opcode::CallIndirect,
                            dst,
                            a: callee_val,
                            target: sig_text,
                            args,
                            scope: TAIL_JUMP_SCOPE,
                            ..Inst::default()
                        });
                        term = Some(Term::ret(dst));
                        break;
                    }
                    let tgt = mi.target.unwrap();
                    if let Some(rel) = relocs.get(&(mi.at + 1))
                        && rel.symbol == crate::common::RT_HALT
                    {
                        term = Some(Term::exit(Value::VReg(RDI as u32)));
                        break;
                    }
                    if tgt >= start && tgt < end {
                        term = Some(Term::branch(lift_label(tgt)));
                    } else if let Some(callee_fm) = starts.get(&tgt)
                        && let Some(sig) = sigs.get(&callee_fm.name)
                        && sig.c.is_none()
                    {
                        let locs = rf.arg_locs(sig);
                        let mut args = SmallVec::with_capacity(locs.len());
                        for &l in &locs {
                            if l >= 0 {
                                args.push(Value::VReg(l as u32));
                            } else {
                                let w = (-1 - l) as usize;
                                let v = out_args
                                    .get(&w)
                                    .copied()
                                    .ok_or_else(|| format!("tail jump missing stack arg {w}"))?;
                                args.push(v);
                            }
                        }
                        let rc = rf.result_color(sig);
                        let dst = if rc >= 0 {
                            Value::VReg(rc as u32)
                        } else {
                            Value::None
                        };
                        let mut ci = Inst::call(dst, &callee_fm.name, args);
                        ci.scope = TAIL_JUMP_SCOPE;
                        blk.insts.push(ci);
                        term = Some(Term::ret(dst));
                    } else {
                        return Err(format!("jmp to unknown target {tgt:#x}"));
                    }
                    break;
                }
                Mnemonic::Je
                | Mnemonic::Jne
                | Mnemonic::Jl
                | Mnemonic::Jle
                | Mnemonic::Jg
                | Mnemonic::Jge => {
                    let Some((fkind, fa, fb)) = flags else {
                        return Err("jcc without flags".to_owned());
                    };
                    let mut c = iced_jcc_cond(mn).unwrap();
                    if fkind == Cond::TestZ {
                        c = if c == Cond::Eq {
                            Cond::TestZ
                        } else {
                            Cond::TestNZ
                        };
                    }
                    let tgt = mi.target.ok_or_else(|| "jcc without target".to_owned())?;
                    let els = if idx + 1 < last && insts[idx + 1].insn.mnemonic() == Mnemonic::Jmp {
                        let et = insts[idx + 1]
                            .target
                            .ok_or_else(|| "else jmp without target".to_owned())?;
                        lift_label(et)
                    } else {
                        next_label
                            .clone()
                            .ok_or_else(|| "jcc falls off end".to_owned())?
                    };
                    term = Some(Term::if_branch(c, fa, fb, lift_label(tgt), els));
                    break;
                }
                Mnemonic::Xorpd => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let rhs = read_op(1, &mut blk, &mut fresh)?;
                    if dst == rhs {
                        blk.insts.push(Inst::mov(dst, Value::Imm(0)));
                    } else {
                        blk.insts.push(Inst::new(Opcode::Xor, dst, dst, rhs));
                    }
                    if let Value::VReg(d) = dst {
                        konst.remove(&d);
                    }
                }
                Mnemonic::Cvtsi2sd => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let src = read_op(1, &mut blk, &mut fresh)?;
                    blk.insts.push(Inst::new(Opcode::IntToFloat, dst, src, Value::None));
                    if let Value::VReg(d) = dst {
                        konst.remove(&d);
                    }
                }
                Mnemonic::Cmpsd => {
                    // cmpsd xmmD, src, pred; movq r10, xmmD; and r10, 1
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let rhs = read_op(1, &mut blk, &mut fresh)?;
                    let pred = insn.immediate8();
                    let fop = match pred {
                        0 => Opcode::FEq,
                        1 => Opcode::FLt,
                        2 => Opcode::FLe,
                        4 => Opcode::FNe,
                        _ => return Err(format!("unsupported cmpsd predicate {pred}")),
                    };
                    if idx + 2 < last
                        && insts[idx + 1].insn.mnemonic() == Mnemonic::Movq
                        && iced_gpr_color(insts[idx + 1].insn.op0_register()) == Some(R10 as u32)
                        && iced_reg_color(insts[idx + 1].insn.op1_register())
                            == iced_reg_color(insn.op0_register())
                        && insts[idx + 2].insn.mnemonic() == Mnemonic::And
                        && iced_gpr_color(insts[idx + 2].insn.op0_register()) == Some(R10 as u32)
                        && iced_imm(&insts[idx + 2].insn, 1) == Some(1)
                    {
                        blk.insts.push(Inst::new(fop, Value::VReg(R10 as u32), dst, rhs));
                        konst.remove(&(R10 as u32));
                        flags = None;
                        cqo = false;
                        idx += 3;
                        continue;
                    }
                    return Err("unmatched cmpsd sequence".to_owned());
                }
                Mnemonic::Addsd | Mnemonic::Subsd | Mnemonic::Mulsd | Mnemonic::Divsd | Mnemonic::Sqrtsd => {
                    let dst = read_op(0, &mut blk, &mut fresh)?;
                    let rhs = read_op(1, &mut blk, &mut fresh)?;
                    let op = match mn {
                        Mnemonic::Addsd => Opcode::FAdd,
                        Mnemonic::Subsd => Opcode::FSub,
                        Mnemonic::Mulsd => Opcode::FMul,
                        Mnemonic::Divsd => Opcode::FDiv,
                        _ => Opcode::FSqrt,
                    };
                    if op == Opcode::FSqrt {
                        blk.insts.push(Inst::new(op, dst, rhs, Value::None));
                    } else {
                        blk.insts.push(Inst::new(op, dst, dst, rhs));
                    }
                }
                _ => return Err(format!("unsupported x86-64 instruction {mn:?} at {:#x}", mi.at)),
            }
            idx += 1;
        }

        blk.term = match term {
            Some(t) => t,
            None => Term::branch(
                next_label.ok_or_else(|| format!("block {} falls off end", blk.label))?,
            ),
        };
        lifted_blocks.push(blk);
    }

    let _ = (R14, RBP, RCX, RSI, RSP, call_sig);
    finalize_lifted(orig, is_entry, rf, lifted_blocks)
}

type X86MacroTable = (HashMap<usize, (usize, Vec<Inst>)>, HashSet<usize>);

#[allow(clippy::too_many_arguments)]
fn collapse_x86_macros(
    code: &[u8],
    insts: &[DecodedX86],
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    start: usize,
    end: usize,
    slot_base: i64,
    out_bytes: i64,
    incoming_stack_base: i64,
) -> X86MacroTable {
    let mut macros: HashMap<usize, (usize, Vec<Inst>)> = HashMap::new();
    let mut internal: HashSet<usize> = HashSet::new();

    let mut addr_to_idx: HashMap<usize, usize> = HashMap::with_capacity(insts.len());
    for (i, mi) in insts.iter().enumerate() {
        addr_to_idx.insert(mi.at, i);
    }

    // Pre-encode all `Opcode::Vector`, `Opcode::Spawn`, `Opcode::Join` instructions in `orig`.
    let macro_insts: Vec<(Inst, Vec<u8>, Option<usize>)> = orig
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i.op, Opcode::Vector | Opcode::Spawn | Opcode::Join))
        .filter_map(|vi| {
            crate::encode_x86_64::encode_macro_inst(m, slot_base as i32, vi)
                .map(|(bytes, disp)| (vi.clone(), bytes, disp))
        })
        .collect();

    // Detect shared out-of-line overflow trap address:
    // hosted: `[call hi%flush;] mov edi, 74; mov eax, 231; syscall`
    // freestanding: `[call hi%flush;] mov edi, 74; jmp hi%halt`
    let is_overflow_trap = |target_addr: usize| -> bool {
        let Some(&ti) = addr_to_idx.get(&target_addr) else {
            return false;
        };
        let mut k = ti;
        if k < insts.len() && insts[k].is_call {
            k += 1; // optional hi%flush
        }
        k + 1 < insts.len()
            && insts[k].insn.mnemonic() == Mnemonic::Mov
            && iced_gpr_color(insts[k].insn.op0_register()) == Some(RDI as u32)
            && iced_imm(&insts[k].insn, 1) == Some(hi_mir::OVERFLOW_EXIT_CODE)
            && (insts[k + 1].insn.mnemonic() == Mnemonic::Jmp
                || (k + 2 < insts.len()
                    && insts[k + 1].insn.mnemonic() == Mnemonic::Mov
                    && insts[k + 2].insn.mnemonic() == Mnemonic::Syscall))
    };

    let decode_slot_or_reg = |insn: &iced_x86::Instruction, op_idx: u32| -> Option<Value> {
        match insn.op_kind(op_idx) {
            OpKind::Register => iced_reg_color(insn.op_register(op_idx)).map(Value::VReg),
            OpKind::Memory => {
                if insn.is_ip_rel_memory_operand()
                    || insn.memory_base() != Register::RSP
                    || insn.memory_index() != Register::None
                {
                    return None;
                }
                let disp = insn.memory_displacement64() as i64;
                if disp >= slot_base && disp < incoming_stack_base && (disp - slot_base) % 8 == 0 {
                    Some(Value::StackSlot((disp - slot_base) as u32))
                } else {
                    let _ = out_bytes;
                    None
                }
            }
            _ => iced_imm(insn, op_idx).map(Value::Imm),
        }
    };

    let mut i = 0usize;
    while i < insts.len() {
        // 0. Try matching `AddChecked` / `SubChecked` / `MulChecked` (`add`/`sub`/`imul` + `jo overflow_trap`).
        if i + 1 < insts.len()
            && insts[i + 1].insn.mnemonic() == Mnemonic::Jo
            && let Some(ovf_tgt) = insts[i + 1].target
            && is_overflow_trap(ovf_tgt)
        {
            let insn = &insts[i].insn;
            let checked_inst = match insn.mnemonic() {
                Mnemonic::Add => {
                    if let (Some(d), Some(r)) = (
                        decode_slot_or_reg(insn, 0),
                        decode_slot_or_reg(insn, 1),
                    ) {
                        Some(Inst::new(Opcode::AddChecked, d, d, r))
                    } else {
                        None
                    }
                }
                Mnemonic::Sub => {
                    if let (Some(d), Some(r)) = (
                        decode_slot_or_reg(insn, 0),
                        decode_slot_or_reg(insn, 1),
                    ) {
                        Some(Inst::new(Opcode::SubChecked, d, d, r))
                    } else {
                        None
                    }
                }
                Mnemonic::Imul => {
                    if insn.op_count() == 2 {
                        if let (Some(d), Some(r)) = (
                            decode_slot_or_reg(insn, 0),
                            decode_slot_or_reg(insn, 1),
                        ) {
                            Some(Inst::new(Opcode::MulChecked, d, d, r))
                        } else {
                            None
                        }
                    } else if insn.op_count() == 3 {
                        if let (Some(d), Some(a), Some(b)) = (
                            decode_slot_or_reg(insn, 0),
                            decode_slot_or_reg(insn, 1),
                            decode_slot_or_reg(insn, 2),
                        ) {
                            Some(Inst::new(Opcode::MulChecked, d, a, b))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(ci) = checked_inst {
                internal.insert(i);
                internal.insert(i + 1);
                macros.insert(i, (i + 2, vec![ci]));
                i += 2;
                continue;
            }
        }

        // 1. Try matching `Opcode::Vector` / `Opcode::Spawn` / `Opcode::Join` bit-for-bit.
        if !macro_insts.is_empty() {
            let at = insts[i].at;
            let mut matched = None;
            for (vi, bytes, call_disp) in &macro_insts {
                if at + bytes.len() > end {
                    continue;
                }
                let slice = &code[at..at + bytes.len()];
                let bytes_match = match call_disp {
                    None => slice == bytes.as_slice(),
                    Some(disp_off) => {
                        let d = *disp_off;
                        d + 4 <= bytes.len()
                            && slice[..d] == bytes[..d]
                            && slice[d + 4..] == bytes[d + 4..]
                            && {
                                let rel = i32::from_le_bytes(slice[d..d + 4].try_into().unwrap());
                                let target = ((at + d + 4) as i64 + rel as i64) as usize;
                                starts.get(&target).is_some_and(|fm| fm.name == vi.target)
                            }
                    }
                };
                if bytes_match {
                    let end_at = at + bytes.len();
                    let end_idx = if end_at == end {
                        Some(insts.len())
                    } else {
                        addr_to_idx.get(&end_at).copied()
                    };
                    if let Some(ei) = end_idx {
                        matched = Some((ei, vi.clone()));
                        break;
                    }
                }
            }
            if let Some((ei, vi)) = matched {
                for k in i..ei {
                    internal.insert(k);
                }
                macros.insert(i, (ei, vec![vi]));
                i = ei;
                continue;
            }
        }

        // 2. Try matching `Opcode::Alloc`:
        //   mov r11, r14; sub r11, r15; shr r11, 3;
        //   [optional mov r10, words]; cmp r11, w; jae ok;
        //   [optional call flush]; mov edi, 71; mov eax, 231; syscall (or jmp halt);
        //   ok: lea r11, [r15 + w*8]; mov dst, r15; mov r15, r11
        if i + 9 < insts.len()
            && insts[i].insn.mnemonic() == Mnemonic::Mov
            && iced_gpr_color(insts[i].insn.op0_register()) == Some(R11 as u32)
            && iced_gpr_color(insts[i].insn.op1_register()) == Some(R14 as u32)
            && insts[i + 1].insn.mnemonic() == Mnemonic::Sub
            && iced_gpr_color(insts[i + 1].insn.op0_register()) == Some(R11 as u32)
            && iced_gpr_color(insts[i + 1].insn.op1_register()) == Some(R15 as u32)
            && insts[i + 2].insn.mnemonic() == Mnemonic::Shr
            && iced_gpr_color(insts[i + 2].insn.op0_register()) == Some(R11 as u32)
            && iced_imm(&insts[i + 2].insn, 1) == Some(3)
        {
            let mut k = i + 3;
            let mut loaded_r10: Option<Value> = None;
            if k < insts.len()
                && insts[k].insn.mnemonic() == Mnemonic::Mov
                && insts[k].insn.op0_kind() == OpKind::Register
                && iced_gpr_color(insts[k].insn.op0_register()) == Some(R10 as u32)
            {
                loaded_r10 = decode_slot_or_reg(&insts[k].insn, 1);
                k += 1;
            }
            if k + 1 < insts.len()
                && insts[k].insn.mnemonic() == Mnemonic::Cmp
                && iced_gpr_color(insts[k].insn.op0_register()) == Some(R11 as u32)
                && insts[k + 1].insn.mnemonic() == Mnemonic::Jae
                && let Some(ok_addr) = insts[k + 1].target
                && ok_addr >= start
                && ok_addr < end
                && let Some(&ok_idx) = addr_to_idx.get(&ok_addr)
                && ok_idx > k + 1
                && ok_idx + 2 < insts.len()
            {
                let cmp_rhs = decode_slot_or_reg(&insts[k].insn, 1);
                let words_val = match (cmp_rhs, loaded_r10) {
                    (Some(Value::VReg(r)), Some(w)) if r == R10 as u32 => Some(w),
                    (Some(w), None) => Some(w),
                    _ => None,
                };
                // Verify trap path ends with `mov edi, 71; mov eax, 231; syscall` (or freestanding jmp).
                let mut trap_k = k + 2;
                if trap_k < ok_idx && insts[trap_k].is_call {
                    trap_k += 1;
                }
                let trap_ok = if trap_k + 3 == ok_idx {
                    insts[trap_k].insn.mnemonic() == Mnemonic::Mov
                        && iced_gpr_color(insts[trap_k].insn.op0_register()) == Some(RDI as u32)
                        && iced_imm(&insts[trap_k].insn, 1) == Some(ALLOC_TRAP_CODE)
                        && insts[trap_k + 1].insn.mnemonic() == Mnemonic::Mov
                        && iced_gpr_color(insts[trap_k + 1].insn.op0_register()) == Some(RAX as u32)
                        && iced_imm(&insts[trap_k + 1].insn, 1) == Some(X86_EXIT_GROUP)
                        && insts[trap_k + 2].insn.mnemonic() == Mnemonic::Syscall
                } else if trap_k + 2 == ok_idx && m.freestanding {
                    insts[trap_k].insn.mnemonic() == Mnemonic::Mov
                        && iced_gpr_color(insts[trap_k].insn.op0_register()) == Some(RDI as u32)
                        && iced_imm(&insts[trap_k].insn, 1) == Some(ALLOC_TRAP_CODE)
                        && insts[trap_k + 1].insn.mnemonic() == Mnemonic::Jmp
                } else {
                    false
                };
                // Verify `ok: lea r11, [r15 + w*8]; mov dst, r15; mov r15, r11`.
                let lea_insn = &insts[ok_idx].insn;
                let lea_ok = lea_insn.mnemonic() == Mnemonic::Lea
                    && iced_gpr_color(lea_insn.op0_register()) == Some(R11 as u32)
                    && iced_gpr_color(lea_insn.memory_base()) == Some(R15 as u32)
                    && match cmp_rhs {
                        Some(Value::Imm(v)) => {
                            lea_insn.memory_index() == Register::None
                                && lea_insn.memory_displacement64() as i64 == (v as i64) * 8
                        }
                        Some(Value::VReg(wr)) => {
                            iced_gpr_color(lea_insn.memory_index()) == Some(wr)
                                && lea_insn.memory_index_scale() == 8
                                && lea_insn.memory_displacement64() == 0
                        }
                        _ => false,
                    };
                let mov_dst = &insts[ok_idx + 1].insn;
                let mov_bump = &insts[ok_idx + 2].insn;
                let dst_val = if mov_dst.mnemonic() == Mnemonic::Mov
                    && mov_dst.op1_kind() == OpKind::Register
                    && iced_gpr_color(mov_dst.op1_register()) == Some(R15 as u32)
                {
                    decode_slot_or_reg(mov_dst, 0)
                } else {
                    None
                };
                let bump_ok = mov_bump.mnemonic() == Mnemonic::Mov
                    && mov_bump.op0_kind() == OpKind::Register
                    && mov_bump.op1_kind() == OpKind::Register
                    && iced_gpr_color(mov_bump.op0_register()) == Some(R15 as u32)
                    && iced_gpr_color(mov_bump.op1_register()) == Some(R11 as u32);

                if trap_ok
                    && lea_ok
                    && bump_ok
                    && let (Some(dst), Some(words)) = (dst_val, words_val)
                {
                    let ei = ok_idx + 3;
                    for j in i..ei {
                        internal.insert(j);
                    }
                    macros.insert(i, (ei, vec![Inst::new(Opcode::Alloc, dst, words, Value::None)]));
                    i = ei;
                    continue;
                }
            }
        }

        // 3. Try matching saturating `Opcode::FloatToInt` (12 instructions):
        //   [0] cvttsd2si r10, x
        //   [1] movabs r11, 0x8000000000000000
        //   [2] cmp r10, r11
        //   [3] jne done
        //   [4] ucomisd x, x
        //   [5] jp nan
        //   [6] xorpd xmm14, xmm14
        //   [7] ucomisd x, xmm14
        //   [8] jbe done
        //   [9] dec r10
        //   [10] jmp done
        //   [11] xor r10d, r10d
        if i + 12 <= insts.len()
            && insts[i].insn.mnemonic() == Mnemonic::Cvttsd2si
            && iced_gpr_color(insts[i].insn.op0_register()) == Some(R10 as u32)
            && let Some(x_color) = iced_xmm_color(insts[i].insn.op1_register())
        {
            let x_reg = insts[i].insn.op1_register();
            let nan_addr = insts[i + 11].at;
            let done_addr = if i + 12 < insts.len() {
                insts[i + 12].at
            } else {
                end
            };
            let ok = insts[i + 1].insn.mnemonic() == Mnemonic::Mov
                && iced_gpr_color(insts[i + 1].insn.op0_register()) == Some(R11 as u32)
                && iced_imm(&insts[i + 1].insn, 1) == Some(1u64 << 63)
                && insts[i + 2].insn.mnemonic() == Mnemonic::Cmp
                && iced_gpr_color(insts[i + 2].insn.op0_register()) == Some(R10 as u32)
                && iced_gpr_color(insts[i + 2].insn.op1_register()) == Some(R11 as u32)
                && insts[i + 3].insn.mnemonic() == Mnemonic::Jne
                && insts[i + 3].target == Some(done_addr)
                && insts[i + 4].insn.mnemonic() == Mnemonic::Ucomisd
                && insts[i + 4].insn.op0_register() == x_reg
                && insts[i + 4].insn.op1_register() == x_reg
                && insts[i + 5].insn.mnemonic() == Mnemonic::Jp
                && insts[i + 5].target == Some(nan_addr)
                && insts[i + 6].insn.mnemonic() == Mnemonic::Xorpd
                && iced_xmm_color(insts[i + 6].insn.op0_register()) == Some(XMM0_COLOR + 14)
                && iced_xmm_color(insts[i + 6].insn.op1_register()) == Some(XMM0_COLOR + 14)
                && insts[i + 7].insn.mnemonic() == Mnemonic::Ucomisd
                && insts[i + 7].insn.op0_register() == x_reg
                && iced_xmm_color(insts[i + 7].insn.op1_register()) == Some(XMM0_COLOR + 14)
                && insts[i + 8].insn.mnemonic() == Mnemonic::Jbe
                && insts[i + 8].target == Some(done_addr)
                && insts[i + 9].insn.mnemonic() == Mnemonic::Dec
                && iced_gpr_color(insts[i + 9].insn.op0_register()) == Some(R10 as u32)
                && insts[i + 10].insn.mnemonic() == Mnemonic::Jmp
                && insts[i + 10].target == Some(done_addr)
                && insts[i + 11].insn.mnemonic() == Mnemonic::Xor
                && iced_gpr_color(insts[i + 11].insn.op0_register()) == Some(R10 as u32)
                && iced_gpr_color(insts[i + 11].insn.op1_register()) == Some(R10 as u32);
            if ok {
                let ei = i + 12;
                for j in i..ei {
                    internal.insert(j);
                }
                macros.insert(
                    i,
                    (
                        ei,
                        vec![Inst::new(
                            Opcode::FloatToInt,
                            Value::VReg(R10 as u32),
                            Value::VReg(x_color),
                            Value::None,
                        )],
                    ),
                );
                i = ei;
                continue;
            }
        }

        i += 1;
    }

    (macros, internal)
}

enum X86MemKind {
    Slot(u32),
    OutArg(usize),
    IncomingArg(usize),
    Elem {
        base: Value,
        index: Value,
        scale: u32,
        disp: i64,
    },
}

// ===========================================================================
// 2. AArch64 Lifter
// ===========================================================================

pub fn lift_aarch64(
    insts: &[DecodedArm64],
    fm: &FuncMap,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    lift_aarch64_ext(insts, fm, None, orig, m, starts, relocs, rf)
}

#[allow(clippy::too_many_arguments)]
pub fn lift_aarch64_ext(
    insts: &[DecodedArm64],
    fm: &FuncMap,
    ext: Option<&FuncMapExt>,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    if insts.is_empty() {
        return Err("no AArch64 instructions".to_owned());
    }
    let is_entry = !m.entry.is_empty() && orig.name == m.entry;
    let has_heap = m.heap
        || hi_mir::uses_op(orig, Opcode::HeapMark)
        || hi_mir::uses_op(orig, Opcode::HeapReset);
    if orig.c.is_some() {
        return Err("C ABI AArch64 function kept at level-1".to_owned());
    }
    let sigs = m.signatures();

    // Parse startup runtime prefix (for entry) then prologue: sub sp / >4096B probe loop; stp/str saved regs.
    let mut body = 0usize;
    if is_entry && !m.freestanding {
        let Some(prefix) = crate::encode_aarch64::entry_runtime_prefix(m) else {
            return Err("entry AArch64 startup prologue kept at level-1".to_owned());
        };
        let nwords = prefix.len() / 4;
        if nwords > insts.len() {
            return Err("entry AArch64 startup prologue shorter than expected".to_owned());
        }
        for i in 0..nwords {
            let want = u32::from_le_bytes(prefix[4 * i..4 * i + 4].try_into().unwrap());
            if insts[i].word != want {
                return Err(format!(
                    "entry AArch64 startup word {i} mismatch: got {:#010x}, want {want:#010x}",
                    insts[i].word
                ));
            }
        }
        body = nwords;
    }
    let mut frame = 0usize;
    // Recognize >4096-byte stack-probe loop:
    //   movz x16, #pages; sub sp, sp, #4096; str xzr, [sp]; sub x16, x16, #1; cbnz x16, -12; [sub sp, #tail; str xzr, [sp]]
    if body + 4 < insts.len()
        && (insts[body].word & 0xff80_001f) == 0xd280_0010
        && insts[body + 1].word == 0xd140_07ff
        && insts[body + 2].word == 0xf900_03ff
        && (insts[body + 4].word & 0xff00_001f) == 0xb500_0010
    {
        let pages = ((insts[body].word >> 5) & 0xffff) as usize;
        frame = pages * 4096;
        body += 5;
        while body < insts.len() && (insts[body].word & 0xff80_03ff) == 0xd100_03ff {
            let w = insts[body].word;
            let sh = (w >> 22) & 1;
            let imm12 = ((w >> 10) & 0xfff) as usize;
            frame += if sh != 0 { imm12 << 12 } else { imm12 };
            body += 1;
        }
        if body < insts.len() && insts[body].word == 0xf900_03ff {
            body += 1;
        }
    } else {
        while body < insts.len() {
            let w = insts[body].word;
            if (w & 0xff80_03ff) == 0xd100_03ff {
                let sh = (w >> 22) & 1;
                let imm12 = ((w >> 10) & 0xfff) as usize;
                frame += if sh != 0 { imm12 << 12 } else { imm12 };
                body += 1;
                continue;
            }
            break;
        }
    }
    let out_bytes = outgoing_bytes(orig, rf, &sigs);
    let is_arm_callee_gpr = |r: u32| (19..=30).contains(&r);
    let is_arm_callee_fp = |r: u32| (8..=15).contains(&r);
    let mut saved_count = 0usize;
    while body < insts.len() {
        let w = insts[body].word;
        let rn = (w >> 5) & 31;
        let rt = w & 31;
        let rt2 = (w >> 10) & 31;
        let expected_off = out_bytes + 8 * saved_count;
        if rn == 31 && (w & 0xffc0_0000) == 0xa900_0000 {
            let imm7 = (((w >> 15) & 0x7f) as i32) << 25 >> 25;
            if imm7 >= 0
                && (imm7 as usize) * 8 == expected_off
                && is_arm_callee_gpr(rt)
                && is_arm_callee_gpr(rt2)
            {
                saved_count += 2;
                body += 1;
                continue;
            }
        }
        if rn == 31 && (w & 0xffc0_0000) == 0x6d00_0000 {
            let imm7 = (((w >> 15) & 0x7f) as i32) << 25 >> 25;
            if imm7 >= 0
                && (imm7 as usize) * 8 == expected_off
                && is_arm_callee_fp(rt)
                && is_arm_callee_fp(rt2)
            {
                saved_count += 2;
                body += 1;
                continue;
            }
        }
        if rn == 31 && (w & 0xffc0_0000) == 0xf900_0000 {
            let off = (((w >> 10) & 0xfff) as usize) * 8;
            if off == expected_off && is_arm_callee_gpr(rt) {
                saved_count += 1;
                body += 1;
                continue;
            }
        }
        if rn == 31 && (w & 0xffc0_0000) == 0xfd00_0000 {
            let off = (((w >> 10) & 0xfff) as usize) * 8;
            if off == expected_off && is_arm_callee_fp(rt) {
                saved_count += 1;
                body += 1;
                continue;
            }
        }
        break;
    }
    if body >= insts.len() {
        return Err("no AArch64 body instructions".to_owned());
    }
    let insts = &insts[body..];
    let slot_base = out_bytes + 8 * saved_count;

    let start = insts[0].at;
    let end = fm.offset + fm.size;

    // Pre-pass: collapse AArch64 multi-instruction macros (`Vector`, `Spawn`, `Join`,
    // `Alloc`, `AddChecked`, `SubChecked`, `MulChecked`).
    let (arm_macros, arm_macro_internal) =
        collapse_arm_macros(insts, orig, m, starts, slot_base);

    let leaders = split_leaders(
        insts.len(),
        |i| insts[i].at,
        |i| {
            if arm_macro_internal.contains(&i) {
                None
            } else {
                insts[i].target
            }
        },
        |i| insts[i].is_call,
        |i| {
            if arm_macro_internal.contains(&i) {
                return false;
            }
            let w = insts[i].word;
            (insts[i].is_branch && !insts[i].is_call)
                || w == crate::encode_aarch64::ARM_RET
                || w == crate::encode_aarch64::ARM_SVC
                || (w & 0xffff_fc1f) == crate::encode_aarch64::ARM_BR
        },
        start,
        end,
    );

    let mut temp = LIFT_TEMP0;
    let mut fresh = || -> Value {
        let v = Value::VReg(temp);
        temp += 1;
        v
    };

    let mut lifted_blocks = Vec::with_capacity(leaders.len());
    for (k, &first) in leaders.iter().enumerate() {
        let last = if k + 1 < leaders.len() {
            leaders[k + 1]
        } else {
            insts.len()
        };
        let next_label = if last < insts.len() {
            Some(lift_label(insts[last].at))
        } else {
            None
        };
        let mut blk = Block::new(lift_label(insts[first].at));

        let mut flags: Option<(u8, Value, Value)> = None; // (0=cmp, 1=tst, 2=fcmp, a, b)
        let mut konst: HashMap<u32, u64> = HashMap::new();
        let mut out_args: HashMap<usize, Value> = HashMap::new();
        let mut term: Option<Term> = None;

        let mut idx = first;
        while idx < last {
            if let Some((macro_end, macro_insts)) = arm_macros.get(&idx) {
                for mi_inst in macro_insts {
                    blk.insts.push(mi_inst.clone());
                }
                flags = None;
                konst.clear();
                idx = *macro_end;
                continue;
            }
            let mi = &insts[idx];
            let w = mi.word;
            let rd = w & 31;
            let rn = (w >> 5) & 31;
            let rm = (w >> 16) & 31;
            let fp_col = |r: u32| Value::VReg(crate::encode_aarch64::V0_COLOR + r);

            let rval = |r: u32| -> Value {
                if r == 31 { Value::Imm(0) } else { Value::VReg(r) }
            };

            if w == crate::encode_aarch64::ARM_NOP {
                idx += 1;
                continue;
            }
            // Prefetch (PRFM / PRFUM)
            if (w & 0xffc0_0000) == 0xf980_0000 || (w & 0xffe0_0c00) == 0xf880_0000 {
                idx += 1;
                continue;
            }
            // Memory barriers: DMB ISH / DMB SY
            if w == crate::encode_aarch64::ARM_DMB_ISH || w == crate::encode_aarch64::ARM_DMB_SY {
                let kind = if w == crate::encode_aarch64::ARM_DMB_SY
                    || ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset)))
                {
                    FENCE_IO.to_owned()
                } else {
                    String::new()
                };
                blk.insts.push(Inst {
                    op: Opcode::Fence,
                    target: kind,
                    ..Inst::default()
                });
                idx += 1;
                continue;
            }
            // Atomics: LDAR / STLR / LSE LDADDAL / CASAL
            if (w & 0xffff_fc00) == 0xc8df_fc00 {
                blk.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: Value::VReg(rd),
                    target: hi_mir::ATOMIC_GET.to_owned(),
                    args: smallvec::smallvec![rval(rn), Value::Imm(0)],
                    ..Inst::default()
                });
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0xc89f_fc00 {
                blk.insts.push(Inst {
                    op: Opcode::Atomic,
                    target: hi_mir::ATOMIC_SET.to_owned(),
                    args: smallvec::smallvec![rval(rn), Value::Imm(0), rval(rd)],
                    ..Inst::default()
                });
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0xf8e0_0000 {
                // LDADDAL xRm, xRd, [xRn]
                blk.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: Value::VReg(rd),
                    target: hi_mir::ATOMIC_ADD.to_owned(),
                    args: smallvec::smallvec![rval(rn), Value::Imm(0), rval(rm)],
                    ..Inst::default()
                });
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0xc8e0_fc00 {
                // CASAL xRm, xRd, [xRn]
                blk.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: Value::VReg(rm),
                    target: hi_mir::ATOMIC_CAS.to_owned(),
                    args: smallvec::smallvec![rval(rn), Value::Imm(0), rval(rm), rval(rd)],
                    ..Inst::default()
                });
                konst.remove(&rm);
                idx += 1;
                continue;
            }
            // ADRP + ADD :lo12: (DataAddr / FuncAddr)
            if (w & 0x9f00_0000) == 0x9000_0000
                && idx + 1 < last
                && (insts[idx + 1].word & 0xffc0_0000) == 0x9100_0000
                && let Some(rel) = relocs.get(&mi.at)
            {
                let is_data = m.rodata.symbol(&rel.symbol).is_some()
                    || rel.symbol.starts_with(".L")
                    || rel.symbol.starts_with("__hi_");
                let dst_r = insts[idx + 1].word & 31;
                blk.insts.push(Inst {
                    op: if is_data { Opcode::DataAddr } else { Opcode::FuncAddr },
                    dst: Value::VReg(dst_r),
                    target: rel.symbol.clone(),
                    ..Inst::default()
                });
                konst.remove(&dst_r);
                idx += 2;
                continue;
            }
            // ADR (intra-module FuncAddr)
            if (w & 0x9f00_0000) == 0x1000_0000 {
                let immlo = (w >> 29) & 3;
                let immhi = (w >> 5) & 0x7_ffff;
                let raw = (immhi << 2) | immlo;
                let rel = (((raw as u64) << 43) as i64) >> 43;
                let tgt = (mi.at as i64 + rel) as usize;
                if let Some(callee_fm) = starts.get(&tgt) {
                    blk.insts.push(Inst {
                        op: Opcode::FuncAddr,
                        dst: Value::VReg(rd),
                        target: callee_fm.name.clone(),
                        ..Inst::default()
                    });
                    konst.remove(&rd);
                    idx += 1;
                    continue;
                }
            }
            // BLR (indirect call) / BR (indirect tail jump)
            if (w & 0xffff_fc1f) == crate::encode_aarch64::ARM_BLR
                || (w & 0xffff_fc1f) == crate::encode_aarch64::ARM_BR
            {
                let is_tail = (w & 0xffff_fc1f) == crate::encode_aarch64::ARM_BR;
                let sig_text = ext
                    .and_then(|e| e.indirect.get(&(mi.at - fm.offset)).cloned())
                    .or_else(|| {
                        orig.blocks
                            .iter()
                            .flat_map(|b| &b.insts)
                            .find(|i| i.op == Opcode::CallIndirect)
                            .map(|i| i.target.clone())
                    })
                    .ok_or_else(|| "AArch64 indirect call missing signature".to_owned())?;
                let sig = parse_indirect_sig(&sig_text)
                    .map_err(|e| format!("bad AArch64 indirect sig: {e}"))?;
                let locs = rf.arg_locs(&sig);
                let mut args = SmallVec::with_capacity(locs.len());
                for &l in &locs {
                    if l >= 0 {
                        args.push(Value::VReg(l as u32));
                    } else {
                        let sw = (-1 - l) as usize;
                        args.push(
                            *out_args
                                .get(&sw)
                                .ok_or_else(|| format!("missing AArch64 indirect stack arg {sw}"))?,
                        );
                    }
                }
                let rc = rf.result_color(&sig);
                let dst = if rc >= 0 { Value::VReg(rc as u32) } else { Value::None };
                blk.insts.push(Inst {
                    op: Opcode::CallIndirect,
                    dst,
                    a: rval(rn),
                    target: sig_text,
                    args,
                    scope: if is_tail { TAIL_JUMP_SCOPE } else { NON_TAIL_CALL_SCOPE },
                    ..Inst::default()
                });
                flags = None;
                konst.clear();
                out_args.clear();
                if is_tail {
                    term = Some(Term::ret(dst));
                    break;
                }
                idx += 1;
                continue;
            }
            // Floating-point scalar ops (IEEE-754 binary64)
            if (w & 0xffe0_fc00) == 0x1e60_2800 {
                blk.insts.push(Inst::new(Opcode::FAdd, fp_col(rd), fp_col(rn), fp_col(rm)));
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x1e60_3800 {
                blk.insts.push(Inst::new(Opcode::FSub, fp_col(rd), fp_col(rn), fp_col(rm)));
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x1e60_0800 {
                blk.insts.push(Inst::new(Opcode::FMul, fp_col(rd), fp_col(rn), fp_col(rm)));
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x1e60_1800 {
                blk.insts.push(Inst::new(Opcode::FDiv, fp_col(rd), fp_col(rn), fp_col(rm)));
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x1e61_c000 {
                blk.insts.push(Inst::new(Opcode::FSqrt, fp_col(rd), fp_col(rn), Value::None));
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc1f) == 0x1e60_2000 {
                // FCMP dN, dM
                let ta = fresh();
                let tb = fresh();
                blk.insts.push(Inst::mov(ta, fp_col(rn)));
                blk.insts.push(Inst::mov(tb, fp_col(rm)));
                flags = Some((2, ta, tb));
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x9e62_0000 {
                // SCVTF dD, xN
                blk.insts.push(Inst::new(Opcode::IntToFloat, fp_col(rd), rval(rn), Value::None));
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x9e78_0000 {
                // FCVTZS xD, dN
                blk.insts.push(Inst::new(Opcode::FloatToInt, Value::VReg(rd), fp_col(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x9e67_0000 {
                // FMOV dD, xN
                blk.insts.push(Inst::mov(fp_col(rd), rval(rn)));
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x9e66_0000 {
                // FMOV xD, dN
                blk.insts.push(Inst::mov(Value::VReg(rd), fp_col(rn)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0x1e60_4000 {
                // FMOV dD, dN
                blk.insts.push(Inst::mov(fp_col(rd), fp_col(rn)));
                idx += 1;
                continue;
            }
            // FP LDR / STR unsigned offset (`0xfd40_0000` / `0xfd00_0000`)
            if (w & 0xffc0_0000) == 0xfd40_0000 || (w & 0xffc0_0000) == 0xfd00_0000 {
                let is_store = (w & 0x0040_0000) == 0;
                let off = (((w >> 10) & 0xfff) as usize) * 8;
                if rn == 31 {
                    if is_store {
                        if off < out_bytes {
                            out_args.insert(off / 8, fp_col(rd));
                        } else if off >= slot_base {
                            blk.insts.push(Inst::mov(Value::StackSlot((off - slot_base) as u32), fp_col(rd)));
                        }
                    } else if off >= frame {
                        let sw = (off - frame) / 8;
                        let locs = rf.arg_locs(&orig.signature());
                        if let Some(pi) = locs.iter().position(|&l| l == -1 - sw as i32) {
                            blk.insts.push(Inst {
                                op: Opcode::LoadParam,
                                dst: fp_col(rd),
                                b: Value::Imm(pi as u64),
                                ..Inst::default()
                            });
                        }
                    } else if off >= slot_base {
                        blk.insts.push(Inst::mov(fp_col(rd), Value::StackSlot((off - slot_base) as u32)));
                    }
                } else if is_store {
                    blk.insts.push(Inst {
                        op: Opcode::Store,
                        a: rval(rn),
                        b: Value::Imm((off / 8) as u64),
                        c: fp_col(rd),
                        ..Inst::default()
                    });
                } else {
                    blk.insts.push(Inst::new(Opcode::Load, fp_col(rd), rval(rn), Value::Imm((off / 8) as u64)));
                }
                idx += 1;
                continue;
            }
            // Device MMIO read/write (1/2/4/8 byte unsigned offset 0 marked in FuncMapExt.device)
            if ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset))) {
                let sz_opt = match w & 0xffc0_0000 {
                    0x3940_0000 => Some((false, 1u64)),
                    0x7940_0000 => Some((false, 2)),
                    0xb940_0000 => Some((false, 4)),
                    0xf940_0000 => Some((false, 8)),
                    0x3900_0000 => Some((true, 1)),
                    0x7900_0000 => Some((true, 2)),
                    0xb900_0000 => Some((true, 4)),
                    0xf900_0000 => Some((true, 8)),
                    _ => None,
                };
                if let Some((is_store, sz)) = sz_opt {
                    if is_store {
                        blk.insts.push(Inst {
                            op: Opcode::MMIOWrite,
                            a: rval(rn),
                            b: Value::Imm(sz),
                            c: rval(rd),
                            ..Inst::default()
                        });
                    } else {
                        blk.insts.push(Inst::new(Opcode::MMIORead, Value::VReg(rd), rval(rn), Value::Imm(sz)));
                        konst.remove(&rd);
                    }
                    idx += 1;
                    continue;
                }
            }
            // Epilogue: ldp/ldr saved regs and add sp, sp, #free
            if rn == 31 && ((w & 0xffc0_0000) == 0xa940_0000 || (w & 0xffc0_0000) == 0x6d40_0000) {
                idx += 1;
                continue;
            }
            if (w & 0xff80_03ff) == 0x9100_03ff {
                // add sp, sp, #imm
                idx += 1;
                continue;
            }
            if (w & 0xff80_03ff) == 0xd100_03ff {
                // sub sp, sp, #pops (after callee-pops call)
                idx += 1;
                continue;
            }
            if w == crate::encode_aarch64::ARM_RET {
                let rc = rf.result_color(&orig.signature());
                let rv = if rc >= 0 { Value::VReg(rc as u32) } else { Value::Imm(0) };
                term = Some(Term::ret(rv));
                break;
            }
            // MOVZ / MOVN / MOVK
            if (w & 0xff80_0000) == 0xd280_0000 {
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xffff) as u64;
                let v = imm16 << hw;
                blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(v)));
                konst.insert(rd, v);
                idx += 1;
                continue;
            }
            if (w & 0xff80_0000) == 0x9280_0000 {
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xffff) as u64;
                let v = !(imm16 << hw);
                blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(v)));
                konst.insert(rd, v);
                idx += 1;
                continue;
            }
            if (w & 0xff80_0000) == 0xf280_0000 {
                let hw = ((w >> 21) & 3) * 16;
                let imm16 = ((w >> 5) & 0xffff) as u64;
                let prev = konst.get(&rd).copied().ok_or_else(|| "movk without prior movz".to_owned())?;
                let v = (prev & !(0xffffu64 << hw)) | (imm16 << hw);
                blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(v)));
                konst.insert(rd, v);
                idx += 1;
                continue;
            }
            // ORR / AND / EOR immediate (bitmask)
            if matches!(w & 0xff80_0000, 0x9200_0000 | 0xb200_0000 | 0xd200_0000 | 0xf200_0000) {
                let n = (w >> 22) & 1;
                let immr = (w >> 16) & 0x3f;
                let imms = (w >> 10) & 0x3f;
                let Some(imm) = arm_decode_bitmask(n, immr, imms) else {
                    return Err("invalid arm bitmask".to_owned());
                };
                if (w & 0xff80_0000) == 0xf200_0000 && rd == 31 {
                    let ta = fresh();
                    blk.insts.push(Inst::mov(ta, rval(rn)));
                    flags = Some((1, ta, Value::Imm(imm)));
                } else {
                    let op = match w & 0xff80_0000 {
                        0x9200_0000 => Opcode::And,
                        0xb200_0000 => Opcode::Or,
                        _ => Opcode::Xor,
                    };
                    if op == Opcode::Or && rn == 31 {
                        blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(imm)));
                        konst.insert(rd, imm);
                    } else {
                        blk.insts.push(Inst::new(op, Value::VReg(rd), rval(rn), Value::Imm(imm)));
                        konst.remove(&rd);
                    }
                }
                idx += 1;
                continue;
            }
            // ADD/SUB/ADDS/SUBS immediate
            if matches!(w & 0xff00_0000, 0x9100_0000 | 0xd100_0000 | 0xb100_0000 | 0xf100_0000) {
                let sh = (w >> 22) & 1;
                let mut imm = ((w >> 10) & 0xfff) as u64;
                if sh != 0 {
                    imm <<= 12;
                }
                let is_sub = (w & 0x4000_0000) != 0;
                let sets_flags = (w & 0x2000_0000) != 0;
                if sets_flags && rd == 31 {
                    let ta = fresh();
                    blk.insts.push(Inst::mov(ta, rval(rn)));
                    let rhs = if is_sub { imm } else { imm.wrapping_neg() };
                    flags = Some((0, ta, Value::Imm(rhs)));
                } else {
                    if !is_sub && !sets_flags && is_entry && rn == 31 && imm as usize == frame {
                        blk.insts.push(Inst::new(Opcode::Argv, Value::VReg(rd), Value::None, Value::None));
                        konst.remove(&rd);
                    } else {
                        let op = if is_sub { Opcode::Sub } else { Opcode::Add };
                        blk.insts.push(Inst::new(op, Value::VReg(rd), rval(rn), Value::Imm(imm)));
                        konst.remove(&rd);
                    }
                }
                idx += 1;
                continue;
            }
            // Register ALU: ADD, SUB, SUBS (CMP), AND, ORR (MOV), EOR, BIC, TST
            if (w & 0x3f20_fc00) == 0x0b00_0000
                || (w & 0x3f20_fc00) == 0x2b00_0000
                || (w & 0x1f00_0000) == 0x0a00_0000
            {
                // Handle shifted-register ADD/SUB/logical (shift == 0 or LSL)
                let top = w & 0xff20_fc00;
                match top {
                    0x8b00_0000 => {
                        let sh = (w >> 10) & 0x3f;
                        if sh == 0 {
                            blk.insts.push(Inst::new(Opcode::Add, Value::VReg(rd), rval(rn), rval(rm)));
                        } else {
                            let t = fresh();
                            blk.insts.push(Inst::new(Opcode::Shl, t, rval(rm), Value::Imm(sh as u64)));
                            blk.insts.push(Inst::new(Opcode::Add, Value::VReg(rd), rval(rn), t));
                        }
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0xcb00_0000 => {
                        blk.insts.push(Inst::new(Opcode::Sub, Value::VReg(rd), rval(rn), rval(rm)));
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0xeb00_0000 if rd == 31 => {
                        let ta = fresh();
                        let tb = fresh();
                        blk.insts.push(Inst::mov(ta, rval(rn)));
                        blk.insts.push(Inst::mov(tb, rval(rm)));
                        flags = Some((0, ta, tb));
                        idx += 1;
                        continue;
                    }
                    0x8a00_0000 => {
                        blk.insts.push(Inst::new(Opcode::And, Value::VReg(rd), rval(rn), rval(rm)));
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0x8a20_0000 => {
                        blk.insts.push(Inst::new(Opcode::AndNot, Value::VReg(rd), rval(rn), rval(rm)));
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0xaa00_0000 => {
                        if rn == 31 {
                            if has_heap && rd == crate::encode_aarch64::X28 {
                                blk.insts.push(Inst::new(Opcode::HeapReset, Value::None, rval(rm), Value::None));
                            } else if has_heap && rm == crate::encode_aarch64::X28 {
                                blk.insts.push(Inst::new(Opcode::HeapMark, Value::VReg(rd), Value::None, Value::None));
                            } else if m.profile_bytes > 0 && rm == crate::encode_aarch64::X26 {
                                blk.insts.push(Inst::new(Opcode::ProfileBase, Value::VReg(rd), Value::None, Value::None));
                            } else {
                                blk.insts.push(Inst::mov(Value::VReg(rd), rval(rm)));
                            }
                        } else {
                            blk.insts.push(Inst::new(Opcode::Or, Value::VReg(rd), rval(rn), rval(rm)));
                        }
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0xca00_0000 => {
                        blk.insts.push(Inst::new(Opcode::Xor, Value::VReg(rd), rval(rn), rval(rm)));
                        konst.remove(&rd);
                        idx += 1;
                        continue;
                    }
                    0xea00_0000 if rd == 31 => {
                        let ta = fresh();
                        let tb = fresh();
                        blk.insts.push(Inst::mov(ta, rval(rn)));
                        blk.insts.push(Inst::mov(tb, rval(rm)));
                        flags = Some((1, ta, tb));
                        idx += 1;
                        continue;
                    }
                    _ => {}
                }
            }
            // MUL / SMULH / UMULH / SDIV / MSUB / LSLV / ASRV / UBFM(LSL) / SBFM(ASR)
            if (w & 0xffe0_fc00) == 0x9b00_7c00 {
                blk.insts.push(Inst::new(Opcode::Mul, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x9b40_7c00 {
                blk.insts.push(Inst::new(Opcode::MulHi, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x9bc0_7c00 {
                blk.insts.push(Inst::new(Opcode::UMulHi, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x9ac0_0c00 {
                blk.insts.push(Inst::new(Opcode::Div, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_8000) == 0x9b00_8000 {
                let ra = (w >> 10) & 31;
                let prod = fresh();
                blk.insts.push(Inst::new(Opcode::Mul, prod, rval(rn), rval(rm)));
                blk.insts.push(Inst::new(Opcode::Sub, Value::VReg(rd), rval(ra), prod));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x9ac0_2000 {
                blk.insts.push(Inst::new(Opcode::Shl, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x9ac0_2800 {
                blk.insts.push(Inst::new(Opcode::Sar, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffc0_fc00) == 0x9340_fc00 {
                let s = ((w >> 16) & 63) as u64;
                blk.insts.push(Inst::new(Opcode::Sar, Value::VReg(rd), rval(rn), Value::Imm(s)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffc0_0000) == 0xd340_0000 {
                let immr = (w >> 16) & 63;
                let imms = (w >> 10) & 63;
                if imms + 1 == immr {
                    let s = (64 - immr) & 63;
                    blk.insts.push(Inst::new(Opcode::Shl, Value::VReg(rd), rval(rn), Value::Imm(s as u64)));
                    konst.remove(&rd);
                    idx += 1;
                    continue;
                }
            }
            // Bitcounts: CLZ, CTZ (CSSC), CNT (CSSC), RBIT+CLZ
            if (w & 0xffff_fc00) == 0xdac0_1000 {
                blk.insts.push(Inst::new(Opcode::Clz, Value::VReg(rd), rval(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0xdac0_1800 {
                blk.insts.push(Inst::new(Opcode::Ctz, Value::VReg(rd), rval(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0xdac0_1c00 {
                blk.insts.push(Inst::new(Opcode::Popcnt, Value::VReg(rd), rval(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0xdac0_0000
                && idx + 1 < last
                && (insts[idx + 1].word & 0xffff_fc00) == 0xdac0_1000
                && ((insts[idx + 1].word >> 5) & 31) == rd
            {
                let d2 = insts[idx + 1].word & 31;
                blk.insts.push(Inst::new(Opcode::Ctz, Value::VReg(d2), rval(rn), Value::None));
                konst.remove(&d2);
                idx += 2;
                continue;
            }
            // CSET (CSINC Wd, WZR, WZR, !cond) & CSEL
            if (w & 0xffff_0fe0) == 0x1a9f_07e0 {
                let Some((fkind, fa, fb)) = flags else {
                    return Err("cset without flags".to_owned());
                };
                let cond_bits = ((w >> 12) & 0xf) ^ 1;
                if fkind == 2 {
                    let fop = match cond_bits {
                        0x0 => Opcode::FEq,
                        0x1 => Opcode::FNe,
                        0x4 => Opcode::FLt,
                        0x9 => Opcode::FLe,
                        _ => return Err(format!("unsupported AArch64 fcmp cond {cond_bits}")),
                    };
                    blk.insts.push(Inst::new(fop, Value::VReg(rd), fa, fb));
                } else {
                    let c = arm_cond_from_bits(cond_bits, fkind == 1)?;
                    if let Some(sop) = c.to_set_op() {
                        blk.insts.push(Inst::new(sop, Value::VReg(rd), fa, fb));
                    } else {
                        blk.insts.push(Inst {
                            op: Opcode::Select,
                            cmp: c,
                            dst: Value::VReg(rd),
                            a: fa,
                            b: fb,
                            c: Value::Imm(1),
                            d: Value::Imm(0),
                            ..Inst::default()
                        });
                    }
                }
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_0c00) == 0x9a80_0000 {
                let Some((fkind, fa, fb)) = flags else {
                    return Err("csel without flags".to_owned());
                };
                let cond_bits = (w >> 12) & 0xf;
                let c = arm_cond_from_bits(cond_bits, fkind == 1)?;
                blk.insts.push(Inst {
                    op: Opcode::Select,
                    cmp: c,
                    dst: Value::VReg(rd),
                    a: fa,
                    b: fb,
                    c: rval(rn),
                    d: rval(rm),
                    ..Inst::default()
                });
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            // LDR / STR unsigned offset (stack slot or array load/store)
            if (w & 0xffc0_0000) == 0xf940_0000 || (w & 0xffc0_0000) == 0xf900_0000 {
                let is_store = (w & 0x0040_0000) == 0;
                let off = (((w >> 10) & 0xfff) as usize) * 8;
                if rn == 31 {
                    if is_store {
                        if off < out_bytes {
                            out_args.insert(off / 8, rval(rd));
                        } else if off >= slot_base {
                            blk.insts.push(Inst::mov(Value::StackSlot((off - slot_base) as u32), rval(rd)));
                        }
                    } else if off >= frame {
                        let stack_word = (off - frame) / 8;
                        let locs = rf.arg_locs(&orig.signature());
                        if let Some(pi) = locs.iter().position(|&l| l == -1 - stack_word as i32) {
                            blk.insts.push(Inst {
                                op: Opcode::LoadParam,
                                dst: Value::VReg(rd),
                                b: Value::Imm(pi as u64),
                                ..Inst::default()
                            });
                        }
                    } else if off >= slot_base {
                        blk.insts.push(Inst::mov(Value::VReg(rd), Value::StackSlot((off - slot_base) as u32)));
                    }
                } else if is_store {
                    blk.insts.push(Inst {
                        op: Opcode::Store,
                        a: rval(rn),
                        b: Value::Imm((off / 8) as u64),
                        c: rval(rd),
                        ..Inst::default()
                    });
                } else {
                    blk.insts.push(Inst::new(Opcode::Load, Value::VReg(rd), rval(rn), Value::Imm((off / 8) as u64)));
                    konst.remove(&rd);
                }
                idx += 1;
                continue;
            }
            // SVC #0 (exit_group or Linux generic syscall) and BRK
            if w == crate::encode_aarch64::ARM_SVC {
                if konst.get(&8).copied() == Some(crate::common::GENERIC_EXIT_GROUP) {
                    term = Some(Term::exit(Value::VReg(0)));
                    break;
                }
                if let Some(&num) = konst.get(&8)
                    && let Some((name, args)) =
                        reverse_linux_syscall(Target::AArch64, num, &[0, 1, 2, 3, 4, 5], &konst)
                {
                    blk.insts.push(Inst {
                        op: Opcode::Sys,
                        dst: Value::VReg(0),
                        target: name,
                        args,
                        ..Inst::default()
                    });
                    konst.remove(&0);
                    idx += 1;
                    continue;
                }
                return Err("non-exit AArch64 svc kept at level-1".to_owned());
            }
            if w == crate::encode_aarch64::ARM_BRK {
                term = Some(Term::exit(Value::Imm(0)));
                break;
            }
            // LDRB / STRB unsigned immediate or register indexed
            if (w & 0xffc0_0000) == 0x3940_0000 {
                let off = ((w >> 10) & 0xfff) as u64;
                blk.insts.push(Inst::new(Opcode::LoadByte, Value::VReg(rd), rval(rn), Value::Imm(off)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffc0_0000) == 0x3900_0000 {
                let off = ((w >> 10) & 0xfff) as u64;
                blk.insts.push(Inst {
                    op: Opcode::StoreByte,
                    a: rval(rn),
                    b: Value::Imm(off),
                    c: rval(rd),
                    ..Inst::default()
                });
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x3860_6800 {
                blk.insts.push(Inst::new(Opcode::LoadByte, Value::VReg(rd), rval(rn), rval(rm)));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffe0_fc00) == 0x3820_6800 {
                blk.insts.push(Inst {
                    op: Opcode::StoreByte,
                    a: rval(rn),
                    b: rval(rm),
                    c: rval(rd),
                    ..Inst::default()
                });
                idx += 1;
                continue;
            }
            // CSSC CNT / CTZ (armv8.9-a)
            if (w & 0xffff_fc00) == 0xdac0_1c00 {
                blk.insts.push(Inst::new(Opcode::Popcnt, Value::VReg(rd), rval(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            if (w & 0xffff_fc00) == 0xdac0_1800 {
                blk.insts.push(Inst::new(Opcode::Ctz, Value::VReg(rd), rval(rn), Value::None));
                konst.remove(&rd);
                idx += 1;
                continue;
            }
            // LDR / STR register indexed LSL #3
            if (w & 0xffe0_fc00) == 0xf860_7800 || (w & 0xffe0_fc00) == 0xf820_7800 {
                let is_store = (w & 0x0040_0000) == 0;
                if is_store {
                    blk.insts.push(Inst {
                        op: Opcode::Store,
                        a: rval(rn),
                        b: rval(rm),
                        c: rval(rd),
                        ..Inst::default()
                    });
                } else {
                    blk.insts.push(Inst::new(Opcode::Load, Value::VReg(rd), rval(rn), rval(rm)));
                    konst.remove(&rd);
                }
                idx += 1;
                continue;
            }
            // BL (direct call)
            if mi.is_call {
                let tgt = mi.target.ok_or_else(|| "bl without target".to_owned())?;
                let callee_fm = starts.get(&tgt).ok_or_else(|| format!("unknown bl target {tgt:#x}"))?;
                let sig = sigs.get(&callee_fm.name).ok_or_else(|| "missing callee sig".to_owned())?;
                if sig.c.is_some() {
                    return Err("C ABI call kept at level-1".to_owned());
                }
                let locs = rf.arg_locs(sig);
                let mut args = SmallVec::with_capacity(locs.len());
                for &l in &locs {
                    if l >= 0 {
                        args.push(Value::VReg(l as u32));
                    } else {
                        let w = (-1 - l) as usize;
                        args.push(*out_args.get(&w).ok_or_else(|| "missing stack arg".to_owned())?);
                    }
                }
                let rc = rf.result_color(sig);
                let dst = if rc >= 0 { Value::VReg(rc as u32) } else { Value::None };
                let mut ci = Inst::call(dst, &callee_fm.name, args);
                ci.scope = NON_TAIL_CALL_SCOPE;
                blk.insts.push(ci);
                flags = None;
                konst.clear();
                out_args.clear();
                idx += 1;
                continue;
            }
            // B / B.cond / CBZ / CBNZ
            if mi.is_jump {
                if let Some(rel) = relocs.get(&mi.at)
                    && rel.symbol == crate::common::RT_HALT
                {
                    term = Some(Term::exit(Value::VReg(0)));
                    break;
                }
                let tgt = mi.target.ok_or_else(|| "b without target".to_owned())?;
                if tgt >= start && tgt < end {
                    term = Some(Term::branch(lift_label(tgt)));
                } else if let Some(callee_fm) = starts.get(&tgt)
                    && let Some(sig) = sigs.get(&callee_fm.name)
                    && sig.c.is_none()
                {
                    let locs = rf.arg_locs(sig);
                    let mut args = SmallVec::with_capacity(locs.len());
                    for &l in &locs {
                        if l >= 0 {
                            args.push(Value::VReg(l as u32));
                        } else {
                            let sw = (-1 - l) as usize;
                            args.push(
                                *out_args
                                    .get(&sw)
                                    .ok_or_else(|| format!("tail b missing stack arg {sw}"))?,
                            );
                        }
                    }
                    let rc = rf.result_color(sig);
                    let dst = if rc >= 0 { Value::VReg(rc as u32) } else { Value::None };
                    let mut ci = Inst::call(dst, &callee_fm.name, args);
                    ci.scope = TAIL_JUMP_SCOPE;
                    blk.insts.push(ci);
                    term = Some(Term::ret(dst));
                } else {
                    return Err(format!("b to unknown target {tgt:#x}"));
                }
                break;
            }
            if (w & 0xff00_0010) == 0x5400_0000 {
                let Some((fkind, fa, fb)) = flags else {
                    return Err("b.cond without flags".to_owned());
                };
                let c = arm_cond_from_bits(w & 0xf, fkind == 1)?;
                let tgt = mi.target.unwrap();
                let els = if idx + 1 < last && insts[idx + 1].is_jump {
                    lift_label(insts[idx + 1].target.unwrap())
                } else {
                    next_label.clone().ok_or_else(|| "b.cond falls off end".to_owned())?
                };
                term = Some(Term::if_branch(c, fa, fb, lift_label(tgt), els));
                break;
            }
            if (w & 0x7e00_0000) == 0x3400_0000 {
                let is_nz = (w & 0x0100_0000) != 0;
                let c = if is_nz { Cond::Ne } else { Cond::Eq };
                let tgt = mi.target.unwrap();
                let els = if idx + 1 < last && insts[idx + 1].is_jump {
                    lift_label(insts[idx + 1].target.unwrap())
                } else {
                    next_label.clone().ok_or_else(|| "cbz falls off end".to_owned())?
                };
                term = Some(Term::if_branch(c, rval(rd), Value::Imm(0), lift_label(tgt), els));
                break;
            }

            return Err(format!("unsupported AArch64 word {w:#010x} at {:#x}", mi.at));
        }

        blk.term = match term {
            Some(t) => t,
            None => Term::branch(next_label.ok_or_else(|| "aarch64 block falls off end".to_owned())?),
        };
        lifted_blocks.push(blk);
    }

    finalize_lifted(orig, is_entry, rf, lifted_blocks)
}

fn collapse_arm_macros(
    insts: &[DecodedArm64],
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    slot_base: usize,
) -> X86MacroTable {
    let mut macros: HashMap<usize, (usize, Vec<Inst>)> = HashMap::new();
    let mut internal: HashSet<usize> = HashSet::new();
    let mut addr_to_idx: HashMap<usize, usize> = HashMap::with_capacity(insts.len());
    for (i, mi) in insts.iter().enumerate() {
        addr_to_idx.insert(mi.at, i);
    }

    let macro_insts: Vec<(Inst, Vec<u32>, Option<usize>)> = orig
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i.op, Opcode::Vector | Opcode::Spawn | Opcode::Join))
        .filter_map(|vi| {
            crate::encode_aarch64::encode_macro_inst(m, slot_base, vi)
                .map(|(words, call_w)| (vi.clone(), words, call_w))
        })
        .collect();

    let is_ovf_trap = |tgt: usize| -> bool {
        let Some(&ti) = addr_to_idx.get(&tgt) else {
            return false;
        };
        let mut k = ti;
        if k < insts.len() && insts[k].is_call {
            k += 1;
        }
        k < insts.len() && insts[k].word == (0xd280_0000 | ((hi_mir::OVERFLOW_EXIT_CODE as u32) << 5))
    };

    let rval = |r: u32| if r == 31 { Value::Imm(0) } else { Value::VReg(r) };

    let mut i = 0usize;
    while i < insts.len() {
        // 1. Checked Mul: smulh x8, l, r; mul d, l, r; cmp x8, d, asr #63; b.ne ovf
        if i + 3 < insts.len()
            && (insts[i].word & 0xffe0_fc1f) == 0x9b40_7c08
            && (insts[i + 1].word & 0xffe0_fc00) == 0x9b00_7c00
            && (insts[i + 2].word & 0xffe0_ffff) == 0xeb80_fd1f
            && (insts[i + 3].word & 0xff00_001f) == 0x5400_0001
            && insts[i + 3].target.is_some_and(is_ovf_trap)
        {
            let mul_w = insts[i + 1].word;
            let rd = mul_w & 31;
            let rn = (mul_w >> 5) & 31;
            let rm = (mul_w >> 16) & 31;
            for k in i..i + 4 {
                internal.insert(k);
            }
            macros.insert(
                i,
                (i + 4, vec![Inst::new(Opcode::MulChecked, Value::VReg(rd), rval(rn), rval(rm))]),
            );
            i += 4;
            continue;
        }

        // 2. Checked Add/Sub (reg or imm): adds/subs + b.vs ovf
        if i + 1 < insts.len()
            && (insts[i + 1].word & 0xff00_001f) == 0x5400_0006
            && insts[i + 1].target.is_some_and(is_ovf_trap)
        {
            let w = insts[i].word;
            let rd = w & 31;
            let rn = (w >> 5) & 31;
            let rm = (w >> 16) & 31;
            let checked = if (w & 0xff00_0000) == 0xb100_0000 || (w & 0xff00_0000) == 0xf100_0000 {
                let sh = (w >> 22) & 1;
                let mut imm = ((w >> 10) & 0xfff) as u64;
                if sh != 0 {
                    imm <<= 12;
                }
                let op = if (w & 0x4000_0000) != 0 {
                    Opcode::SubChecked
                } else {
                    Opcode::AddChecked
                };
                Some(Inst::new(op, Value::VReg(rd), rval(rn), Value::Imm(imm)))
            } else if (w & 0xff20_fc00) == 0xab00_0000 {
                Some(Inst::new(Opcode::AddChecked, Value::VReg(rd), rval(rn), rval(rm)))
            } else if (w & 0xff20_fc00) == 0xeb00_0000 {
                Some(Inst::new(Opcode::SubChecked, Value::VReg(rd), rval(rn), rval(rm)))
            } else {
                None
            };
            if let Some(ci) = checked {
                internal.insert(i);
                internal.insert(i + 1);
                macros.insert(i, (i + 2, vec![ci]));
                i += 2;
                continue;
            }
        }

        // 3. Alloc macro: sub x16, x27, x28; lsr x16, x16, #3; cmp x16, w; b.hs ok; ...; add x16, x28, w, lsl #3; mov dst, x28; mov x28, x16
        if i + 7 < insts.len()
            && insts[i].word == 0xcb1c_0370 // sub x16, x27, x28
            && insts[i + 1].word == 0xd343_fe10 // lsr x16, x16, #3
            && (insts[i + 2].word & 0xffe0_ffff) == 0xeb00_021f // cmp x16, xW
            && (insts[i + 3].word & 0xff00_001f) == 0x5400_0002 // b.hs ok
            && let Some(ok_addr) = insts[i + 3].target
            && let Some(&ok_idx) = addr_to_idx.get(&ok_addr)
            && ok_idx > i + 3
            && ok_idx + 2 < insts.len()
            && (insts[ok_idx].word & 0xffe0_ffff) == 0x8b00_0f90 // add x16, x28, xW, lsl #3
            && insts[ok_idx + 2].word == 0xaa10_03fc // mov x28, x16
        {
            let w_reg = (insts[i + 2].word >> 16) & 31;
            let dst_w = insts[ok_idx + 1].word;
            let dst_opt = if (dst_w & 0xffff_ffe0) == 0xaa1c_03e0 {
                Some(Value::VReg(dst_w & 31))
            } else if (dst_w & 0xffc0_03ff) == 0xf900_03fc {
                let off = (((dst_w >> 10) & 0xfff) as usize) * 8;
                (off >= slot_base).then_some(Value::StackSlot((off - slot_base) as u32))
            } else {
                None
            };
            if let Some(dst) = dst_opt {
                let ei = ok_idx + 3;
                for k in i..ei {
                    internal.insert(k);
                }
                macros.insert(i, (ei, vec![Inst::new(Opcode::Alloc, dst, rval(w_reg), Value::None)]));
                i = ei;
                continue;
            }
        }

        // 4. Bit-exact Vector / Spawn / Join macros
        if !macro_insts.is_empty() {
            let mut matched = None;
            for (vi, words, call_w) in &macro_insts {
                if i + words.len() > insts.len() {
                    continue;
                }
                let ok = words.iter().enumerate().all(|(j, &want)| {
                    if call_w == &Some(j) {
                        insts[i + j].is_call
                            && insts[i + j]
                                .target
                                .and_then(|t| starts.get(&t))
                                .is_some_and(|fm| fm.name == vi.target)
                    } else {
                        insts[i + j].word == want
                    }
                });
                if ok {
                    matched = Some((i + words.len(), vi.clone()));
                    break;
                }
            }
            if let Some((ei, vi)) = matched {
                for k in i..ei {
                    internal.insert(k);
                }
                macros.insert(i, (ei, vec![vi]));
                i = ei;
                continue;
            }
        }

        i += 1;
    }
    (macros, internal)
}

fn arm_cond_from_bits(bits: u32, is_tst: bool) -> Result<Cond, String> {
    if is_tst {
        return match bits {
            0 => Ok(Cond::TestZ),
            1 => Ok(Cond::TestNZ),
            _ => Err(format!("unsupported tst cond {bits}")),
        };
    }
    match bits {
        0 => Ok(Cond::Eq),
        1 => Ok(Cond::Ne),
        10 => Ok(Cond::Ge),
        11 => Ok(Cond::Lt),
        12 => Ok(Cond::Gt),
        13 => Ok(Cond::Le),
        _ => Err(format!("unsupported AArch64 cond {bits}")),
    }
}

// ===========================================================================
// 3. RISC-V 64 Lifter
// ===========================================================================

pub fn lift_riscv64(
    insts: &[DecodedRiscv64],
    fm: &FuncMap,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    lift_riscv64_ext(insts, fm, None, orig, m, starts, relocs, rf)
}

#[allow(clippy::too_many_arguments)]
pub fn lift_riscv64_ext(
    insts: &[DecodedRiscv64],
    fm: &FuncMap,
    ext: Option<&FuncMapExt>,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: &HashMap<usize, &Reloc>,
    rf: &RegFile,
) -> Result<Function, String> {
    if insts.is_empty() {
        return Err("no RISC-V instructions".to_owned());
    }
    let is_entry = !m.entry.is_empty() && orig.name == m.entry;
    let has_heap = m.heap
        || hi_mir::uses_op(orig, Opcode::HeapMark)
        || hi_mir::uses_op(orig, Opcode::HeapReset);
    if orig.c.is_some() {
        return Err("C ABI RISC-V function kept at level-1".to_owned());
    }
    let sigs = m.signatures();

    // Parse startup runtime prefix (for entry) then prologue: addi sp / >4096B probe loop; sd/fsd saved regs
    let mut body = 0usize;
    if is_entry && !m.freestanding {
        let Some(prefix) = crate::encode_riscv64::entry_runtime_prefix(m) else {
            return Err("entry RISC-V startup prologue kept at level-1".to_owned());
        };
        let nwords = prefix.len() / 4;
        if nwords > insts.len() {
            return Err("entry RISC-V startup prologue shorter than expected".to_owned());
        }
        for i in 0..nwords {
            let want = u32::from_le_bytes(prefix[4 * i..4 * i + 4].try_into().unwrap());
            if insts[i].word != want {
                return Err(format!(
                    "entry RISC-V startup word {i} mismatch: got {:#010x}, want {want:#010x}",
                    insts[i].word
                ));
            }
        }
        body = nwords;
    }
    let mut frame = 0usize;
    // Recognize >4096-byte stack-probe loop:
    //   addi t0, zero, pages; lui t1, -1; add sp, sp, t1; sd zero, 0(sp); addi t0, t0, -1; bne t0, zero, -12; [tail]
    if body + 5 < insts.len()
        && (insts[body].word & 0x000f_ffff) == ((crate::encode_riscv64::T0 << 7) | 0x13)
        && insts[body + 1].word == (0xffff_f000 | (crate::encode_riscv64::T1 << 7) | 0x37)
        && insts[body + 2].word == 0x0061_0133
        && insts[body + 3].word == 0x0001_3023
        && (insts[body + 5].word & 0x7f) == 0x63
    {
        let pages = ((insts[body].word as i32) >> 20) as usize;
        frame = pages * 4096;
        body += 6;
        if body < insts.len() {
            let w = insts[body].word;
            if (w & 0x7f) == 0x13
                && ((w >> 7) & 31) == 2
                && ((w >> 15) & 31) == 2
                && ((w >> 12) & 7) == 0
            {
                let imm = ((w as i32) >> 20) as i64;
                if imm < 0 {
                    frame += (-imm) as usize;
                    body += 1;
                }
            }
        }
        if body < insts.len() && insts[body].word == 0x0001_3023 {
            body += 1;
        }
    } else if body < insts.len() {
        let w = insts[body].word;
        if (w & 0x7f) == 0x13 && ((w >> 7) & 31) == 2 && ((w >> 15) & 31) == 2 && ((w >> 12) & 7) == 0 {
            let imm = ((w as i32) >> 20) as i64;
            if imm < 0 {
                frame = (-imm) as usize;
                body += 1;
            }
        }
    }
    let out_bytes = outgoing_bytes(orig, rf, &sigs);
    let is_rv_callee_gpr = |r: u32| r == 1 || r == 8 || r == 9 || (18..=27).contains(&r);
    let is_rv_callee_fp = |r: u32| r == 8 || r == 9 || (18..=27).contains(&r);
    let mut saved_count = 0usize;
    while body < insts.len() {
        let w = insts[body].word;
        let op = w & 0x7f;
        let rs1 = (w >> 15) & 31;
        let rs2 = (w >> 20) & 31;
        let f3 = (w >> 12) & 7;
        let raw_imm = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
        let off = (raw_imm << 20) >> 20;
        let expected_off = (out_bytes + 8 * saved_count) as i32;
        if rs1 == 2
            && f3 == 3
            && off == expected_off
            && ((op == 0x23 && is_rv_callee_gpr(rs2)) || (op == 0x27 && is_rv_callee_fp(rs2)))
        {
            saved_count += 1;
            body += 1;
            continue;
        }
        break;
    }
    if body >= insts.len() {
        return Err("no RISC-V body instructions".to_owned());
    }
    let insts = &insts[body..];
    let slot_base = out_bytes + 8 * saved_count;

    let start = insts[0].at;
    let end = fm.offset + fm.size;

    let (rv_macros, rv_macro_internal) =
        collapse_rv_macros(insts, orig, m, starts, slot_base);

    let leaders = split_leaders(
        insts.len(),
        |i| insts[i].at,
        |i| {
            if rv_macro_internal.contains(&i) {
                None
            } else {
                insts[i].target
            }
        },
        |i| insts[i].is_call,
        |i| {
            if rv_macro_internal.contains(&i) {
                return false;
            }
            let w = insts[i].word;
            let op = w & 0x7f;
            (insts[i].is_branch && !insts[i].is_call)
                || w == crate::encode_riscv64::RV_RET
                || w == crate::encode_riscv64::RV_ECALL
                || (op == 0x67 && ((w >> 7) & 31) == 0)
        },
        start,
        end,
    );

    let mut temp = LIFT_TEMP0;
    let mut fresh = || -> Value {
        let v = Value::VReg(temp);
        temp += 1;
        v
    };

    let mut lifted_blocks = Vec::with_capacity(leaders.len());
    for (k, &first) in leaders.iter().enumerate() {
        let last = if k + 1 < leaders.len() {
            leaders[k + 1]
        } else {
            insts.len()
        };
        let next_label = if last < insts.len() {
            Some(lift_label(insts[last].at))
        } else {
            None
        };
        let mut blk = Block::new(lift_label(insts[first].at));
        let mut out_args: HashMap<usize, Value> = HashMap::new();
        let mut konst: HashMap<u32, u64> = HashMap::new();
        let mut sp_off: HashMap<u32, usize> = HashMap::new();
        let mut t1_shl3: Option<Value> = None;
        let mut t0_addr: Option<(Value, Value, bool)> = None;
        let mut t0_cond: Option<(Cond, Value, Value)> = None;
        let mut t0_mask: Option<(Cond, Value, Value)> = None;
        let mut term: Option<Term> = None;

        let mut idx = first;
        while idx < last {
            if let Some((macro_end, macro_insts)) = rv_macros.get(&idx) {
                for mi_inst in macro_insts {
                    blk.insts.push(mi_inst.clone());
                }
                konst.clear();
                sp_off.clear();
                t1_shl3 = None;
                t0_addr = None;
                t0_cond = None;
                t0_mask = None;
                idx = *macro_end;
                continue;
            }
            let mi = &insts[idx];
            let w = mi.word;
            let op = w & 0x7f;
            let rd = (w >> 7) & 31;
            let f3 = (w >> 12) & 7;
            let rs1 = (w >> 15) & 31;
            let rs2 = (w >> 20) & 31;
            let f7 = w >> 25;
            let rval = |r: u32| -> Value {
                if r == 0 { Value::Imm(0) } else { Value::VReg(r) }
            };
            let fval = |r: u32| -> Value { Value::VReg(crate::encode_riscv64::F0_COLOR + r) };

            if w == crate::encode_riscv64::RV_NOP {
                idx += 1;
                continue;
            }
            if w == crate::encode_riscv64::RV_RET {
                let rc = rf.result_color(&orig.signature());
                let rv = if rc >= 0 { Value::VReg(rc as u32) } else { Value::Imm(0) };
                term = Some(Term::ret(rv));
                break;
            }
            if w == crate::encode_riscv64::RV_ECALL {
                if konst.get(&17).copied() == Some(crate::common::GENERIC_EXIT_GROUP) {
                    term = Some(Term::exit(Value::VReg(10)));
                    break;
                }
                if let Some(&num) = konst.get(&17)
                    && let Some((name, args)) =
                        reverse_linux_syscall(Target::RiscV64, num, &[10, 11, 12, 13, 14, 15], &konst)
                {
                    blk.insts.push(Inst {
                        op: Opcode::Sys,
                        dst: Value::VReg(10),
                        target: name,
                        args,
                        ..Inst::default()
                    });
                    konst.remove(&10);
                    idx += 1;
                    continue;
                }
                return Err("non-exit RISC-V ecall kept at level-1".to_owned());
            }
            if w == crate::encode_riscv64::RV_EBREAK {
                term = Some(Term::exit(Value::Imm(0)));
                break;
            }
            // Stack pointer adjustment in epilogue or post-call
            if op == 0x13 && rd == 2 && rs1 == 2 && f3 == 0 {
                idx += 1;
                continue;
            }
            // Prefetch.r (Zicbop)
            if (w & 0xfff0_7fff) == crate::encode_riscv64::RV_PREFETCH_R {
                idx += 1;
                continue;
            }
            // FENCE (OP_FENCE = 0x0f)
            if op == 0x0f {
                let kind = if ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset))) {
                    FENCE_IO.to_owned()
                } else {
                    String::new()
                };
                blk.insts.push(Inst {
                    op: Opcode::Fence,
                    target: kind,
                    ..Inst::default()
                });
                idx += 1;
                continue;
            }
            // Atomic memory operations (OP_AMO = 0x2f)
            if op == 0x2f && f3 == 3 {
                let f5 = f7 >> 2;
                match f5 {
                    0x01 => {
                        // amoswap.d
                        blk.insts.push(Inst {
                            op: Opcode::Atomic,
                            dst: Value::VReg(rd),
                            target: hi_mir::ATOMIC_SET.to_owned(),
                            args: smallvec::smallvec![rval(rs1), Value::Imm(0), rval(rs2)],
                            ..Inst::default()
                        });
                        konst.remove(&rd);
                    }
                    0x00 => {
                        // amoadd.d
                        blk.insts.push(Inst {
                            op: Opcode::Atomic,
                            dst: Value::VReg(rd),
                            target: hi_mir::ATOMIC_ADD.to_owned(),
                            args: smallvec::smallvec![rval(rs1), Value::Imm(0), rval(rs2)],
                            ..Inst::default()
                        });
                        konst.remove(&rd);
                    }
                    _ => return Err(format!("unsupported RV AMO f5={f5:#x}")),
                }
                idx += 1;
                continue;
            }
            // Device MMIO read/write marked in FuncMapExt.device
            if ext.is_some_and(|e| e.device.contains(&(mi.at - fm.offset))) {
                if op == 0x03 {
                    let sz = match f3 {
                        4 => 1u64,
                        5 => 2,
                        6 => 4,
                        3 => 8,
                        _ => 8,
                    };
                    blk.insts.push(Inst::new(Opcode::MMIORead, Value::VReg(rd), rval(rs1), Value::Imm(sz)));
                    konst.remove(&rd);
                    idx += 1;
                    continue;
                }
                if op == 0x23 {
                    let sz = match f3 {
                        0 => 1u64,
                        1 => 2,
                        2 => 4,
                        3 => 8,
                        _ => 8,
                    };
                    blk.insts.push(Inst {
                        op: Opcode::MMIOWrite,
                        a: rval(rs1),
                        b: Value::Imm(sz),
                        c: rval(rs2),
                        ..Inst::default()
                    });
                    idx += 1;
                    continue;
                }
            }
            match op {
                0x13 => {
                    // OP-IMM
                    let imm = ((w as i32) >> 20) as i64 as u64;
                    if f3 == 1 && matches!(w >> 20, 0x600..=0x602) {
                        let mop = match w >> 20 {
                            0x600 => Opcode::Clz,
                            0x601 => Opcode::Ctz,
                            _ => Opcode::Popcnt,
                        };
                        blk.insts.push(Inst::new(mop, Value::VReg(rd), rval(rs1), Value::None));
                        konst.remove(&rd);
                    } else if rd != 0 {
                        match f3 {
                            0 => {
                                if is_entry && rs1 == 2 && imm as usize == frame {
                                    blk.insts.push(Inst::new(Opcode::Argv, Value::VReg(rd), Value::None, Value::None));
                                    konst.remove(&rd);
                                } else if rs1 == 0 {
                                    blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(imm)));
                                    konst.insert(rd, imm);
                                } else if imm == 0 {
                                    if has_heap && rd == crate::encode_riscv64::S11 {
                                        blk.insts.push(Inst::new(Opcode::HeapReset, Value::None, rval(rs1), Value::None));
                                    } else if has_heap && rs1 == crate::encode_riscv64::S11 {
                                        blk.insts.push(Inst::new(Opcode::HeapMark, Value::VReg(rd), Value::None, Value::None));
                                        konst.remove(&rd);
                                    } else if m.profile_bytes > 0 && rs1 == crate::encode_riscv64::S9 {
                                        blk.insts.push(Inst::new(Opcode::ProfileBase, Value::VReg(rd), Value::None, Value::None));
                                        konst.remove(&rd);
                                    } else {
                                        blk.insts.push(Inst::mov(Value::VReg(rd), rval(rs1)));
                                        if let Some(&kv) = konst.get(&rs1) {
                                            konst.insert(rd, kv);
                                        } else {
                                            konst.remove(&rd);
                                        }
                                    }
                                    sp_off.remove(&rd);
                                } else {
                                    if rd == crate::encode_riscv64::T0
                                        && rs1 == crate::encode_riscv64::T0
                                        && imm == u64::MAX
                                    {
                                        if let Some((cc, ca, cb)) = t0_cond
                                            && let Some(inv) = cc.inverse()
                                        {
                                            t0_mask = Some((inv, ca, cb));
                                        } else {
                                            let bt = fresh();
                                            blk.insts.push(Inst::mov(bt, Value::VReg(crate::encode_riscv64::T0)));
                                            t0_mask = Some((Cond::Eq, bt, Value::Imm(0)));
                                        }
                                        t0_cond = None;
                                    } else if rd == crate::encode_riscv64::T0 {
                                        t0_mask = None;
                                        t0_cond = None;
                                    }
                                    blk.insts.push(Inst::new(Opcode::Add, Value::VReg(rd), rval(rs1), Value::Imm(imm)));
                                    konst.remove(&rd);
                                    sp_off.remove(&rd);
                                }
                                if rd == crate::encode_riscv64::T0 {
                                    t0_addr = None;
                                    if !(rs1 == crate::encode_riscv64::T0 && imm == u64::MAX) {
                                        t0_mask = None;
                                        t0_cond = None;
                                    }
                                } else if rd == crate::encode_riscv64::T1 {
                                    t1_shl3 = None;
                                }
                            }
                            1 => {
                                let sh = ((w >> 20) & 63) as u64;
                                if rd == crate::encode_riscv64::T1 && sh == 3 {
                                    let idx_tmp = fresh();
                                    blk.insts.push(Inst::mov(idx_tmp, rval(rs1)));
                                    t1_shl3 = Some(idx_tmp);
                                } else if rd == crate::encode_riscv64::T1 {
                                    t1_shl3 = None;
                                }
                                if rd == crate::encode_riscv64::T0 {
                                    t0_addr = None;
                                }
                                blk.insts.push(Inst::new(Opcode::Shl, Value::VReg(rd), rval(rs1), Value::Imm(sh)));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            2 => {
                                blk.insts.push(Inst::new(Opcode::SetLt, Value::VReg(rd), rval(rs1), Value::Imm(imm)));
                                if rd == crate::encode_riscv64::T0 {
                                    let ca = fresh();
                                    blk.insts.push(Inst::mov(ca, rval(rs1)));
                                    t0_cond = Some((Cond::Lt, ca, Value::Imm(imm)));
                                    t0_mask = None;
                                }
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            3 if imm == 1 => {
                                let (ca, cb) = if rd == rs1
                                    && let Some(prev) = blk.insts.last()
                                    && prev.op == Opcode::Xor
                                    && prev.dst == Value::VReg(rd)
                                {
                                    let prev = blk.insts.pop().unwrap();
                                    (prev.a, prev.b)
                                } else {
                                    (rval(rs1), Value::Imm(0))
                                };
                                if rd == crate::encode_riscv64::T0 {
                                    let ta = fresh();
                                    let tb = fresh();
                                    blk.insts.push(Inst::mov(ta, ca));
                                    blk.insts.push(Inst::mov(tb, cb));
                                    t0_cond = Some((Cond::Eq, ta, tb));
                                    t0_mask = None;
                                }
                                blk.insts.push(Inst::new(Opcode::SetEq, Value::VReg(rd), ca, cb));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            4 => {
                                blk.insts.push(Inst::new(Opcode::Xor, Value::VReg(rd), rval(rs1), Value::Imm(imm)));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            5 if (w >> 26) == 0x10 => {
                                let sh = ((w >> 20) & 63) as u64;
                                blk.insts.push(Inst::new(Opcode::Sar, Value::VReg(rd), rval(rs1), Value::Imm(sh)));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            6 => {
                                blk.insts.push(Inst::new(Opcode::Or, Value::VReg(rd), rval(rs1), Value::Imm(imm)));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            7 => {
                                blk.insts.push(Inst::new(Opcode::And, Value::VReg(rd), rval(rs1), Value::Imm(imm)));
                                konst.remove(&rd);
                                sp_off.remove(&rd);
                            }
                            _ => return Err(format!("unsupported RV OP-IMM {w:#010x}")),
                        }
                    }
                }
                0x37 => {
                    // LUI (+ optional ADDIW)
                    let hi = ((w & 0xffff_f000) as i32) as i64 as u64;
                    sp_off.remove(&rd);
                    if idx + 1 < last {
                        let nw = insts[idx + 1].word;
                        if (nw & 0x7f) == 0x1b && ((nw >> 7) & 31) == rd && ((nw >> 15) & 31) == rd && ((nw >> 12) & 7) == 0 {
                            let lo = ((nw as i32) >> 20) as i64 as u64;
                            let v = (hi.wrapping_add(lo) as i32) as i64 as u64;
                            blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(v)));
                            konst.insert(rd, v);
                            idx += 2;
                            continue;
                        }
                    }
                    blk.insts.push(Inst::mov(Value::VReg(rd), Value::Imm(hi)));
                    konst.insert(rd, hi);
                }
                0x33 => {
                    // OP (base, M, Zba, Zbb, Zicond)
                    let a = rval(rs1);
                    let b = rval(rs2);
                    match (f7, f3) {
                        (0x00, 0) if rd == 2 && (rs1 == 2 || rs2 == 2) => {
                            // Epilogue `add sp, sp, t0` for large frames
                            idx += 1;
                            continue;
                        }
                        (0x00, 0) if is_entry && rs1 == 2 && konst.get(&rs2).copied() == Some(frame as u64) => {
                            blk.insts.push(Inst::new(Opcode::Argv, Value::VReg(rd), Value::None, Value::None));
                            konst.remove(&rd);
                            sp_off.remove(&rd);
                        }
                        (0x00, 0) if rs1 == 2 && konst.contains_key(&rs2) => {
                            sp_off.insert(rd, konst[&rs2] as usize);
                            konst.remove(&rd);
                            idx += 1;
                            continue;
                        }
                        (0x00, 0) if rs2 == 2 && konst.contains_key(&rs1) => {
                            sp_off.insert(rd, konst[&rs1] as usize);
                            konst.remove(&rd);
                            idx += 1;
                            continue;
                        }
                        (0x00, 0) => {
                            if rd == crate::encode_riscv64::T0 {
                                let bt = fresh();
                                blk.insts.push(Inst::mov(bt, a));
                                if rs2 == crate::encode_riscv64::T1
                                    && let Some(it) = t1_shl3
                                {
                                    t0_addr = Some((bt, it, true));
                                } else {
                                    let it = fresh();
                                    blk.insts.push(Inst::mov(it, b));
                                    t0_addr = Some((bt, it, false));
                                }
                            } else if rd == crate::encode_riscv64::T1 {
                                t1_shl3 = None;
                            }
                            blk.insts.push(Inst::new(Opcode::Add, Value::VReg(rd), a, b));
                            sp_off.remove(&rd);
                        }
                        (0x20, 0) => {
                            if rd == crate::encode_riscv64::T0
                                && rs1 == 0
                                && rs2 == crate::encode_riscv64::T0
                            {
                                if let Some((cc, ca, cb)) = t0_cond {
                                    t0_mask = Some((cc, ca, cb));
                                } else {
                                    let bt = fresh();
                                    blk.insts.push(Inst::mov(bt, Value::VReg(crate::encode_riscv64::T0)));
                                    t0_mask = Some((Cond::Ne, bt, Value::Imm(0)));
                                }
                                t0_cond = None;
                            } else if rd == crate::encode_riscv64::T0 {
                                t0_mask = None;
                                t0_cond = None;
                            }
                            blk.insts.push(Inst::new(Opcode::Sub, Value::VReg(rd), a, b));
                        }
                        (0x00, 1) => blk.insts.push(Inst::new(Opcode::Shl, Value::VReg(rd), a, b)),
                        (0x00, 2) => {
                            if rd == crate::encode_riscv64::T0 {
                                let ta = fresh();
                                let tb = fresh();
                                blk.insts.push(Inst::mov(ta, a));
                                blk.insts.push(Inst::mov(tb, b));
                                t0_cond = Some((Cond::Lt, ta, tb));
                                t0_mask = None;
                            }
                            blk.insts.push(Inst::new(Opcode::SetLt, Value::VReg(rd), a, b));
                        }
                        (0x00, 3) if rs1 == 0 => {
                            let (ca, cb) = if rd == rs2
                                && let Some(prev) = blk.insts.last()
                                && prev.op == Opcode::Xor
                                && prev.dst == Value::VReg(rd)
                            {
                                let prev = blk.insts.pop().unwrap();
                                (prev.a, prev.b)
                            } else {
                                (b, Value::Imm(0))
                            };
                            if rd == crate::encode_riscv64::T0 {
                                let ta = fresh();
                                let tb = fresh();
                                blk.insts.push(Inst::mov(ta, ca));
                                blk.insts.push(Inst::mov(tb, cb));
                                t0_cond = Some((Cond::Ne, ta, tb));
                                t0_mask = None;
                            }
                            blk.insts.push(Inst::new(Opcode::SetNe, Value::VReg(rd), ca, cb));
                        }
                        (0x00, 4) => {
                            // Branchless Select idiom:
                            //   xor t1, on_true, on_false
                            //   and t1, t1, t0        (where t0 is mask from sub 0,t0 or addi t0,-1)
                            //   xor dst, t1, on_false
                            if rd == crate::encode_riscv64::T1
                                && let Some((sel_cmp, sel_a, sel_b)) = t0_mask
                                && idx + 2 < last
                            {
                                let w1 = insts[idx + 1].word;
                                let w2 = insts[idx + 2].word;
                                let is_and = (w1 & 0x7f) == 0x33
                                    && (w1 >> 25) == 0
                                    && ((w1 >> 12) & 7) == 7
                                    && ((w1 >> 7) & 31) == crate::encode_riscv64::T1
                                    && ((w1 >> 15) & 31) == crate::encode_riscv64::T1
                                    && ((w1 >> 20) & 31) == crate::encode_riscv64::T0;
                                let is_xor2 = (w2 & 0x7f) == 0x33
                                    && (w2 >> 25) == 0
                                    && ((w2 >> 12) & 7) == 4
                                    && ((w2 >> 15) & 31) == crate::encode_riscv64::T1
                                    && ((w2 >> 20) & 31) == rs2;
                                if is_and && is_xor2 {
                                    let sel_dst = (w2 >> 7) & 31;
                                    blk.insts.push(Inst {
                                        op: Opcode::Select,
                                        cmp: sel_cmp,
                                        dst: Value::VReg(sel_dst),
                                        a: sel_a,
                                        b: sel_b,
                                        c: a,
                                        d: b,
                                        ..Inst::default()
                                    });
                                    konst.remove(&sel_dst);
                                    sp_off.remove(&sel_dst);
                                    if sel_dst == crate::encode_riscv64::T0 {
                                        t0_addr = None;
                                        t0_cond = None;
                                        t0_mask = None;
                                    }
                                    t1_shl3 = None;
                                    idx += 3;
                                    continue;
                                }
                            }
                            blk.insts.push(Inst::new(Opcode::Xor, Value::VReg(rd), a, b));
                        }
                        (0x20, 5) => blk.insts.push(Inst::new(Opcode::Sar, Value::VReg(rd), a, b)),
                        (0x00, 6) => blk.insts.push(Inst::new(Opcode::Or, Value::VReg(rd), a, b)),
                        (0x00, 7) => blk.insts.push(Inst::new(Opcode::And, Value::VReg(rd), a, b)),
                        (0x01, 0) => blk.insts.push(Inst::new(Opcode::Mul, Value::VReg(rd), a, b)),
                        (0x01, 1) => blk.insts.push(Inst::new(Opcode::MulHi, Value::VReg(rd), a, b)),
                        (0x01, 3) => blk.insts.push(Inst::new(Opcode::UMulHi, Value::VReg(rd), a, b)),
                        (0x01, 4) => blk.insts.push(Inst::new(Opcode::Div, Value::VReg(rd), a, b)),
                        (0x01, 6) => blk.insts.push(Inst::new(Opcode::Mod, Value::VReg(rd), a, b)),
                        // Zba sh1add / sh2add / sh3add (`rd = rs2 + (rs1 << sh)`)
                        (0x10, 2) | (0x10, 4) | (0x10, 6) => {
                            let sh = (f3 / 2) as u64;
                            if rd == crate::encode_riscv64::T0 && sh == 3 {
                                let bt = fresh();
                                let it = fresh();
                                blk.insts.push(Inst::mov(bt, b));
                                blk.insts.push(Inst::mov(it, a));
                                t0_addr = Some((bt, it, true));
                            } else if rd == crate::encode_riscv64::T0 {
                                t0_addr = None;
                            } else if rd == crate::encode_riscv64::T1 {
                                t1_shl3 = None;
                            }
                            let t = fresh();
                            blk.insts.push(Inst::new(Opcode::Shl, t, a, Value::Imm(sh)));
                            blk.insts.push(Inst::new(Opcode::Add, Value::VReg(rd), b, t));
                        }
                        (0x20, 7) => blk.insts.push(Inst::new(Opcode::AndNot, Value::VReg(rd), a, b)),
                        (0x07, 5) => {
                            // Zicond Select idiom:
                            //   czero.eqz t1, on_true, cond
                            //   czero.nez t2, on_false, cond
                            //   or        dst, t1, t2
                            if rd == crate::encode_riscv64::T1 && idx + 2 < last {
                                let w1 = insts[idx + 1].word;
                                let w2 = insts[idx + 2].word;
                                let is_nez = (w1 & 0x7f) == 0x33
                                    && (w1 >> 25) == 0x07
                                    && ((w1 >> 12) & 7) == 7
                                    && ((w1 >> 7) & 31) == crate::encode_riscv64::T2
                                    && ((w1 >> 20) & 31) == rs2;
                                let is_or = (w2 & 0x7f) == 0x33
                                    && (w2 >> 25) == 0
                                    && ((w2 >> 12) & 7) == 6
                                    && ((w2 >> 15) & 31) == crate::encode_riscv64::T1
                                    && ((w2 >> 20) & 31) == crate::encode_riscv64::T2;
                                if is_nez && is_or {
                                    let on_false = (w1 >> 15) & 31;
                                    let sel_dst = (w2 >> 7) & 31;
                                    let (sel_cmp, sel_a, sel_b) = if rs2 == crate::encode_riscv64::T0
                                        && let Some((cc, ca, cb)) = t0_cond
                                    {
                                        (cc, ca, cb)
                                    } else {
                                        (Cond::Ne, b, Value::Imm(0))
                                    };
                                    blk.insts.push(Inst {
                                        op: Opcode::Select,
                                        cmp: sel_cmp,
                                        dst: Value::VReg(sel_dst),
                                        a: sel_a,
                                        b: sel_b,
                                        c: a,
                                        d: rval(on_false),
                                        ..Inst::default()
                                    });
                                    konst.remove(&sel_dst);
                                    sp_off.remove(&sel_dst);
                                    if sel_dst == crate::encode_riscv64::T0 {
                                        t0_addr = None;
                                        t0_cond = None;
                                        t0_mask = None;
                                    }
                                    t1_shl3 = None;
                                    idx += 3;
                                    continue;
                                }
                            }
                            blk.insts.push(Inst {
                                op: Opcode::Select,
                                cmp: Cond::Eq,
                                dst: Value::VReg(rd),
                                a: b,
                                b: Value::Imm(0),
                                c: Value::Imm(0),
                                d: a,
                                ..Inst::default()
                            });
                        }
                        (0x07, 7) => blk.insts.push(Inst {
                            op: Opcode::Select,
                            cmp: Cond::Ne,
                            dst: Value::VReg(rd),
                            a: b,
                            b: Value::Imm(0),
                            c: Value::Imm(0),
                            d: a,
                            ..Inst::default()
                        }),
                        _ => return Err(format!("unsupported RV OP {w:#010x}")),
                    }
                    konst.remove(&rd);
                }
                // RV64D FP loads & stores (`fld` / `fsd`)
                0x07 if f3 == 3 => {
                    let off = ((w as i32) >> 20) as i64;
                    let sp_base = if rs1 == 2 { Some(0usize) } else { sp_off.get(&rs1).copied() };
                    if let Some(base) = sp_base {
                        let uoff = (base as i64 + off) as usize;
                        if uoff >= frame {
                            let sw = (uoff - frame) / 8;
                            let locs = rf.arg_locs(&orig.signature());
                            if let Some(pi) = locs.iter().position(|&l| l == -1 - sw as i32) {
                                blk.insts.push(Inst {
                                    op: Opcode::LoadParam,
                                    dst: fval(rd),
                                    b: Value::Imm(pi as u64),
                                    ..Inst::default()
                                });
                            }
                        } else if uoff >= slot_base {
                            blk.insts.push(Inst::mov(fval(rd), Value::StackSlot((uoff - slot_base) as u32)));
                        }
                    } else if off % 8 == 0 {
                        blk.insts.push(Inst::new(Opcode::Load, fval(rd), rval(rs1), Value::Imm((off / 8) as u64)));
                    } else {
                        return Err("unaligned RV fld".to_owned());
                    }
                }
                0x27 if f3 == 3 => {
                    let raw = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
                    let off = ((raw << 20) >> 20) as i64;
                    let sp_base = if rs1 == 2 { Some(0usize) } else { sp_off.get(&rs1).copied() };
                    if let Some(base) = sp_base {
                        let uoff = (base as i64 + off) as usize;
                        if uoff < out_bytes {
                            out_args.insert(uoff / 8, fval(rs2));
                        } else if uoff >= slot_base {
                            blk.insts.push(Inst::mov(Value::StackSlot((uoff - slot_base) as u32), fval(rs2)));
                        }
                    } else if off % 8 == 0 {
                        blk.insts.push(Inst {
                            op: Opcode::Store,
                            a: rval(rs1),
                            b: Value::Imm((off / 8) as u64),
                            c: fval(rs2),
                            ..Inst::default()
                        });
                    } else {
                        return Err("unaligned RV fsd".to_owned());
                    }
                }
                // RV64D FP arithmetic, comparisons, conversions & register moves
                0x53 => {
                    match f7 {
                        0x01 => blk.insts.push(Inst::new(Opcode::FAdd, fval(rd), fval(rs1), fval(rs2))),
                        0x05 => blk.insts.push(Inst::new(Opcode::FSub, fval(rd), fval(rs1), fval(rs2))),
                        0x09 => blk.insts.push(Inst::new(Opcode::FMul, fval(rd), fval(rs1), fval(rs2))),
                        0x0d => blk.insts.push(Inst::new(Opcode::FDiv, fval(rd), fval(rs1), fval(rs2))),
                        0x11 if f3 == 0 && rs1 == rs2 => blk.insts.push(Inst::mov(fval(rd), fval(rs1))),
                        0x2d => blk.insts.push(Inst::new(Opcode::FSqrt, fval(rd), fval(rs1), Value::None)),
                        0x51 => {
                            let fop = match f3 {
                                2 => Opcode::FEq,
                                1 => Opcode::FLt,
                                0 => Opcode::FLe,
                                _ => return Err(format!("unsupported RV fcmp f3={f3}")),
                            };
                            // Check for `feq.d rd, fa, fb; xori rd, rd, 1` -> FNe
                            if fop == Opcode::FEq
                                && idx + 1 < last
                                && (insts[idx + 1].word & 0x7f) == 0x13
                                && ((insts[idx + 1].word >> 12) & 7) == 4
                                && ((insts[idx + 1].word >> 7) & 31) == rd
                                && ((insts[idx + 1].word >> 15) & 31) == rd
                                && ((insts[idx + 1].word as i32) >> 20) == 1
                            {
                                blk.insts.push(Inst::new(Opcode::FNe, Value::VReg(rd), fval(rs1), fval(rs2)));
                                konst.remove(&rd);
                                idx += 2;
                                continue;
                            }
                            blk.insts.push(Inst::new(fop, Value::VReg(rd), fval(rs1), fval(rs2)));
                            konst.remove(&rd);
                        }
                        0x69 => blk.insts.push(Inst::new(Opcode::IntToFloat, fval(rd), rval(rs1), Value::None)),
                        0x61 => {
                            // FloatToInt: `fcvt.l.d t0, fa, rtz` (optionally followed by NaN-zeroing `feq.d t1, fa, fa; czero/select`)
                            blk.insts.push(Inst::new(Opcode::FloatToInt, Value::VReg(rd), fval(rs1), Value::None));
                            konst.remove(&rd);
                        }
                        0x71 if f3 == 0 => {
                            blk.insts.push(Inst::mov(Value::VReg(rd), fval(rs1)));
                            konst.remove(&rd);
                        }
                        0x79 if f3 == 0 => blk.insts.push(Inst::mov(fval(rd), rval(rs1))),
                        _ => return Err(format!("unsupported RV OP-FP {w:#010x}")),
                    }
                }
                0x67 => {
                    // Standalone JALR: indirect call (`rd == 1`) or indirect tail jump (`rd == 0`)
                    let is_tail = rd == 0;
                    let sig_text = ext
                        .and_then(|e| e.indirect.get(&(mi.at - fm.offset)).cloned())
                        .or_else(|| {
                            orig.blocks
                                .iter()
                                .flat_map(|b| &b.insts)
                                .find(|i| i.op == Opcode::CallIndirect)
                                .map(|i| i.target.clone())
                        })
                        .ok_or_else(|| "RV indirect jalr missing signature".to_owned())?;
                    let sig = parse_indirect_sig(&sig_text)
                        .map_err(|e| format!("bad RV indirect sig: {e}"))?;
                    let locs = rf.arg_locs(&sig);
                    let mut args = SmallVec::with_capacity(locs.len());
                    for &l in &locs {
                        if l >= 0 {
                            args.push(Value::VReg(l as u32));
                        } else {
                            let sw = (-1 - l) as usize;
                            args.push(*out_args.get(&sw).ok_or_else(|| "missing RV indirect stack arg".to_owned())?);
                        }
                    }
                    let rc = rf.result_color(&sig);
                    let dst = if rc >= 0 { Value::VReg(rc as u32) } else { Value::None };
                    blk.insts.push(Inst {
                        op: Opcode::CallIndirect,
                        dst,
                        a: rval(rs1),
                        target: sig_text,
                        args,
                        scope: if is_tail { TAIL_JUMP_SCOPE } else { NON_TAIL_CALL_SCOPE },
                        ..Inst::default()
                    });
                    konst.clear();
                    out_args.clear();
                    if is_tail {
                        term = Some(Term::ret(dst));
                        break;
                    }
                }
                0x03 if f3 == 4 => {
                    // LBU rd, off(rs1)
                    let off = ((w as i32) >> 20) as i64 as u64;
                    if off == 0
                        && rs1 == crate::encode_riscv64::T0
                        && let Some((base, idx_v, false)) = t0_addr
                    {
                        blk.insts.push(Inst::new(Opcode::LoadByte, Value::VReg(rd), base, idx_v));
                    } else {
                        blk.insts.push(Inst::new(Opcode::LoadByte, Value::VReg(rd), rval(rs1), Value::Imm(off)));
                    }
                    if rd == crate::encode_riscv64::T0 {
                        t0_addr = None;
                    } else if rd == crate::encode_riscv64::T1 {
                        t1_shl3 = None;
                    }
                    konst.remove(&rd);
                    sp_off.remove(&rd);
                }
                0x23 if f3 == 0 => {
                    // SB rs2, off(rs1)
                    let raw = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
                    let off = ((raw << 20) >> 20) as i64 as u64;
                    if off == 0
                        && rs1 == crate::encode_riscv64::T0
                        && let Some((base, idx_v, false)) = t0_addr
                    {
                        blk.insts.push(Inst {
                            op: Opcode::StoreByte,
                            a: base,
                            b: idx_v,
                            c: rval(rs2),
                            ..Inst::default()
                        });
                    } else {
                        blk.insts.push(Inst {
                            op: Opcode::StoreByte,
                            a: rval(rs1),
                            b: Value::Imm(off),
                            c: rval(rs2),
                            ..Inst::default()
                        });
                    }
                }
                0x03 if f3 == 3 => {
                    // LD rd, off(rs1)
                    let off = ((w as i32) >> 20) as i64;
                    let sp_base = if rs1 == 2 { Some(0usize) } else { sp_off.get(&rs1).copied() };
                    if let Some(base) = sp_base {
                        let uoff = (base as i64 + off) as usize;
                        if uoff >= frame {
                            let sw = (uoff - frame) / 8;
                            let locs = rf.arg_locs(&orig.signature());
                            if let Some(pi) = locs.iter().position(|&l| l == -1 - sw as i32) {
                                blk.insts.push(Inst {
                                    op: Opcode::LoadParam,
                                    dst: Value::VReg(rd),
                                    b: Value::Imm(pi as u64),
                                    ..Inst::default()
                                });
                            }
                        } else if uoff >= slot_base {
                            blk.insts.push(Inst::mov(
                                Value::VReg(rd),
                                Value::StackSlot((uoff - slot_base) as u32),
                            ));
                        }
                    } else if off == 0
                        && rs1 == crate::encode_riscv64::T0
                        && let Some((base, idx_v, true)) = t0_addr
                    {
                        blk.insts.push(Inst::new(Opcode::Load, Value::VReg(rd), base, idx_v));
                    } else if off % 8 == 0 {
                        blk.insts.push(Inst::new(
                            Opcode::Load,
                            Value::VReg(rd),
                            rval(rs1),
                            Value::Imm((off / 8) as u64),
                        ));
                    } else {
                        return Err("unaligned RV ld".to_owned());
                    }
                    if rd == crate::encode_riscv64::T0 {
                        t0_addr = None;
                    } else if rd == crate::encode_riscv64::T1 {
                        t1_shl3 = None;
                    }
                    konst.remove(&rd);
                    sp_off.remove(&rd);
                }
                0x23 if f3 == 3 => {
                    // SD rs2, off(rs1)
                    let raw = (((w >> 25) << 5) | ((w >> 7) & 31)) as i32;
                    let off = ((raw << 20) >> 20) as i64;
                    let sp_base = if rs1 == 2 { Some(0usize) } else { sp_off.get(&rs1).copied() };
                    if let Some(base) = sp_base {
                        let uoff = (base as i64 + off) as usize;
                        if uoff < out_bytes {
                            out_args.insert(uoff / 8, rval(rs2));
                        } else if uoff >= slot_base {
                            blk.insts.push(Inst::mov(
                                Value::StackSlot((uoff - slot_base) as u32),
                                rval(rs2),
                            ));
                        }
                    } else if off == 0
                        && rs1 == crate::encode_riscv64::T0
                        && let Some((base, idx_v, true)) = t0_addr
                    {
                        blk.insts.push(Inst {
                            op: Opcode::Store,
                            a: base,
                            b: idx_v,
                            c: rval(rs2),
                            ..Inst::default()
                        });
                    } else if off % 8 == 0 {
                        blk.insts.push(Inst {
                            op: Opcode::Store,
                            a: rval(rs1),
                            b: Value::Imm((off / 8) as u64),
                            c: rval(rs2),
                            ..Inst::default()
                        });
                    } else {
                        return Err("unaligned RV sd".to_owned());
                    }
                }
                0x17 => {
                    // AUIPC paired with ADDI (DataAddr / FuncAddr) or JALR (call / halt / tail jump)
                    if idx + 1 < last && (insts[idx + 1].word & 0x7f) == 0x13 && ((insts[idx + 1].word >> 12) & 7) == 0 {
                        let dst_r = (insts[idx + 1].word >> 7) & 31;
                        if let Some(rel) = relocs.get(&mi.at) {
                            let is_data = m.rodata.symbol(&rel.symbol).is_some()
                                || rel.symbol.starts_with(".L")
                                || rel.symbol.starts_with("__hi_");
                            blk.insts.push(Inst {
                                op: if is_data { Opcode::DataAddr } else { Opcode::FuncAddr },
                                dst: Value::VReg(dst_r),
                                target: rel.symbol.clone(),
                                ..Inst::default()
                            });
                            konst.remove(&dst_r);
                            idx += 2;
                            continue;
                        }
                        let hi = ((w & 0xffff_f000) as i32) as i64;
                        let lo = ((insts[idx + 1].word as i32) >> 20) as i64;
                        let tgt = (mi.at as i64 + hi + lo) as usize;
                        if let Some(callee_fm) = starts.get(&tgt) {
                            blk.insts.push(Inst {
                                op: Opcode::FuncAddr,
                                dst: Value::VReg(dst_r),
                                target: callee_fm.name.clone(),
                                ..Inst::default()
                            });
                            konst.remove(&dst_r);
                            idx += 2;
                            continue;
                        }
                    }
                    if idx + 1 < last && (insts[idx + 1].word & 0x7f) == 0x67 {
                        if let Some(rel) = relocs.get(&mi.at)
                            && rel.symbol == crate::common::RT_HALT
                        {
                            term = Some(Term::exit(Value::VReg(10)));
                            break;
                        }
                        let next_mi = &insts[idx + 1];
                        let tgt = next_mi.target.ok_or_else(|| "auipc+jalr without target".to_owned())?;
                        let callee_fm = starts.get(&tgt).ok_or_else(|| format!("unknown RV call target {tgt:#x}"))?;
                        let sig = sigs.get(&callee_fm.name).ok_or_else(|| "missing callee sig".to_owned())?;
                        if sig.c.is_some() {
                            return Err("C ABI call kept at level-1".to_owned());
                        }
                        let locs = rf.arg_locs(sig);
                        let mut args = SmallVec::with_capacity(locs.len());
                        for &l in &locs {
                            if l >= 0 {
                                args.push(Value::VReg(l as u32));
                            } else {
                                let sw = (-1 - l) as usize;
                                args.push(*out_args.get(&sw).ok_or_else(|| "missing stack arg".to_owned())?);
                            }
                        }
                        let rc = rf.result_color(sig);
                        let dst = if rc >= 0 { Value::VReg(rc as u32) } else { Value::None };
                        let mut ci = Inst::call(dst, &callee_fm.name, args);
                        ci.scope = if next_mi.is_call { NON_TAIL_CALL_SCOPE } else { TAIL_JUMP_SCOPE };
                        blk.insts.push(ci);
                        out_args.clear();
                        if !next_mi.is_call {
                            term = Some(Term::ret(dst));
                            break;
                        }
                        idx += 2;
                        continue;
                    }
                    return Err(format!("unpaired auipc at {:#x}", mi.at));
                }
                0x63 => {
                    let c = match f3 {
                        0 => Cond::Eq,
                        1 => Cond::Ne,
                        4 => Cond::Lt,
                        5 => Cond::Ge,
                        _ => return Err(format!("unsupported RV branch f3={f3}")),
                    };
                    let tgt = mi.target.unwrap();
                    let els = if idx + 1 < last && insts[idx + 1].is_jump {
                        lift_label(insts[idx + 1].target.unwrap())
                    } else {
                        next_label.clone().ok_or_else(|| "RV branch falls off end".to_owned())?
                    };
                    term = Some(Term::if_branch(c, rval(rs1), rval(rs2), lift_label(tgt), els));
                    break;
                }
                0x6f if rd == 0 => {
                    let tgt = mi.target.unwrap();
                    term = Some(Term::branch(lift_label(tgt)));
                    break;
                }
                _ => return Err(format!("unsupported RISC-V word {w:#010x} at {:#x}", mi.at)),
            }
            idx += 1;
        }

        blk.term = match term {
            Some(t) => t,
            None => Term::branch(next_label.ok_or_else(|| "RV block falls off end".to_owned())?),
        };
        lifted_blocks.push(blk);
    }

    finalize_lifted(orig, is_entry, rf, lifted_blocks)
}

fn collapse_rv_macros(
    insts: &[DecodedRiscv64],
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    slot_base: usize,
) -> X86MacroTable {
    let mut macros: HashMap<usize, (usize, Vec<Inst>)> = HashMap::new();
    let mut internal: HashSet<usize> = HashSet::new();
    let mut addr_to_idx: HashMap<usize, usize> = HashMap::with_capacity(insts.len());
    for (i, mi) in insts.iter().enumerate() {
        addr_to_idx.insert(mi.at, i);
    }

    let macro_insts: Vec<(Inst, Vec<u32>, Option<usize>)> = orig
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| matches!(i.op, Opcode::Vector | Opcode::Spawn | Opcode::Join))
        .filter_map(|vi| {
            crate::encode_riscv64::encode_macro_inst(m, slot_base, vi)
                .map(|(words, call_w)| (vi.clone(), words, call_w))
        })
        .collect();

    let rval = |r: u32| if r == 0 { Value::Imm(0) } else { Value::VReg(r) };

    let mut i = 0usize;
    while i < insts.len() {
        // 1. Alloc macro: sub t0, s10, s11; srli t0, t0, 3; bgeu t0, w, ok; ...; slli/sh3add t0, w, s11; mv dst, s11; mv s11, t0
        if i + 6 < insts.len()
            && insts[i].word == 0x41bd_02b3 // sub t0(5), s10(26), s11(27)
            && insts[i + 1].word == 0x0032_d293 // srli t0(5), t0(5), 3
            && (insts[i + 2].word & 0x000f_f07f) == 0x0002_f063 // bgeu t0, rs2, ok
            && let Some(ok_addr) = insts[i + 2].target
            && let Some(&ok_idx) = addr_to_idx.get(&ok_addr)
            && ok_idx > i + 2
        {
            let w_reg = (insts[i + 2].word >> 20) & 31;
            // After ok_idx: either `sh3add t0, w, s11` (1 word) or `slli t1, w, 3; add t0, s11, t1` (2 words)
            let bump_len = if ok_idx < insts.len()
                && (insts[ok_idx].word & 0xfe00_707f) == 0x2000_6033
            {
                1usize
            } else if ok_idx + 1 < insts.len()
                && (insts[ok_idx].word & 0x7f) == 0x13
                && (insts[ok_idx + 1].word & 0x7f) == 0x33
            {
                2usize
            } else {
                0
            };
            if bump_len > 0 && ok_idx + bump_len + 1 < insts.len() {
                let dst_w = insts[ok_idx + bump_len].word;
                let set_s11 = insts[ok_idx + bump_len + 1].word;
                let dst_opt = if (dst_w & 0xffff_f07f) == 0x000d_8013 {
                    // mv rd, s11
                    Some(Value::VReg((dst_w >> 7) & 31))
                } else if (dst_w & 0x01ff_f07f) == 0x01b1_3023 {
                    // sd s11, off(sp)
                    let raw = (((dst_w >> 25) << 5) | ((dst_w >> 7) & 31)) as i32;
                    let off = ((raw << 20) >> 20) as usize;
                    (off >= slot_base).then_some(Value::StackSlot((off - slot_base) as u32))
                } else {
                    None
                };
                if set_s11 == 0x0002_8d93 // mv s11(27), t0(5)
                    && let Some(dst) = dst_opt
                {
                    let ei = ok_idx + bump_len + 2;
                    for k in i..ei {
                        internal.insert(k);
                    }
                    macros.insert(i, (ei, vec![Inst::new(Opcode::Alloc, dst, rval(w_reg), Value::None)]));
                    i = ei;
                    continue;
                }
            }
        }

        // 2. Bit-exact RVV Vector / Spawn / Join macros
        if !macro_insts.is_empty() {
            let mut matched = None;
            for (vi, words, call_w) in &macro_insts {
                if i + words.len() > insts.len() {
                    continue;
                }
                let ok = words.iter().enumerate().all(|(j, &want)| {
                    if let Some(cw) = call_w {
                        if j == *cw {
                            return (insts[i + j].word & 0x7f) == 0x17;
                        }
                        if j == *cw + 1 {
                            return (insts[i + j].word & 0x7f) == 0x67
                                && insts[i + j]
                                    .target
                                    .and_then(|t| starts.get(&t))
                                    .is_some_and(|fm| fm.name == vi.target);
                        }
                    }
                    insts[i + j].word == want
                });
                if ok {
                    matched = Some((i + words.len(), vi.clone()));
                    break;
                }
            }
            if let Some((ei, vi)) = matched {
                for k in i..ei {
                    internal.insert(k);
                }
                macros.insert(i, (ei, vec![vi]));
                i = ei;
                continue;
            }
        }

        i += 1;
    }
    (macros, internal)
}

// ===========================================================================
// 4. eBPF Lifter (RFC 9669)
// ===========================================================================

#[allow(clippy::too_many_arguments)]
pub fn lift_bpf_ext(
    insts: &[DecodedBpf],
    fm: &FuncMap,
    orig: &Function,
    m: &Module,
    starts: &HashMap<usize, &FuncMap>,
    relocs: Option<&HashMap<usize, &Reloc>>,
    rf: &RegFile,
) -> Result<Function, String> {
    if insts.is_empty() {
        return Err("no eBPF instructions".to_owned());
    }
    let is_entry = !m.entry.is_empty() && orig.name == m.entry;
    let start = fm.offset;
    let end = fm.offset + fm.size;

    // Detect frame bytes (for distinguishing FrameLoad/FrameStore vs StackSlot offsets)
    let mut frame_bytes = 0usize;
    for b in &orig.blocks {
        for inst in &b.insts {
            if matches!(inst.op, Opcode::FrameLoad | Opcode::FrameStore)
                && let Some(off) = inst.b.as_imm()
            {
                frame_bytes = frame_bytes.max((off as usize).min(512));
            }
        }
    }

    // Detect optional raising-subprogram trap word initialization at entry:
    //   entry: stdw [r10 - trap], 0    |   subprog: stxdw [r10 - trap], r(1+params)
    let mut trap_off: Option<i16> = None;
    let mut body_start = 0usize;
    if let Some(first) = insts.first() {
        let is_entry_trap_init = is_entry
            && first.opcode == encode_bpf::BPF_STDW
            && first.dst == encode_bpf::R10
            && first.imm == 0
            && first.off < -(frame_bytes as i16);
        let is_sub_trap_init = !is_entry
            && first.opcode == encode_bpf::BPF_STXDW
            && first.dst == encode_bpf::R10
            && first.src == encode_bpf::R1 + orig.params.len() as u8
            && first.off < -(frame_bytes as i16);
        if is_entry_trap_init || is_sub_trap_init {
            trap_off = Some(first.off);
            body_start = 1;
        }
    }
    let insts = &insts[body_start..];
    if insts.is_empty() {
        return Err("no eBPF body instructions".to_owned());
    }

    // Pre-pass: collapse eBPF `setcc`, `select_value`, `FrameLoad`/`FrameStore`/
    // `BlockLoad`/`BlockStore`, and raising-subprogram post-call trap-flag checks.
    let (macros, macro_internal) = collapse_bpf_macros(insts, frame_bytes, trap_off);

    let leaders = split_leaders(
        insts.len(),
        |i| insts[i].at,
        |i| {
            if macro_internal.contains(&i) {
                None
            } else {
                insts[i].target
            }
        },
        |i| insts[i].is_call,
        |i| {
            if macro_internal.contains(&i) {
                return false;
            }
            let op = insts[i].opcode;
            op == encode_bpf::BPF_EXIT || op == encode_bpf::BPF_JA || ((op & 7) == 5 && !insts[i].is_call)
        },
        start,
        end,
    );

    let mut lifted_blocks = Vec::with_capacity(leaders.len());
    for (k, &first) in leaders.iter().enumerate() {
        let last = if k + 1 < leaders.len() {
            leaders[k + 1]
        } else {
            insts.len()
        };
        let next_label = if last < insts.len() {
            Some(lift_label(insts[last].at))
        } else {
            None
        };
        let mut blk = Block::new(lift_label(insts[first].at));
        let mut term: Option<Term> = None;

        let mut offset_i = 0usize;
        let slice = &insts[first..last];
        while offset_i < slice.len() {
            let abs_i = first + offset_i;
            if let Some((macro_end, macro_inst)) = macros.get(&abs_i) {
                blk.insts.push(macro_inst.clone());
                offset_i = macro_end - first;
                continue;
            }
            // Pattern: FrameAddr (`mov r, r10; add r, -off`)
            if offset_i + 1 < slice.len()
                && slice[offset_i].opcode == (encode_bpf::BPF_MOV | encode_bpf::BPF_X)
                && slice[offset_i].src == encode_bpf::R10
                && slice[offset_i + 1].opcode == encode_bpf::BPF_ADD
                && slice[offset_i + 1].dst == slice[offset_i].dst
                && slice[offset_i + 1].imm < 0
            {
                let off = (-slice[offset_i + 1].imm) as u64;
                if (off as usize) <= frame_bytes || frame_bytes == 0 {
                    let dst_reg = Value::VReg(slice[offset_i].dst as u32);
                    blk.insts.push(Inst::new(
                        Opcode::FrameAddr,
                        dst_reg,
                        Value::None,
                        Value::Imm(off),
                    ));
                    offset_i += 2;
                    continue;
                }
            }
            // Pattern: raising-subprogram trap exit (`ldxdw r5, [r10-trap]; stdw [r5+0], 1; exit`)
            if let Some(toff) = trap_off
                && offset_i + 2 < slice.len()
                && slice[offset_i].opcode == encode_bpf::BPF_LDXDW
                && slice[offset_i].dst == encode_bpf::R5
                && slice[offset_i].src == encode_bpf::R10
                && slice[offset_i].off == toff
                && slice[offset_i + 1].opcode == encode_bpf::BPF_STDW
                && slice[offset_i + 1].dst == encode_bpf::R5
                && slice[offset_i + 1].imm == 1
                && slice[offset_i + 2].opcode == encode_bpf::BPF_EXIT
            {
                term = Some(Term::exit(Value::VReg(0)));
                break;
            }
            // Pattern: variable-index LoadByte emitted as:
            //   mov r4, idx; add r4, base; ldxb dst, [r4 + 0]
            if offset_i + 2 < slice.len()
                && slice[offset_i].opcode == (encode_bpf::BPF_MOV | encode_bpf::BPF_X)
                && slice[offset_i].dst == encode_bpf::R4
                && slice[offset_i + 1].opcode == (encode_bpf::BPF_ADD | encode_bpf::BPF_X)
                && slice[offset_i + 1].dst == encode_bpf::R4
                && slice[offset_i + 2].opcode == encode_bpf::BPF_LDXB
                && slice[offset_i + 2].src == encode_bpf::R4
                && slice[offset_i + 2].off == 0
            {
                let idx_reg = Value::VReg(slice[offset_i].src as u32);
                let base_reg = Value::VReg(slice[offset_i + 1].src as u32);
                let dst_reg = Value::VReg(slice[offset_i + 2].dst as u32);
                blk.insts
                    .push(Inst::new(Opcode::LoadByte, dst_reg, base_reg, idx_reg));
                offset_i += 3;
                continue;
            }
            // Pattern: variable-index LoadByte when idx is already in r4:
            //   add r4, base; ldxb dst, [r4 + 0]
            if offset_i + 1 < slice.len()
                && slice[offset_i].opcode == (encode_bpf::BPF_ADD | encode_bpf::BPF_X)
                && slice[offset_i].dst == encode_bpf::R4
                && slice[offset_i + 1].opcode == encode_bpf::BPF_LDXB
                && slice[offset_i + 1].src == encode_bpf::R4
                && slice[offset_i + 1].off == 0
            {
                let base_reg = Value::VReg(slice[offset_i].src as u32);
                let dst_reg = Value::VReg(slice[offset_i + 1].dst as u32);
                blk.insts.push(Inst::new(
                    Opcode::LoadByte,
                    dst_reg,
                    base_reg,
                    Value::VReg(encode_bpf::R4 as u32),
                ));
                offset_i += 2;
                continue;
            }
            // Pattern: variable-index Load emitted as:
            //   mov r4, idx; lsh r4, 3; add r4, base; ldxdw dst, [r4 + 0]
            if offset_i + 3 < slice.len()
                && slice[offset_i].opcode == (encode_bpf::BPF_MOV | encode_bpf::BPF_X)
                && slice[offset_i].dst == encode_bpf::R4
                && slice[offset_i + 1].opcode == encode_bpf::BPF_LSH
                && slice[offset_i + 1].dst == encode_bpf::R4
                && slice[offset_i + 1].imm == 3
                && slice[offset_i + 2].opcode == (encode_bpf::BPF_ADD | encode_bpf::BPF_X)
                && slice[offset_i + 2].dst == encode_bpf::R4
                && slice[offset_i + 3].opcode == encode_bpf::BPF_LDXDW
                && slice[offset_i + 3].src == encode_bpf::R4
                && slice[offset_i + 3].off == 0
            {
                let idx_reg = Value::VReg(slice[offset_i].src as u32);
                let base_reg = Value::VReg(slice[offset_i + 2].src as u32);
                let dst_reg = Value::VReg(slice[offset_i + 3].dst as u32);
                blk.insts
                    .push(Inst::new(Opcode::Load, dst_reg, base_reg, idx_reg));
                offset_i += 4;
                continue;
            }

            let mi = &slice[offset_i];
            let op = mi.opcode;
            let dst = Value::VReg(mi.dst as u32);
            let is_reg_src = (op & encode_bpf::BPF_X) != 0;
            let rhs = if is_reg_src {
                Value::VReg(mi.src as u32)
            } else {
                Value::Imm(mi.imm as i64 as u64)
            };
            match op {
                encode_bpf::BPF_EXIT => {
                    term = Some(if is_entry {
                        Term::exit(Value::VReg(0))
                    } else {
                        Term::ret(Value::VReg(0))
                    });
                    break;
                }
                encode_bpf::BPF_JA => {
                    let tgt = mi.target.ok_or_else(|| "bpf ja without target".to_owned())?;
                    term = Some(Term::branch(lift_label(tgt)));
                    break;
                }
                encode_bpf::BPF_LDDW => {
                    if mi.src == encode_bpf::BPF_PSEUDO_MAP_FD {
                        let sym = relocs
                            .and_then(|rs| rs.get(&mi.at))
                            .map(|r| r.symbol.clone())
                            .unwrap_or_else(|| format!("map_{:x}", mi.at));
                        blk.insts.push(Inst::call(
                            dst,
                            format!("bpf%map${sym}"),
                            SmallVec::new(),
                        ));
                    } else if mi.src != 0 {
                        return Err("bpf non-map pseudo lddw kept at level-1".to_owned());
                    } else {
                        blk.insts.push(Inst::mov(dst, Value::Imm(mi.imm64)));
                    }
                }
                encode_bpf::BPF_MOV | 0xbf => {
                    blk.insts.push(Inst::mov(dst, rhs));
                }
                encode_bpf::BPF_ADD | 0x0f => blk.insts.push(Inst::new(Opcode::Add, dst, dst, rhs)),
                encode_bpf::BPF_SUB | 0x1f => blk.insts.push(Inst::new(Opcode::Sub, dst, dst, rhs)),
                encode_bpf::BPF_MUL | 0x2f => blk.insts.push(Inst::new(Opcode::Mul, dst, dst, rhs)),
                encode_bpf::BPF_DIV | 0x3f if mi.off == 1 => {
                    blk.insts.push(Inst::new(Opcode::Div, dst, dst, rhs))
                }
                encode_bpf::BPF_MOD | 0x9f if mi.off == 1 => {
                    blk.insts.push(Inst::new(Opcode::Mod, dst, dst, rhs))
                }
                encode_bpf::BPF_OR | 0x4f => blk.insts.push(Inst::new(Opcode::Or, dst, dst, rhs)),
                encode_bpf::BPF_AND | 0x5f => blk.insts.push(Inst::new(Opcode::And, dst, dst, rhs)),
                encode_bpf::BPF_LSH | 0x6f => blk.insts.push(Inst::new(Opcode::Shl, dst, dst, rhs)),
                encode_bpf::BPF_XOR | 0xaf => blk.insts.push(Inst::new(Opcode::Xor, dst, dst, rhs)),
                encode_bpf::BPF_ARSH | 0xcf => blk.insts.push(Inst::new(Opcode::Sar, dst, dst, rhs)),
                encode_bpf::BPF_LDXDW if mi.src == encode_bpf::R10 => {
                    let neg_off = -(mi.off as i32);
                    if frame_bytes > 0 && neg_off > 0 && (neg_off as usize) <= frame_bytes {
                        let idx = ((frame_bytes as i32 - neg_off) / 8) as u64;
                        blk.insts.push(Inst {
                            op: Opcode::FrameLoad,
                            dst,
                            a: Value::Imm(idx),
                            b: Value::Imm(frame_bytes as u64),
                            c: Value::Imm((frame_bytes / 8) as u64),
                            ..Inst::default()
                        });
                    } else {
                        let slot = (-8i32 - frame_bytes as i32 - mi.off as i32) as u32;
                        blk.insts.push(Inst::mov(dst, Value::StackSlot(slot)));
                    }
                }
                encode_bpf::BPF_LDXDW => {
                    if mi.off % 8 != 0 {
                        return Err(format!("unaligned bpf ldxdw off={}", mi.off));
                    }
                    blk.insts.push(Inst::new(
                        Opcode::Load,
                        dst,
                        Value::VReg(mi.src as u32),
                        Value::Imm((mi.off / 8) as i64 as u64),
                    ));
                }
                encode_bpf::BPF_STXDW if mi.dst == encode_bpf::R10 => {
                    let neg_off = -(mi.off as i32);
                    if frame_bytes > 0 && neg_off > 0 && (neg_off as usize) <= frame_bytes {
                        let idx = ((frame_bytes as i32 - neg_off) / 8) as u64;
                        blk.insts.push(Inst {
                            op: Opcode::FrameStore,
                            a: Value::Imm(idx),
                            b: Value::Imm(frame_bytes as u64),
                            c: Value::VReg(mi.src as u32),
                            d: Value::Imm((frame_bytes / 8) as u64),
                            ..Inst::default()
                        });
                    } else {
                        let slot = (-8i32 - frame_bytes as i32 - mi.off as i32) as u32;
                        blk.insts
                            .push(Inst::mov(Value::StackSlot(slot), Value::VReg(mi.src as u32)));
                    }
                }
                encode_bpf::BPF_STDW if mi.dst == encode_bpf::R10 => {
                    let neg_off = -(mi.off as i32);
                    if frame_bytes > 0 && neg_off > 0 && (neg_off as usize) <= frame_bytes {
                        let idx = ((frame_bytes as i32 - neg_off) / 8) as u64;
                        blk.insts.push(Inst {
                            op: Opcode::FrameStore,
                            a: Value::Imm(idx),
                            b: Value::Imm(frame_bytes as u64),
                            c: Value::Imm(mi.imm as i64 as u64),
                            d: Value::Imm((frame_bytes / 8) as u64),
                            ..Inst::default()
                        });
                    } else {
                        let slot = (-8i32 - frame_bytes as i32 - mi.off as i32) as u32;
                        blk.insts
                            .push(Inst::mov(Value::StackSlot(slot), Value::Imm(mi.imm as i64 as u64)));
                    }
                }
                encode_bpf::BPF_STXDW => {
                    if mi.off % 8 != 0 {
                        return Err(format!("unaligned bpf stxdw off={}", mi.off));
                    }
                    blk.insts.push(Inst {
                        op: Opcode::Store,
                        a: Value::VReg(mi.dst as u32),
                        b: Value::Imm((mi.off / 8) as i64 as u64),
                        c: Value::VReg(mi.src as u32),
                        ..Inst::default()
                    });
                }
                encode_bpf::BPF_LDXB => {
                    if mi.off == 0
                        && mi.src == encode_bpf::R4
                        && let Some(prev) = blk.insts.last().cloned()
                        && prev.op == Opcode::Add
                        && prev.dst == Value::VReg(encode_bpf::R4 as u32)
                        && prev.a == Value::VReg(encode_bpf::R4 as u32)
                    {
                        blk.insts.pop();
                        blk.insts.push(Inst::new(
                            Opcode::LoadByte,
                            dst,
                            prev.b,
                            Value::VReg(encode_bpf::R4 as u32),
                        ));
                    } else {
                        blk.insts.push(Inst::new(
                            Opcode::LoadByte,
                            dst,
                            Value::VReg(mi.src as u32),
                            Value::Imm(mi.off as i64 as u64),
                        ));
                    }
                }
                encode_bpf::BPF_STXB => {
                    blk.insts.push(Inst {
                        op: Opcode::StoreByte,
                        a: Value::VReg(mi.dst as u32),
                        b: Value::Imm(mi.off as i64 as u64),
                        c: Value::VReg(mi.src as u32),
                        ..Inst::default()
                    });
                }
                encode_bpf::BPF_STB => {
                    blk.insts.push(Inst {
                        op: Opcode::StoreByte,
                        a: Value::VReg(mi.dst as u32),
                        b: Value::Imm(mi.off as i64 as u64),
                        c: Value::Imm(mi.imm as i64 as u64),
                        ..Inst::default()
                    });
                }
                encode_bpf::BPF_CALL if mi.src == encode_bpf::BPF_PSEUDO_CALL => {
                    let tgt = mi.target.ok_or_else(|| "bpf call without target".to_owned())?;
                    let callee_fm = starts.get(&tgt).ok_or_else(|| "unknown bpf callee".to_owned())?;
                    let callee_fn = m.function(&callee_fm.name).ok_or_else(|| "missing bpf callee".to_owned())?;
                    let mut args = SmallVec::new();
                    for i in 0..callee_fn.params.len() {
                        args.push(Value::VReg(1 + i as u32));
                    }
                    blk.insts.push(Inst::call(Value::VReg(0), &callee_fm.name, args));
                }
                encode_bpf::BPF_CALL if mi.src == 0 => {
                    // Kernel BPF helper call
                    let (hname, args): (&str, SmallVec<[Value; 4]>) = match mi.imm {
                        1 => ("bpf%lookup", smallvec::smallvec![Value::VReg(1), Value::VReg(2)]),
                        2 => ("bpf%update", smallvec::smallvec![Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4)]),
                        3 => ("bpf%delete", smallvec::smallvec![Value::VReg(1), Value::VReg(2)]),
                        5 => ("bpf%ktime", SmallVec::new()),
                        6 => ("bpf%tracePrintk$", smallvec::smallvec![Value::VReg(3), Value::VReg(4), Value::VReg(5)]),
                        7 => ("bpf%prandom", SmallVec::new()),
                        8 => ("bpf%cpu", SmallVec::new()),
                        14 => ("bpf%pidTgid", SmallVec::new()),
                        23 => ("bpf%redirect", smallvec::smallvec![Value::VReg(1), Value::VReg(2)]),
                        26 => ("bpf%packetLoad$", smallvec::smallvec![Value::VReg(1), Value::VReg(2)]),
                        130 => ("bpf%ringbuf", smallvec::smallvec![Value::VReg(1), Value::VReg(2), Value::VReg(4)]),
                        other => return Err(format!("unsupported bpf helper id {other}")),
                    };
                    blk.insts.push(Inst::call(Value::VReg(0), hname, args));
                }
                op if (op & 0x07) == 0x05 => {
                    let base = op & !encode_bpf::BPF_X;
                    let c = match base {
                        encode_bpf::BPF_JEQ => Cond::Eq,
                        encode_bpf::BPF_JNE => Cond::Ne,
                        encode_bpf::BPF_JSLT => Cond::Lt,
                        encode_bpf::BPF_JSLE => Cond::Le,
                        encode_bpf::BPF_JSGT => Cond::Gt,
                        encode_bpf::BPF_JSGE => Cond::Ge,
                        _ => return Err(format!("unsupported bpf jump {op:#x}")),
                    };
                    let tgt = mi.target.ok_or_else(|| "bpf jcc without target".to_owned())?;
                    let els = if first + offset_i + 1 < last
                        && insts[first + offset_i + 1].opcode == encode_bpf::BPF_JA
                    {
                        lift_label(insts[first + offset_i + 1].target.unwrap())
                    } else {
                        next_label.clone().ok_or_else(|| "bpf jcc falls off end".to_owned())?
                    };
                    term = Some(Term::if_branch(c, dst, rhs, lift_label(tgt), els));
                    break;
                }
                _ => return Err(format!("unsupported bpf opcode {op:#04x} at {:#x}", mi.at)),
            }
            offset_i += 1;
        }

        blk.term = match term {
            Some(t) => t,
            None => Term::branch(next_label.ok_or_else(|| "bpf block falls off end".to_owned())?),
        };
        lifted_blocks.push(blk);
    }

    if is_entry && hi_mir::uses_op(orig, Opcode::Argv) && !lifted_blocks.is_empty() {
        lifted_blocks[0].insts.insert(
            0,
            Inst::new(Opcode::Argv, Value::VReg(1), Value::None, Value::None),
        );
    }
    finalize_lifted(orig, is_entry, rf, lifted_blocks)
}

fn bpf_cond_of(op: u8) -> Option<Cond> {
    if (op & 0x07) != 0x05 {
        return None;
    }
    match op & !encode_bpf::BPF_X {
        encode_bpf::BPF_JEQ => Some(Cond::Eq),
        encode_bpf::BPF_JNE => Some(Cond::Ne),
        encode_bpf::BPF_JSLT => Some(Cond::Lt),
        encode_bpf::BPF_JSLE => Some(Cond::Le),
        encode_bpf::BPF_JSGT => Some(Cond::Gt),
        encode_bpf::BPF_JSGE => Some(Cond::Ge),
        _ => None,
    }
}

fn bpf_mov_src(mi: &DecodedBpf) -> Option<(Value, Value)> {
    match mi.opcode {
        encode_bpf::BPF_MOV => Some((Value::VReg(mi.dst as u32), Value::Imm(mi.imm as i64 as u64))),
        0xbf => Some((Value::VReg(mi.dst as u32), Value::VReg(mi.src as u32))),
        encode_bpf::BPF_LDDW if mi.src == 0 => {
            Some((Value::VReg(mi.dst as u32), Value::Imm(mi.imm64)))
        }
        encode_bpf::BPF_LDXDW if mi.src == encode_bpf::R10 => {
            let slot = (-8i32 - mi.off as i32) as u32;
            Some((Value::VReg(mi.dst as u32), Value::StackSlot(slot)))
        }
        _ => None,
    }
}

fn collapse_bpf_macros(
    insts: &[DecodedBpf],
    frame_bytes: usize,
    trap_off: Option<i16>,
) -> (HashMap<usize, (usize, Inst)>, HashSet<usize>) {
    let mut macros = HashMap::new();
    let mut internal = HashSet::new();

    // Collect all jump targets from outside so we never collapse across an external branch target.
    let mut targets_from: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, mi) in insts.iter().enumerate() {
        if !mi.is_call
            && let Some(t) = mi.target
        {
            targets_from.entry(t).or_default().push(idx);
        }
    }
    let only_targeted_by = |at: usize, allowed: &[usize]| -> bool {
        targets_from
            .get(&at)
            .is_none_or(|srcs| srcs.iter().all(|s| allowed.contains(s)))
    };

    let mut i = 0usize;
    while i < insts.len() {
        // 0. FrameLoad / FrameStore / BlockLoad / BlockStore bounds-checked macro:
        //   [opt mov r4, idx_r]; jgt r4, words-1 -> trap; lsh r4, 3; add r4, base/r10; ldxdw/stxdw/stdw [r4 + disp]
        {
            let mut k = i;
            let idx_val = if k < insts.len()
                && insts[k].opcode == (encode_bpf::BPF_MOV | encode_bpf::BPF_X)
                && insts[k].dst == encode_bpf::R4
            {
                let v = Value::VReg(insts[k].src as u32);
                k += 1;
                Some(v)
            } else {
                Some(Value::VReg(encode_bpf::R4 as u32))
            };
            if let Some(idx_v) = idx_val
                && k + 3 < insts.len()
                && insts[k].opcode == encode_bpf::BPF_JGT
                && insts[k].dst == encode_bpf::R4
                && insts[k].imm >= 0
                && insts[k + 1].opcode == encode_bpf::BPF_LSH
                && insts[k + 1].dst == encode_bpf::R4
                && insts[k + 1].imm == 3
                && insts[k + 2].opcode == (encode_bpf::BPF_ADD | encode_bpf::BPF_X)
                && insts[k + 2].dst == encode_bpf::R4
            {
                let words = (insts[k].imm as u64) + 1;
                let base_r = insts[k + 2].src;
                let mem_i = &insts[k + 3];
                let is_frame = base_r == encode_bpf::R10;
                let lifted_inst = match mem_i.opcode {
                    encode_bpf::BPF_LDXDW if mem_i.src == encode_bpf::R4 => Some(Inst {
                        op: if is_frame { Opcode::FrameLoad } else { Opcode::BlockLoad },
                        dst: Value::VReg(mem_i.dst as u32),
                        a: idx_v,
                        b: if is_frame {
                            Value::Imm((-mem_i.off as i64).max(frame_bytes as i64) as u64)
                        } else {
                            Value::VReg(base_r as u32)
                        },
                        c: Value::Imm(words),
                        ..Inst::default()
                    }),
                    encode_bpf::BPF_STXDW if mem_i.dst == encode_bpf::R4 => Some(Inst {
                        op: if is_frame { Opcode::FrameStore } else { Opcode::BlockStore },
                        a: idx_v,
                        b: if is_frame {
                            Value::Imm((-mem_i.off as i64).max(frame_bytes as i64) as u64)
                        } else {
                            Value::VReg(base_r as u32)
                        },
                        c: Value::VReg(mem_i.src as u32),
                        d: Value::Imm(words),
                        ..Inst::default()
                    }),
                    encode_bpf::BPF_STDW if mem_i.dst == encode_bpf::R4 => Some(Inst {
                        op: if is_frame { Opcode::FrameStore } else { Opcode::BlockStore },
                        a: idx_v,
                        b: if is_frame {
                            Value::Imm((-mem_i.off as i64).max(frame_bytes as i64) as u64)
                        } else {
                            Value::VReg(base_r as u32)
                        },
                        c: Value::Imm(mem_i.imm as i64 as u64),
                        d: Value::Imm(words),
                        ..Inst::default()
                    }),
                    _ => None,
                };
                if let Some(li) = lifted_inst {
                    let end_k = k + 4;
                    for j in i..end_k {
                        internal.insert(j);
                    }
                    macros.insert(i, (end_k, li));
                    i = end_k;
                    continue;
                }
            }
        }

        // 0b. Raising-subprogram post-call trap check:
        //   ldxdw r5, [r10 - trap]; [opt ldxdw r5, [r5 + 0]]; jne r5, 0 -> raise_exit
        if let Some(toff) = trap_off
            && insts[i].opcode == encode_bpf::BPF_LDXDW
            && insts[i].dst == encode_bpf::R5
            && insts[i].src == encode_bpf::R10
            && insts[i].off == toff
        {
            let mut k = i + 1;
            if k < insts.len()
                && insts[k].opcode == encode_bpf::BPF_LDXDW
                && insts[k].dst == encode_bpf::R5
                && insts[k].src == encode_bpf::R5
                && insts[k].off == 0
            {
                k += 1;
            }
            if k < insts.len()
                && insts[k].opcode == encode_bpf::BPF_JNE
                && insts[k].dst == encode_bpf::R5
                && insts[k].imm == 0
            {
                let end_k = k + 1;
                for j in i..end_k {
                    internal.insert(j);
                }
                macros.insert(
                    i,
                    (end_k, Inst::mov(Value::VReg(encode_bpf::R5 as u32), Value::VReg(encode_bpf::R5 as u32))),
                );
                i = end_k;
                continue;
            }
        }
        if let Some(c) = bpf_cond_of(insts[i].opcode)
            && !insts[i].is_call
            && let Some(tgt) = insts[i].target
        {
            let a = Value::VReg(insts[i].dst as u32);
            let b = if (insts[i].opcode & encode_bpf::BPF_X) != 0 {
                Value::VReg(insts[i].src as u32)
            } else {
                Value::Imm(insts[i].imm as i64 as u64)
            };

            // 4-instruction select/setcc diamond:
            //   [i]   jcc a, b -> [i+3]
            //   [i+1] mov dst, on_false
            //   [i+2] ja -> [i+4]
            //   [i+3] mov dst, on_true
            if i + 4 < insts.len()
                && tgt == insts[i + 3].at
                && insts[i + 2].opcode == encode_bpf::BPF_JA
                && insts[i + 2].target == Some(insts[i + 4].at)
                && only_targeted_by(insts[i + 1].at, &[])
                && only_targeted_by(insts[i + 2].at, &[])
                && only_targeted_by(insts[i + 3].at, &[i])
                && let Some((d1, on_false)) = bpf_mov_src(&insts[i + 1])
                && let Some((d2, on_true)) = bpf_mov_src(&insts[i + 3])
                && d1 == d2
            {
                let inst = Inst {
                    op: Opcode::Select,
                    cmp: c,
                    dst: d1,
                    a,
                    b,
                    c: on_true,
                    d: on_false,
                    ..Inst::default()
                };
                for k in i..i + 4 {
                    internal.insert(k);
                }
                macros.insert(i, (i + 4, inst));
                i += 4;
                continue;
            }

            // 2-instruction select (when on_true == dst):
            //   [i]   jcc a, b -> [i+2]
            //   [i+1] mov dst, on_false
            if i + 2 < insts.len()
                && tgt == insts[i + 2].at
                && only_targeted_by(insts[i + 1].at, &[])
                && let Some((dst, on_false)) = bpf_mov_src(&insts[i + 1])
            {
                let inst = Inst {
                    op: Opcode::Select,
                    cmp: c,
                    dst,
                    a,
                    b,
                    c: dst,
                    d: on_false,
                    ..Inst::default()
                };
                internal.insert(i);
                internal.insert(i + 1);
                macros.insert(i, (i + 2, inst));
                i += 2;
                continue;
            }
        }
        i += 1;
    }

    (macros, internal)
}

// ===========================================================================
// 5. WebAssembly Stack-Machine Lifter (`wasmparser::Parser`)
// ===========================================================================

/// Parsed WebAssembly module metadata extracted via `wasmparser`.
pub struct ParsedWasmModule {
    pub func_names: HashMap<u32, String>,
    pub imported_count: u32,
    pub bodies: Vec<Vec<u8>>,
}

pub fn parse_wasm_for_lifting(bytes: &[u8]) -> Result<ParsedWasmModule, String> {
    let mut func_names = HashMap::new();
    let mut imported_count = 0u32;
    let mut bodies = Vec::new();
    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload.map_err(|e| format!("wasm parse: {e}"))?;
        match payload {
            Payload::ImportSection(reader) => {
                for imp in reader.into_imports() {
                    let imp = imp.map_err(|e| format!("wasm import: {e}"))?;
                    if matches!(imp.ty, wasmparser::TypeRef::Func(_)) {
                        func_names.insert(imported_count, imp.name.to_owned());
                        imported_count += 1;
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let range = body.range();
                bodies.push(bytes[range.start..range.end].to_vec());
            }
            Payload::CustomSection(sec) if sec.name() == "name" => {
                let reader = wasmparser::NameSectionReader::new(wasmparser::BinaryReader::new(
                    sec.data(),
                    sec.data_offset(),
                ));
                for sub in reader {
                    if let Ok(wasmparser::Name::Function(map)) = sub {
                        for naming in map.into_iter().flatten() {
                            func_names.insert(naming.index, naming.name.to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(ParsedWasmModule {
        func_names,
        imported_count,
        bodies,
    })
}

/// Lifts a single WebAssembly function body from `wasmparser::FunctionBody` back
/// into an allocated `hi_mir::Function` for L2 value-graph verification.
pub fn lift_wasm_function(
    body_bytes: &[u8],
    orig: &Function,
    parsed: &ParsedWasmModule,
) -> Result<Function, String> {
    let reader = wasmparser::BinaryReader::new(body_bytes, 0);
    let body = wasmparser::FunctionBody::new(reader);
    let ops = body
        .get_operators_reader()
        .map_err(|e| format!("wasm operators: {e}"))?;

    let param_offset = orig.params.len() as u32;
    let mut max_reg: i64 = -1;
    for b in &orig.blocks {
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst {
                max_reg = max_reg.max(id as i64);
            }
            hi_mir::for_each_use(inst, |v| {
                if let Value::VReg(id) = v {
                    max_reg = max_reg.max(id as i64);
                }
            });
        }
        hi_mir::for_each_term_use(&b.term, |v| {
            if let Value::VReg(id) = v {
                max_reg = max_reg.max(id as i64);
            }
        });
    }
    let slot_base = param_offset + (max_reg + 1) as u32;

    let local_to_val = |idx: u32| -> Result<Value, String> {
        if idx < param_offset {
            Ok(Value::VReg(LIFT_TEMP0 + 100_000 + idx))
        } else if idx < slot_base {
            Ok(Value::VReg(idx - param_offset))
        } else {
            Ok(Value::StackSlot((idx - slot_base) * 8))
        }
    };

    #[derive(Clone)]
    enum StackItem {
        Val(Value),
        Cond(Cond, Value, Value),
    }

    let mut temp = LIFT_TEMP0;
    let mut fresh = || -> Value {
        let v = Value::VReg(temp);
        temp += 1;
        v
    };

    let mut blocks: Vec<Block> = Vec::new();
    let mut cur = Block::new("w0");
    for i in 0..orig.params.len() {
        cur.insts.push(Inst {
            op: Opcode::LoadParam,
            dst: Value::VReg(LIFT_TEMP0 + 100_000 + i as u32),
            b: Value::Imm(i as u64),
            ..Inst::default()
        });
    }
    let mut next_lbl = 1usize;
    let mut new_lbl = || -> String {
        let s = format!("w{next_lbl}");
        next_lbl += 1;
        s
    };

    #[derive(Clone)]
    enum CtrlFrame {
        Block { after: String },
        Loop { head: String },
        If { else_lbl: String, after: String, in_else: bool },
    }
    let mut frames: Vec<CtrlFrame> = Vec::new();
    let mut stack: Vec<StackItem> = Vec::new();
    let mut dead = false;

    let pop_val = |stack: &mut Vec<StackItem>| -> Result<Value, String> {
        match stack.pop() {
            Some(StackItem::Val(v)) => Ok(v),
            _ => Err("wasm stack underflow or non-value".to_owned()),
        }
    };
    let pop_cond = |stack: &mut Vec<StackItem>| -> Result<(Cond, Value, Value), String> {
        match stack.pop() {
            Some(StackItem::Cond(c, a, b)) => Ok((c, a, b)),
            Some(StackItem::Val(v)) => Ok((Cond::NZ, v, Value::None)),
            None => Err("wasm stack underflow for cond".to_owned()),
        }
    };

    let target_label = |frames: &[CtrlFrame], depth: u32| -> Result<String, String> {
        let idx = frames
            .len()
            .checked_sub(1 + depth as usize)
            .ok_or_else(|| "wasm br depth out of range".to_owned())?;
        Ok(match &frames[idx] {
            CtrlFrame::Block { after } | CtrlFrame::If { after, .. } => after.clone(),
            CtrlFrame::Loop { head } => head.clone(),
        })
    };

    let ops_vec: Vec<Operator<'_>> = ops
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("wasm op decode: {e}"))?;

    let mut op_idx = 0usize;
    while op_idx < ops_vec.len() {
        let op = &ops_vec[op_idx];
        if dead {
            match op {
                Operator::Block { .. } => {
                    let after = new_lbl();
                    frames.push(CtrlFrame::Block { after });
                }
                Operator::Loop { .. } => {
                    let head = new_lbl();
                    frames.push(CtrlFrame::Loop { head });
                }
                Operator::If { .. } => {
                    let else_lbl = new_lbl();
                    let after = new_lbl();
                    frames.push(CtrlFrame::If {
                        else_lbl,
                        after,
                        in_else: false,
                    });
                }
                Operator::Else => {
                    if let Some(CtrlFrame::If {
                        else_lbl, in_else, ..
                    }) = frames.last_mut()
                    {
                        *in_else = true;
                        cur = Block::new(else_lbl.clone());
                        dead = false;
                        stack.clear();
                    }
                }
                Operator::End => {
                    let Some(f) = frames.pop() else {
                        break;
                    };
                    match f {
                        CtrlFrame::Block { after } | CtrlFrame::If { after, .. } => {
                            cur = Block::new(after);
                            dead = false;
                            stack.clear();
                        }
                        CtrlFrame::Loop { .. } => {}
                    }
                }
                _ => {}
            }
            op_idx += 1;
            continue;
        }

        // Recognize WASI `Opcode::Argv` macro (`encode_wasm::emit_argv`)
        if let Some((consumed, dst_local)) = match_wasm_argv(&ops_vec[op_idx..], parsed) {
            let dst = local_to_val(dst_local)?;
            cur.insts.push(Inst::new(Opcode::Argv, dst, Value::None, Value::None));
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::Alloc` (`memory.grow` arena bump macro):
        //   global.get 1; global.get 0; i64.sub; i64.const 3; i64.shr_u; <words>; i64.lt_u;
        //   if ... end;
        //   global.get 0; global.get 0; <words>; i64.const 3; i64.shl; i64.add; global.set 0; local.set dst
        if let Some((consumed, words_val, dst_local)) =
            match_wasm_alloc(&ops_vec[op_idx..], &local_to_val)
        {
            let dst = match dst_local {
                Some(idx) => local_to_val(idx)?,
                None => Value::None,
            };
            cur.insts.push(Inst::new(Opcode::Alloc, dst, words_val, Value::None));
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::HeapReset` in wasi-threads (`resetShared`):
        //   <mark>; global.get base_global; i64.ge_u; if; <mark>; global.set 0; end
        if let Some((consumed, mark_val)) =
            match_wasm_reset_shared(&ops_vec[op_idx..], &local_to_val)
        {
            cur.insts.push(Inst::new(Opcode::HeapReset, Value::None, mark_val, Value::None));
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::Vector` SIMD128 loop macro
        if let Some((consumed, vec_inst)) = match_wasm_vector(&ops_vec[op_idx..], orig) {
            cur.insts.push(vec_inst);
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::Join` in wasi-threads (`block; loop; ... memory.atomic.wait64 ... end; end; <load task+8>; local.set dst`)
        if let Some((consumed, join_inst)) = match_wasm_join(&ops_vec[op_idx..], orig) {
            cur.insts.push(join_inst);
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::Spawn` in wasi-threads (`... call thread-spawn ... end`)
        if let Some((consumed, spawn_inst)) = match_wasm_spawn(&ops_vec[op_idx..], orig, parsed) {
            cur.insts.push(spawn_inst);
            op_idx += consumed;
            continue;
        }

        // Recognize `Opcode::Sys` (WASI syscall marshaling sequence)
        if let Some((consumed, sys_inst)) = match_wasm_sys(&ops_vec[op_idx..], orig, parsed) {
            cur.insts.push(sys_inst);
            op_idx += consumed;
            continue;
        }

        op_idx += 1;
        match op.clone() {
            Operator::Nop => {}
            Operator::Unreachable => {
                cur.term = Term::exit(Value::Imm(70));
                blocks.push(cur);
                cur = Block::new(new_lbl());
                dead = true;
            }
            Operator::Block { .. } => {
                let after = new_lbl();
                frames.push(CtrlFrame::Block { after });
            }
            Operator::Loop { .. } => {
                let head = new_lbl();
                cur.term = Term::branch(head.clone());
                blocks.push(cur);
                cur = Block::new(head.clone());
                frames.push(CtrlFrame::Loop { head });
            }
            Operator::If { .. } => {
                let (c, a, b) = pop_cond(&mut stack)?;
                let then_lbl = new_lbl();
                let else_lbl = new_lbl();
                let after = new_lbl();
                cur.term = Term::if_branch(c, a, b, then_lbl.clone(), else_lbl.clone());
                blocks.push(cur);
                cur = Block::new(then_lbl);
                frames.push(CtrlFrame::If {
                    else_lbl,
                    after,
                    in_else: false,
                });
            }
            Operator::Else => {
                let Some(CtrlFrame::If {
                    else_lbl,
                    after,
                    in_else,
                }) = frames.last_mut()
                else {
                    return Err("unexpected wasm else".to_owned());
                };
                cur.term = Term::branch(after.clone());
                blocks.push(cur);
                *in_else = true;
                cur = Block::new(else_lbl.clone());
            }
            Operator::End => {
                let Some(f) = frames.pop() else {
                    break;
                };
                match f {
                    CtrlFrame::Block { after } => {
                        cur.term = Term::branch(after.clone());
                        blocks.push(cur);
                        cur = Block::new(after);
                    }
                    CtrlFrame::If {
                        else_lbl,
                        after,
                        in_else,
                    } => {
                        cur.term = Term::branch(after.clone());
                        blocks.push(cur);
                        if !in_else {
                            let mut eb = Block::new(else_lbl);
                            eb.term = Term::branch(after.clone());
                            blocks.push(eb);
                        }
                        cur = Block::new(after);
                    }
                    CtrlFrame::Loop { .. } => {}
                }
            }
            Operator::Br { relative_depth } => {
                let tgt = target_label(&frames, relative_depth)?;
                cur.term = Term::branch(tgt);
                blocks.push(cur);
                cur = Block::new(new_lbl());
                dead = true;
            }
            Operator::BrIf { relative_depth } => {
                let (c, a, b) = pop_cond(&mut stack)?;
                let tgt = target_label(&frames, relative_depth)?;
                let cont = new_lbl();
                cur.term = Term::if_branch(c, a, b, tgt, cont.clone());
                blocks.push(cur);
                cur = Block::new(cont);
            }
            Operator::Return => {
                let v = pop_val(&mut stack)?;
                cur.term = Term::ret(v);
                blocks.push(cur);
                cur = Block::new(new_lbl());
                dead = true;
            }
            Operator::I64Const { value } => stack.push(StackItem::Val(Value::Imm(value as u64))),
            Operator::LocalGet { local_index } => {
                let v = local_to_val(local_index)?;
                let t = fresh();
                cur.insts.push(Inst::mov(t, v));
                stack.push(StackItem::Val(t));
            }
            Operator::LocalSet { local_index } => {
                let v = pop_val(&mut stack)?;
                let dst = local_to_val(local_index)?;
                cur.insts.push(Inst::mov(dst, v));
            }
            Operator::I64Add
            | Operator::I64Sub
            | Operator::I64Mul
            | Operator::I64DivS
            | Operator::I64RemS
            | Operator::I64And
            | Operator::I64Or
            | Operator::I64Xor
            | Operator::I64Shl
            | Operator::I64ShrS => {
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                let mop = match op {
                    Operator::I64Add => Opcode::Add,
                    Operator::I64Sub => Opcode::Sub,
                    Operator::I64Mul => Opcode::Mul,
                    Operator::I64DivS => Opcode::Div,
                    Operator::I64RemS => Opcode::Mod,
                    Operator::I64And => Opcode::And,
                    Operator::I64Or => Opcode::Or,
                    Operator::I64Xor => Opcode::Xor,
                    Operator::I64Shl => Opcode::Shl,
                    _ => Opcode::Sar,
                };
                let t = fresh();
                cur.insts.push(Inst::new(mop, t, a, b));
                stack.push(StackItem::Val(t));
            }
            Operator::I64Clz | Operator::I64Ctz | Operator::I64Popcnt => {
                let a = pop_val(&mut stack)?;
                let mop = match op {
                    Operator::I64Clz => Opcode::Clz,
                    Operator::I64Ctz => Opcode::Ctz,
                    _ => Opcode::Popcnt,
                };
                let t = fresh();
                cur.insts.push(Inst::new(mop, t, a, Value::None));
                stack.push(StackItem::Val(t));
            }
            Operator::F64Const { value } => {
                stack.push(StackItem::Val(Value::Imm(value.bits())));
            }
            Operator::F64ReinterpretI64 | Operator::I64ReinterpretF64 => {
                // HILANG MIR stores IEEE-754 binary64 bits directly in 64-bit words.
            }
            Operator::F64Add | Operator::F64Sub | Operator::F64Mul | Operator::F64Div => {
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                let mop = match op {
                    Operator::F64Add => Opcode::FAdd,
                    Operator::F64Sub => Opcode::FSub,
                    Operator::F64Mul => Opcode::FMul,
                    _ => Opcode::FDiv,
                };
                let t = fresh();
                cur.insts.push(Inst::new(mop, t, a, b));
                stack.push(StackItem::Val(t));
            }
            Operator::F64Sqrt | Operator::F64ConvertI64S | Operator::I64TruncSatF64S => {
                let a = pop_val(&mut stack)?;
                let mop = match op {
                    Operator::F64Sqrt => Opcode::FSqrt,
                    Operator::F64ConvertI64S => Opcode::IntToFloat,
                    _ => Opcode::FloatToInt,
                };
                let t = fresh();
                cur.insts.push(Inst::new(mop, t, a, Value::None));
                stack.push(StackItem::Val(t));
            }
            Operator::F64Eq | Operator::F64Ne | Operator::F64Lt | Operator::F64Le => {
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                let mop = match op {
                    Operator::F64Eq => Opcode::FEq,
                    Operator::F64Ne => Opcode::FNe,
                    Operator::F64Lt => Opcode::FLt,
                    _ => Opcode::FLe,
                };
                let t = fresh();
                cur.insts.push(Inst::new(mop, t, a, b));
                stack.push(StackItem::Cond(Cond::NZ, t, Value::None));
            }
            Operator::I64Eqz => {
                let a = pop_val(&mut stack)?;
                stack.push(StackItem::Cond(Cond::Eq, a, Value::Imm(0)));
            }
            Operator::I32Eqz => {
                let (c, a, b) = pop_cond(&mut stack)?;
                let inv = c.inverse().ok_or_else(|| "cannot invert cond".to_owned())?;
                stack.push(StackItem::Cond(inv, a, b));
            }
            Operator::I64Eq
            | Operator::I64Ne
            | Operator::I64LtS
            | Operator::I64GtS
            | Operator::I64LeS
            | Operator::I64GeS => {
                let b = pop_val(&mut stack)?;
                let a = pop_val(&mut stack)?;
                let c = match op {
                    Operator::I64Eq => Cond::Eq,
                    Operator::I64Ne => Cond::Ne,
                    Operator::I64LtS => Cond::Lt,
                    Operator::I64GtS => Cond::Gt,
                    Operator::I64LeS => Cond::Le,
                    _ => Cond::Ge,
                };
                stack.push(StackItem::Cond(c, a, b));
            }
            Operator::I64ExtendI32U => {
                let (c, a, b) = pop_cond(&mut stack)?;
                let t = fresh();
                if let Some(sop) = c.to_set_op() {
                    cur.insts.push(Inst::new(sop, t, a, b));
                } else {
                    cur.insts.push(Inst {
                        op: Opcode::Select,
                        cmp: c,
                        dst: t,
                        a,
                        b,
                        c: Value::Imm(1),
                        d: Value::Imm(0),
                        ..Inst::default()
                    });
                }
                stack.push(StackItem::Val(t));
            }
            Operator::Select => {
                let (c, a, b) = pop_cond(&mut stack)?;
                let d = pop_val(&mut stack)?;
                let cv = pop_val(&mut stack)?;
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::Select,
                    cmp: c,
                    dst: t,
                    a,
                    b,
                    c: cv,
                    d,
                    ..Inst::default()
                });
                stack.push(StackItem::Val(t));
            }
            Operator::I32WrapI64 => {
                // Keep wrapped i64 value on stack for proc_exit or wasm32 address
            }
            Operator::I64Load { memarg } => {
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                let t = fresh();
                cur.insts.push(Inst::new(Opcode::Load, t, base, idx));
                stack.push(StackItem::Val(t));
            }
            Operator::I64Store { memarg } => {
                let val = pop_val(&mut stack)?;
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                cur.insts.push(Inst {
                    op: Opcode::Store,
                    a: base,
                    b: idx,
                    c: val,
                    ..Inst::default()
                });
            }
            Operator::I64Load8U { memarg } => {
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_byte_addr(&mut cur.insts, addr, memarg.offset);
                let t = fresh();
                cur.insts.push(Inst::new(Opcode::LoadByte, t, base, idx));
                stack.push(StackItem::Val(t));
            }
            Operator::I64Store8 { memarg } => {
                let val = pop_val(&mut stack)?;
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_byte_addr(&mut cur.insts, addr, memarg.offset);
                cur.insts.push(Inst {
                    op: Opcode::StoreByte,
                    a: base,
                    b: idx,
                    c: val,
                    ..Inst::default()
                });
            }
            Operator::GlobalGet { global_index: 0 } => {
                let t = fresh();
                cur.insts.push(Inst::new(Opcode::HeapMark, t, Value::None, Value::None));
                stack.push(StackItem::Val(t));
            }
            Operator::GlobalSet { global_index: 0 } => {
                let v = pop_val(&mut stack)?;
                cur.insts.push(Inst::new(Opcode::HeapReset, Value::None, v, Value::None));
            }
            Operator::GlobalGet { global_index: 2 } => {
                let t = fresh();
                cur.insts.push(Inst::new(Opcode::ProfileBase, t, Value::None, Value::None));
                stack.push(StackItem::Val(t));
            }
            Operator::AtomicFence => {
                cur.insts.push(Inst {
                    op: Opcode::Fence,
                    ..Inst::default()
                });
            }
            Operator::I64AtomicLoad { memarg } => {
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: t,
                    target: hi_mir::ATOMIC_GET.to_owned(),
                    args: smallvec::smallvec![base, idx],
                    ..Inst::default()
                });
                stack.push(StackItem::Val(t));
            }
            Operator::I64AtomicStore { memarg } => {
                let val = pop_val(&mut stack)?;
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                cur.insts.push(Inst {
                    op: Opcode::Atomic,
                    target: hi_mir::ATOMIC_SET.to_owned(),
                    args: smallvec::smallvec![base, idx, val],
                    ..Inst::default()
                });
            }
            Operator::I64AtomicRmwAdd { memarg } => {
                let delta = pop_val(&mut stack)?;
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: t,
                    target: hi_mir::ATOMIC_ADD.to_owned(),
                    args: smallvec::smallvec![base, idx, delta],
                    ..Inst::default()
                });
                stack.push(StackItem::Val(t));
            }
            Operator::I64AtomicRmwCmpxchg { memarg } => {
                let nv = pop_val(&mut stack)?;
                let exp = pop_val(&mut stack)?;
                let addr = pop_val(&mut stack)?;
                let (base, idx) = extract_wasm_word_addr(&mut cur.insts, addr, memarg.offset);
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::Atomic,
                    dst: t,
                    target: hi_mir::ATOMIC_CAS.to_owned(),
                    args: smallvec::smallvec![base, idx, exp, nv],
                    ..Inst::default()
                });
                stack.push(StackItem::Val(t));
            }
            Operator::CallIndirect { .. } => {
                let callee = pop_val(&mut stack)?;
                let sig_inst = orig
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .find(|i| i.op == Opcode::CallIndirect)
                    .ok_or_else(|| "wasm call_indirect without orig signature".to_owned())?;
                let arity = sig_inst.args.len();
                let mut args = SmallVec::with_capacity(arity);
                for _ in 0..arity {
                    args.push(pop_val(&mut stack)?);
                }
                args.reverse();
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::CallIndirect,
                    dst: t,
                    a: callee,
                    target: sig_inst.target.clone(),
                    args,
                    scope: NON_TAIL_CALL_SCOPE,
                    ..Inst::default()
                });
                stack.push(StackItem::Val(t));
            }
            Operator::ReturnCallIndirect { .. } => {
                let callee = pop_val(&mut stack)?;
                let sig_inst = orig
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .find(|i| i.op == Opcode::CallIndirect)
                    .ok_or_else(|| "wasm return_call_indirect without orig signature".to_owned())?;
                let arity = sig_inst.args.len();
                let mut args = SmallVec::with_capacity(arity);
                for _ in 0..arity {
                    args.push(pop_val(&mut stack)?);
                }
                args.reverse();
                let t = fresh();
                cur.insts.push(Inst {
                    op: Opcode::CallIndirect,
                    dst: t,
                    a: callee,
                    target: sig_inst.target.clone(),
                    args,
                    scope: TAIL_JUMP_SCOPE,
                    ..Inst::default()
                });
                cur.term = Term::ret(t);
                blocks.push(cur);
                cur = Block::new(new_lbl());
                dead = true;
            }
            Operator::Call { function_index } => {
                if function_index == 0 {
                    // proc_exit(code)
                    let code = pop_val(&mut stack)?;
                    cur.term = Term::exit(code);
                    blocks.push(cur);
                    cur = Block::new(new_lbl());
                    dead = true;
                } else {
                    let Some(name) = parsed.func_names.get(&function_index) else {
                        return Err(format!("unknown wasm call index {function_index}"));
                    };
                    let arity = orig
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .find(|i| i.op == Opcode::Call && i.target == *name)
                        .map(|i| i.args.len())
                        .ok_or_else(|| format!("unknown arity for wasm callee {name:?}"))?;
                    let mut args = SmallVec::with_capacity(arity);
                    for _ in 0..arity {
                        args.push(pop_val(&mut stack)?);
                    }
                    args.reverse();
                    let t = fresh();
                    let mut ci = Inst::call(t, name, args);
                    ci.scope = NON_TAIL_CALL_SCOPE;
                    cur.insts.push(ci);
                    stack.push(StackItem::Val(t));
                }
            }
            Operator::ReturnCall { function_index } => {
                let Some(name) = parsed.func_names.get(&function_index) else {
                    return Err(format!("unknown wasm return_call index {function_index}"));
                };
                let arity = orig
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .find(|i| i.op == Opcode::Call && i.target == *name)
                    .map(|i| i.args.len())
                    .ok_or_else(|| format!("unknown arity for wasm tail callee {name:?}"))?;
                let mut args = SmallVec::with_capacity(arity);
                for _ in 0..arity {
                    args.push(pop_val(&mut stack)?);
                }
                args.reverse();
                let t = fresh();
                let mut ci = Inst::call(t, name, args);
                ci.scope = TAIL_JUMP_SCOPE;
                cur.insts.push(ci);
                cur.term = Term::ret(t);
                blocks.push(cur);
                cur = Block::new(new_lbl());
                dead = true;
            }
            Operator::Drop => {
                stack.pop();
            }
            other => return Err(format!("wasm operator {other:?} kept at level-1")),
        }
    }

    if blocks.is_empty() {
        return Err("empty lifted wasm function".to_owned());
    }

    // Prune unreachable empty tail blocks.
    let mut index = HashMap::with_capacity(blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        index.insert(b.label.clone(), i);
    }
    let mut reached = vec![false; blocks.len()];
    let mut work = vec![0usize];
    reached[0] = true;
    while let Some(u) = work.pop() {
        for s in blocks[u].term.successors() {
            if let Some(&v) = index.get(s)
                && !reached[v]
            {
                reached[v] = true;
                work.push(v);
            }
        }
    }
    let compact: Vec<Block> = blocks
        .into_iter()
        .enumerate()
        .filter(|(i, _)| reached[*i])
        .map(|(_, b)| b)
        .collect();

    Ok(Function {
        name: orig.name.clone(),
        params: orig.params.clone(),
        result: orig.result,
        blocks: compact,
        ..Function::default()
    })
}

fn match_wasm_scratch(ops: &[Operator<'_>]) -> Option<usize> {
    if matches!(ops.first(), Some(Operator::I32Const { .. })) {
        return Some(1);
    }
    if ops.len() >= 2
        && matches!(ops[0], Operator::GlobalGet { global_index: 0 })
        && matches!(ops[1], Operator::I32WrapI64)
    {
        return Some(2);
    }
    None
}

/// Matches `encode_wasm::emit_argv` (both wasm32 and wasm64, with full `args_get`
/// and pointer-widening/rebasing loop) and returns `(consumed_ops, dst_local)`.
fn match_wasm_argv(ops: &[Operator<'_>], parsed: &ParsedWasmModule) -> Option<(usize, u32)> {
    let mut k = 0usize;
    // Prefix: scratch; scratch; i32.const 4; i32.add; call args_sizes_get; drop;
    //   scratch; i32.load off=0; local.set argc; scratch; i32.load off=4; local.set size
    k += match_wasm_scratch(ops.get(k..)?)?;
    k += match_wasm_scratch(ops.get(k..)?)?;
    if !matches!(ops.get(k), Some(Operator::I32Const { value: 4 })) {
        return None;
    }
    k += 1;
    if !matches!(ops.get(k), Some(Operator::I32Add)) {
        return None;
    }
    k += 1;
    let Operator::Call { function_index } = ops.get(k)? else {
        return None;
    };
    if parsed.func_names.get(function_index).map(String::as_str) != Some("args_sizes_get") {
        return None;
    }
    k += 1;
    if !matches!(ops.get(k), Some(Operator::Drop)) {
        return None;
    }
    k += 1;
    k += match_wasm_scratch(ops.get(k..)?)?;
    if !matches!(ops.get(k), Some(Operator::I32Load { memarg }) if memarg.offset == 0) {
        return None;
    }
    k += 1;
    let Operator::LocalSet { local_index: argc } = *ops.get(k)? else {
        return None;
    };
    k += 1;
    k += match_wasm_scratch(ops.get(k..)?)?;
    if !matches!(ops.get(k), Some(Operator::I32Load { memarg }) if memarg.offset == 4) {
        return None;
    }
    k += 1;
    if !matches!(ops.get(k), Some(Operator::LocalSet { .. })) {
        return None;
    }
    k += 1;

    // Scan forward at depth 0 until we see `call args_get` and then the final
    // `local.get dst; [i32.wrap_i64]; local.get argc; i64.extend_i32_u; i64.store off=0`.
    let mut depth = 0i32;
    let mut saw_args_get = false;
    while k < ops.len() {
        match &ops[k] {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => depth += 1,
            Operator::End => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            Operator::Call { function_index }
                if parsed.func_names.get(function_index).map(String::as_str) == Some("args_get") =>
            {
                saw_args_get = true;
            }
            Operator::LocalGet { local_index: dst } if depth == 0 && saw_args_get => {
                let mut m = k + 1;
                if matches!(ops.get(m), Some(Operator::I32WrapI64)) {
                    m += 1;
                }
                if matches!(ops.get(m), Some(Operator::LocalGet { local_index }) if *local_index == argc)
                    && matches!(ops.get(m + 1), Some(Operator::I64ExtendI32U))
                    && matches!(ops.get(m + 2), Some(Operator::I64Store { memarg }) if memarg.offset == 0 && memarg.memory == 0)
                {
                    return Some((m + 3, *dst));
                }
            }
            _ => {}
        }
        k += 1;
    }
    None
}

fn wasm_push_val(op: &Operator<'_>, local_to_val: &dyn Fn(u32) -> Result<Value, String>) -> Option<Value> {
    match *op {
        Operator::I64Const { value } => Some(Value::Imm(value as u64)),
        Operator::LocalGet { local_index } => local_to_val(local_index).ok(),
        _ => None,
    }
}

/// Matches `encode_wasm::emit_alloc` / `emit_alloc_shared` (`memory.grow` arena bump).
fn match_wasm_alloc(
    ops: &[Operator<'_>],
    local_to_val: &dyn Fn(u32) -> Result<Value, String>,
) -> Option<(usize, Value, Option<u32>)> {
    // Header: global.get 1; global.get 0; i64.sub; i64.const 3; i64.shr_u; <words>; i64.lt_u; if
    if ops.len() < 16 {
        return None;
    }
    if !matches!(ops[0], Operator::GlobalGet { global_index: 1 })
        || !matches!(ops[1], Operator::GlobalGet { global_index: 0 })
        || !matches!(ops[2], Operator::I64Sub)
        || !matches!(ops[3], Operator::I64Const { value: 3 })
        || !matches!(ops[4], Operator::I64ShrU)
    {
        return None;
    }
    let words = wasm_push_val(&ops[5], local_to_val)?;
    if !matches!(ops[6], Operator::I64LtU) || !matches!(ops[7], Operator::If { .. }) {
        return None;
    }
    // Skip matching `if ... end` (which contains `memory.grow`)
    let mut k = 8usize;
    let mut depth = 1i32;
    let mut saw_grow = false;
    while k < ops.len() && depth > 0 {
        match ops[k] {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => depth += 1,
            Operator::End => depth -= 1,
            Operator::MemoryGrow { .. } => saw_grow = true,
            _ => {}
        }
        k += 1;
    }
    if depth != 0 || !saw_grow {
        return None;
    }
    // Footer: global.get 0; global.get 0; <words>; i64.const 3; i64.shl; i64.add; global.set 0; (local.set dst | drop)
    if k + 7 >= ops.len()
        || !matches!(ops[k], Operator::GlobalGet { global_index: 0 })
        || !matches!(ops[k + 1], Operator::GlobalGet { global_index: 0 })
        || wasm_push_val(&ops[k + 2], local_to_val) != Some(words)
        || !matches!(ops[k + 3], Operator::I64Const { value: 3 })
        || !matches!(ops[k + 4], Operator::I64Shl)
        || !matches!(ops[k + 5], Operator::I64Add)
        || !matches!(ops[k + 6], Operator::GlobalSet { global_index: 0 })
    {
        return None;
    }
    let dst = match ops[k + 7] {
        Operator::LocalSet { local_index } => Some(local_index),
        Operator::Drop => None,
        _ => return None,
    };
    Some((k + 8, words, dst))
}

/// Matches `resetShared`: `<mark>; global.get base_global; i64.ge_u; if; <mark>; global.set 0; end`
fn match_wasm_reset_shared(
    ops: &[Operator<'_>],
    local_to_val: &dyn Fn(u32) -> Result<Value, String>,
) -> Option<(usize, Value)> {
    if ops.len() < 7 {
        return None;
    }
    let mark = wasm_push_val(&ops[0], local_to_val)?;
    if matches!(ops[1], Operator::GlobalGet { global_index } if global_index >= 2)
        && matches!(ops[2], Operator::I64GeU)
        && matches!(ops[3], Operator::If { .. })
        && wasm_push_val(&ops[4], local_to_val) == Some(mark)
        && matches!(ops[5], Operator::GlobalSet { global_index: 0 })
        && matches!(ops[6], Operator::End)
    {
        return Some((7, mark));
    }
    None
}

/// Matches SIMD128 `Opcode::Vector` loop emitted by `encode_wasm::emit_vector`.
fn match_wasm_vector(ops: &[Operator<'_>], orig: &Function) -> Option<(usize, Inst)> {
    let vec_inst = orig
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.op == Opcode::Vector)?;
    // Vector loops start with either `v128.const` (reduction), `<init>; i64x2.splat` (fold),
    // or `<count>; i64.const 3; i64.shl; local.set scratch; block` (map/fill/copy).
    let starts_vector = matches!(ops.first(), Some(Operator::V128Const { .. }))
        || (ops.len() >= 2 && matches!(ops[1], Operator::I64x2Splat))
        || (ops.len() >= 5
            && matches!(ops[1], Operator::I64Const { value: 3 })
            && matches!(ops[2], Operator::I64Shl)
            && matches!(ops[3], Operator::LocalSet { .. })
            && matches!(ops[4], Operator::Block { .. }));
    if !starts_vector {
        return None;
    }
    // Scan through the matching `block ... loop ... end ... end` verifying SIMD ops appear inside.
    let mut k = 0usize;
    while k < ops.len() && !matches!(ops[k], Operator::Block { .. }) {
        k += 1;
        if k > 8 {
            return None;
        }
    }
    if k >= ops.len() {
        return None;
    }
    let mut depth = 0i32;
    let mut saw_simd = false;
    while k < ops.len() {
        match &ops[k] {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => depth += 1,
            Operator::End => {
                depth -= 1;
                if depth == 0 {
                    k += 1;
                    break;
                }
            }
            Operator::V128Load { .. }
            | Operator::V128Store { .. }
            | Operator::I64x2Add
            | Operator::I64x2Splat
            | Operator::F64x2Add
            | Operator::F64x2Mul => saw_simd = true,
            _ => {}
        }
        k += 1;
    }
    if !saw_simd || depth != 0 {
        return None;
    }
    // Optional reduction/fold epilogue: extract_lane(0..1) + combine + local.set dst
    if !vec_inst.dst.is_none() {
        while k < ops.len() {
            if matches!(ops[k], Operator::LocalSet { .. } | Operator::Drop) {
                k += 1;
                break;
            }
            if !matches!(
                ops[k],
                Operator::LocalGet { .. }
                    | Operator::I64x2ExtractLane { .. }
                    | Operator::I64Add
                    | Operator::I64And
                    | Operator::I64Or
                    | Operator::I64Xor
            ) {
                return None;
            }
            k += 1;
        }
    }
    Some((k, vec_inst.clone()))
}

/// Matches `wasi-threads` `Opcode::Join` wait loop + result load.
fn match_wasm_join(ops: &[Operator<'_>], orig: &Function) -> Option<(usize, Inst)> {
    let join_inst = orig
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.op == Opcode::Join)?;
    if ops.len() < 12
        || !matches!(ops[0], Operator::Block { .. })
        || !matches!(ops[1], Operator::Loop { .. })
    {
        return None;
    }
    let mut k = 0usize;
    let mut depth = 0i32;
    let mut saw_wait = false;
    while k < ops.len() {
        match ops[k] {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => depth += 1,
            Operator::End => {
                depth -= 1;
                if depth == 0 {
                    k += 1;
                    break;
                }
            }
            Operator::MemoryAtomicWait64 { .. } => saw_wait = true,
            _ => {}
        }
        k += 1;
    }
    if !saw_wait || depth != 0 {
        return None;
    }
    // Followed by loading task[1] into dst: `<addr(task, 1)>; i64.load; (local.set | drop)`
    while k < ops.len() {
        if matches!(ops[k], Operator::LocalSet { .. } | Operator::Drop) {
            return Some((k + 1, join_inst.clone()));
        }
        if k > 40 {
            return None;
        }
        k += 1;
    }
    None
}

/// Matches `wasi-threads` `Opcode::Spawn` (`i64.store mark; ... call thread-spawn; ... end`).
fn match_wasm_spawn(
    ops: &[Operator<'_>],
    orig: &Function,
    parsed: &ParsedWasmModule,
) -> Option<(usize, Inst)> {
    let spawn_inst = orig
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.op == Opcode::Spawn)?;
    // Look for `call thread-spawn` within the next 16 operators.
    let call_pos = ops.iter().take(20).position(|op| {
        matches!(op, Operator::Call { function_index } if parsed.func_names.get(function_index).map(String::as_str) == Some("thread-spawn"))
    })?;
    // Ensure we started with the `i64.store` of the running mark (not random preceding ops).
    if call_pos < 6
        || !ops[..call_pos]
            .iter()
            .any(|o| matches!(o, Operator::I64Store { .. }))
    {
        return None;
    }
    // Expect `i32.const 0; i32.lt_s; if; i32.const 71; call 0; unreachable; end`
    let end_pos = call_pos + 8;
    if end_pos <= ops.len()
        && matches!(ops[call_pos + 1], Operator::I32Const { value: 0 })
        && matches!(ops[call_pos + 2], Operator::I32LtS)
        && matches!(ops[call_pos + 3], Operator::If { .. })
        && matches!(ops[call_pos + 7], Operator::End)
    {
        return Some((end_pos, spawn_inst.clone()));
    }
    None
}

/// Matches WASI `Opcode::Sys` sequences emitted by `encode_wasm::emit_sys`.
fn match_wasm_sys(
    ops: &[Operator<'_>],
    orig: &Function,
    parsed: &ParsedWasmModule,
) -> Option<(usize, Inst)> {
    let sys_insts: Vec<&Inst> = orig
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.op == Opcode::Sys)
        .collect();
    if sys_insts.is_empty() {
        return None;
    }
    // Check futex_wait / futex_wake (`memory.atomic.wait64` / `memory.atomic.notify`)
    for si in &sys_insts {
        if si.target == "futex_wait"
            && let Some(pos) = ops
                .iter()
                .take(8)
                .position(|o| matches!(o, Operator::MemoryAtomicWait64 { .. }))
            && let Some(end) = ops[pos + 1..]
                .iter()
                .take(3)
                .position(|o| matches!(o, Operator::LocalSet { .. } | Operator::Drop))
        {
            return Some((pos + 1 + end + 1, (*si).clone()));
        }
        if si.target == "futex_wake"
            && let Some(pos) = ops
                .iter()
                .take(6)
                .position(|o| matches!(o, Operator::MemoryAtomicNotify { .. }))
            && let Some(end) = ops[pos + 1..]
                .iter()
                .take(3)
                .position(|o| matches!(o, Operator::LocalSet { .. } | Operator::Drop))
        {
            return Some((pos + 1 + end + 1, (*si).clone()));
        }
    }
    // Check WASI import call followed by `local.set c_loc` + errno table translation + `local.set dst`
    let limit = ops.len().min(96);
    for (ci, op) in ops[..limit].iter().enumerate() {
        let Operator::Call { function_index } = op else {
            continue;
        };
        let Some(imp_name) = parsed.func_names.get(function_index) else {
            continue;
        };
        let matched_si = sys_insts.iter().find(|si| {
            matches!(
                (si.target.as_str(), imp_name.as_str()),
                ("write", "fd_write")
                    | ("read", "fd_read")
                    | ("open" | "create" | "append" | "opendir", "path_open")
                    | ("close", "fd_close")
                    | ("unlink", "path_unlink_file")
                    | ("rmdir", "path_remove_directory")
                    | ("mkdir", "path_create_directory")
                    | ("rename", "path_rename")
                    | ("path_filestat_get" | "stat" | "statx", "path_filestat_get")
                    | ("fd_readdir" | "getdents", "fd_readdir")
                    | ("clock_time_get" | "clock_gettime", "clock_time_get")
                    | ("poll_oneoff" | "nanosleep", "poll_oneoff")
                    | ("environ_sizes_get" | "environ", "environ_sizes_get")
                    | ("environ_get", "environ_get")
                    | ("args_sizes_get", "args_sizes_get")
                    | ("args_get", "args_get")
            )
        });
        let Some(&si) = matched_si else {
            continue;
        };
        // Expect `local.set c_loc` right after the WASI call
        if !matches!(ops.get(ci + 1), Some(Operator::LocalSet { .. })) {
            continue;
        }
        // Only match if we didn't skip over an earlier control-flow terminator
        if ops[..ci]
            .iter()
            .any(|o| matches!(o, Operator::Return | Operator::Unreachable | Operator::Call { .. }))
        {
            continue;
        }
        let mut k = ci + 2;
        // Skip optional wasm64 copy-back `local.get c; i32.eqz; if ... end`
        if matches!(ops.get(k), Some(Operator::LocalGet { .. }))
            && matches!(ops.get(k + 1), Some(Operator::I32Eqz))
            && matches!(ops.get(k + 2), Some(Operator::If { .. }))
        {
            k += 3;
            let mut d = 1i32;
            while k < ops.len() && d > 0 {
                match ops[k] {
                    Operator::If { .. } | Operator::Block { .. } | Operator::Loop { .. } => d += 1,
                    Operator::End => d -= 1,
                    _ => {}
                }
                k += 1;
            }
        }
        if si.dst.is_none() {
            return Some((k, si.clone()));
        }
        // Scan past errno table lookup (`i64.load8_u; i64.sub; ...; local.set dst`)
        let mut saw_table_load = false;
        while k < ops.len().min(ci + 40) {
            if matches!(ops[k], Operator::I64Load8U { .. }) {
                saw_table_load = true;
            }
            if saw_table_load && matches!(ops[k], Operator::LocalSet { .. } | Operator::Drop) {
                return Some((k + 1, si.clone()));
            }
            k += 1;
        }
    }
    None
}

fn extract_wasm_word_addr(insts: &mut Vec<Inst>, addr: Value, memarg_off: u64) -> (Value, Value) {
    if memarg_off == 0
        && let Some(last) = insts.last().cloned()
        && last.dst == addr
        && last.op == Opcode::Add
    {
        if let Value::Imm(off) = last.b
            && off.is_multiple_of(8)
        {
            insts.pop();
            return (last.a, Value::Imm(off / 8));
        }
        if insts.len() >= 2 {
            let prev = &insts[insts.len() - 2];
            if prev.dst == last.b && prev.op == Opcode::Shl && prev.b == Value::Imm(3) {
                let idx = prev.a;
                let base = last.a;
                insts.pop();
                insts.pop();
                return (base, idx);
            }
        }
    }
    if memarg_off.is_multiple_of(8) {
        (addr, Value::Imm(memarg_off / 8))
    } else {
        (addr, Value::Imm(0))
    }
}

fn extract_wasm_byte_addr(insts: &mut Vec<Inst>, addr: Value, memarg_off: u64) -> (Value, Value) {
    if memarg_off == 0
        && let Some(last) = insts.last().cloned()
        && last.dst == addr
        && last.op == Opcode::Add
    {
        insts.pop();
        return (last.a, last.b);
    }
    (addr, Value::Imm(memarg_off))
}

#[allow(dead_code)]
fn _keep_imports(_: Target, _: HashSet<usize>, _: Signature) {}
