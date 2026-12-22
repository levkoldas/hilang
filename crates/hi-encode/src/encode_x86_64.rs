//! State-of-the-art, Rayon-parallelized x86-64 native machine-code encoder.
//!
//! Features:
//! - Full System V / HILANG calling convention with callee-pops stack args (`ret imm16`)
//! - Tail-call optimization (`tail_shuffle` + `jmp` / indirect `jmp rax`)
//! - Red-zone leaf spill optimization when `!calls && spill <= 128 && !freestanding`
//! - Szymanski branch relaxation (`relax_and_link`) + Intel SDM multi-byte NOP loop alignment
//! - CET Indirect Branch Tracking (`endbr64`) under `Features::IBT`
//! - Checked arithmetic (`add`/`sub`/`imul` + `jo` to shared out-of-line exit 74)
//! - Hardware bitops (`popcnt`/`lzcnt`/`tzcnt`/`andn`/`shlx`/`sarx`) + `bsr`/`bsf` fallback
//! - SSE2 scalar binary64 FP with saturating NaN->0 `float_to_int`
//! - SSE2 (2-lane) and AVX2 (4-lane + `vpgatherqq` strided gather) `OpVector` fill/copy/map/reduce/fold
//! - Linux `syscall`, `lock xadd`/`lock cmpxchg`/`xchg`, `clone`/`futex` threads, `mfence`, MMIO, C ABI

use std::collections::HashMap;

use hi_mir::{
    CfgInfo, Cond, DebugParam, Features, FuncDebug, FuncMap, FuncMapExt, Function, Inst, LineEntry,
    Module, OVERFLOW_EXIT_CODE, Opcode, Reloc, RelocKind, STACK_OVERFLOW_EXIT_CODE, Signature,
    Term, TermKind, Value, eval_op, reg_file_of,
};
use rayon::prelude::*;

use crate::common::{
    ALLOC_TRAP_CODE, ALT_STACK_BYTES, ARENA_MINIMUM, ARENA_RESERVE, CLONE_FLAGS, CLONE_SET_TLS,
    EncodeError, FUTEX_WAIT, MMAP_ANON_FLAGS, MMAP_FLAGS, MMAP_PROT, ModuleEnv, RT_ARENA_END,
    RT_ARENA_START, RT_FLUSH, RT_HALT, RT_WRITE, SA_ONSTACK_RESTORER, SIG_BUS, SIG_SEGV,
    THREAD_STACK_BYTES, VecProg, VecStep, X86_ARENA_RECORD, X86_EXIT_GROUP, X86_EXIT_THREAD,
    X86_RT_SIGACTION, X86_SIGALTSTACK, align16, c_arena_colors, call_sig, function_has_calls,
    function_layout_order, is_runtime_function, is_tail_jump, linux_syscall, outgoing_bytes,
    parse_indirect_sig, parse_vector_program, reduce_identity, spill_bytes, vector_arg_index,
};

// x86-64 hardware register numbers (R10, R11 are encoder scratch, never allocated).
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;
pub const XMM0_COLOR: u32 = 16;
const XMM14: u8 = 14;
const XMM15: u8 = 15;

pub const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
const OVERFLOW_LABEL: &str = "\x00overflow";
const COND_OVERFLOW: u8 = 0x0;

const ALU_ADD: u8 = 0;
const ALU_OR: u8 = 1;
const ALU_AND: u8 = 4;
const ALU_SUB: u8 = 5;
const ALU_XOR: u8 = 6;
const ALU_CMP: u8 = 7;

const X86_SYS_REGS: [u8; 6] = [RDI, RSI, RDX, R10, R8, R9];

#[inline]
const fn cond_code(c: Cond) -> u8 {
    match c {
        Cond::Eq | Cond::TestZ => 0x4,
        Cond::Ne | Cond::NZ | Cond::TestNZ => 0x5,
        Cond::Lt => 0xc,
        Cond::Ge => 0xd,
        Cond::Le => 0xe,
        Cond::Gt => 0xf,
    }
}

#[inline]
const fn fits_i8(v: u64) -> bool {
    let s = v as i64;
    s >= -128 && s <= 127
}

#[inline]
const fn fits_i32(v: u64) -> bool {
    (v as i64) == (v as i32 as i64)
}

#[inline]
const fn rex_byte(w: bool, reg: u8, index: u8, base: u8) -> u8 {
    let mut b = 0x40u8;
    if w {
        b |= 8;
    }
    if reg >= 8 {
        b |= 4;
    }
    if index >= 8 {
        b |= 2;
    }
    if base >= 8 {
        b |= 1;
    }
    b
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    None,
    Reg(u8),
    Imm(u64),
    Mem(i32), // [rsp + disp]
    Xmm(u8),
}

impl Op {
    #[inline]
    fn is_reg(self, r: u8) -> bool {
        self == Self::Reg(r)
    }

    #[inline]
    fn is_imm32(self) -> bool {
        matches!(self, Self::Imm(v) if fits_i32(v))
    }

    #[inline]
    fn same_loc(self, other: Self) -> bool {
        match (self, other) {
            (Self::Reg(a), Self::Reg(b)) | (Self::Xmm(a), Self::Xmm(b)) => a == b,
            (Self::Mem(a), Self::Mem(b)) => a == b,
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
struct Jump {
    cc: u8, // 0xff = unconditional jmp
    target: String,
    long: bool,
}

#[derive(Debug, Clone, Default)]
struct Fragment {
    label: String,
    align: bool,
    body: Vec<u8>,
    calls: Vec<Patch>,
    jumps: Vec<Jump>,
}

#[derive(Debug, Clone)]
struct Patch {
    at: usize,
    target: String,
    data: bool,
    addr: bool,
    indirect: bool,
    device: bool,
}

struct X86FuncCode {
    name: String,
    code: Vec<u8>,
    patches: Vec<Patch>,
    debug: FuncDebug,
    lines: Vec<LineEntry>,
}

/// Encoded x86-64 module output (text, function maps, relocs, debug/lines).
pub struct X86Encoded {
    pub text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub funcs_ext: Vec<FuncMapExt>,
    pub relocs: Vec<Reloc>,
    pub debug_funcs: Vec<FuncDebug>,
    pub lines: Vec<LineEntry>,
}

/// Encodes the exact canonical entry startup runtime prefix (`install_stack_guard`
/// + optional `map_arena` + profile reservation) for bit-exact L2 lifting verification.
pub(crate) fn entry_runtime_prefix(m: &Module) -> Option<Vec<u8>> {
    if m.freestanding {
        return None;
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = X86Encoder {
        func: &dummy,
        is_entry: true,
        env: &env,
        rf,
        landing_pad: false,
        flush: false,
        saved: Vec::new(),
        frame: 0,
        pop_bytes: 0,
        slot_base: 0,
        code: Vec::new(),
        calls: Vec::new(),
        next_label: String::new(),
        frags: Vec::new(),
        frag: Fragment::default(),
        overflow_trap: false,
        frag_lines: Vec::new(),
    };
    e.install_stack_guard();
    if env.heap {
        e.map_arena();
        if env.profile_bytes > 0 {
            e.mov(Op::Reg(R13), Op::Reg(R15));
            e.alu(ALU_ADD, Op::Reg(R15), Op::Imm(env.profile_bytes as u64));
        }
    }
    Some(e.code)
}

/// Encodes a single `Opcode::Vector`, `Opcode::Spawn`, or `Opcode::Join` instruction
/// with `slot_base` for bit-exact L2 lifting verification. For `Spawn`, also returns
/// the byte offset of the rel32 call displacement to mask/verify against `starts`.
pub(crate) fn encode_macro_inst(
    m: &Module,
    slot_base: i32,
    inst: &Inst,
) -> Option<(Vec<u8>, Option<usize>)> {
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = X86Encoder {
        func: &dummy,
        is_entry: false,
        env: &env,
        rf,
        landing_pad: false,
        flush: false,
        saved: Vec::new(),
        frame: 0,
        pop_bytes: 0,
        slot_base,
        code: Vec::new(),
        calls: Vec::new(),
        next_label: String::new(),
        frags: Vec::new(),
        frag: Fragment::default(),
        overflow_trap: false,
        frag_lines: Vec::new(),
    };
    match inst.op {
        Opcode::Vector => e.vector(inst).ok()?,
        Opcode::Spawn => e.spawn(inst).ok()?,
        Opcode::Join => {
            let dst = if inst.dst.is_none() {
                Op::None
            } else {
                e.operand(inst.dst).ok()?
            };
            e.join(inst, dst).ok()?;
        }
        _ => return None,
    }
    let call_disp = e.calls.first().map(|p| p.at);
    Some((e.code, call_disp))
}

/// Rayon-parallel x86-64 module encoder with deterministic concatenation and
/// intra-module call/address patching.
pub fn encode_module(m: &Module) -> Result<X86Encoded, EncodeError> {
    if m.functions.is_empty() {
        return Err(EncodeError::enc("module has no functions"));
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let order = function_layout_order(m);

    // Parallel per-function encoding!
    let encoded_res: Vec<Result<X86FuncCode, EncodeError>> = order
        .par_iter()
        .map(|&fi| {
            let func = &m.functions[fi];
            let is_entry = !m.entry.is_empty() && func.name == m.entry;
            encode_function(func, is_entry, &env, rf)
        })
        .collect();

    let mut encoded = Vec::with_capacity(encoded_res.len());
    for r in encoded_res {
        encoded.push(r?);
    }

    // Deterministic concatenation in layout order.
    let mut out = Vec::with_capacity(encoded.iter().map(|f| f.code.len() + 16).sum());
    let mut starts: HashMap<&str, usize> = HashMap::with_capacity(encoded.len());
    let mut funcs = Vec::with_capacity(encoded.len());
    let mut funcs_ext = Vec::with_capacity(encoded.len());
    let mut debug_funcs = Vec::with_capacity(encoded.len());
    let mut lines = Vec::new();

    for f in &encoded {
        while !out.len().is_multiple_of(16) {
            out.push(0xcc);
        }
        let start = out.len();
        starts.insert(f.name.as_str(), start);
        let fm = FuncMap {
            name: f.name.clone(),
            offset: start,
            size: f.code.len(),
        };
        funcs.push(fm.clone());
        let mut ext = FuncMapExt {
            base: fm,
            ..FuncMapExt::default()
        };
        for p in &f.patches {
            if p.indirect {
                ext.indirect.insert(p.at, p.target.clone());
            } else if p.device {
                ext.device.insert(p.at);
            }
        }
        funcs_ext.push(ext);
        debug_funcs.push(f.debug.clone());
        for row in &f.lines {
            lines.push(LineEntry {
                offset: row.offset + start,
                span: row.span,
                scope: row.scope,
            });
        }
        out.extend_from_slice(&f.code);
    }

    // Patch intra-module references and emit external/data relocations deterministically.
    let mut relocs = Vec::new();
    for f in &encoded {
        let base = starts[f.name.as_str()];
        for p in &f.patches {
            let at = base + p.at;
            if p.indirect || p.device {
                continue;
            }
            if p.data {
                if !env.has_link_data(&p.target) {
                    return Err(EncodeError::enc(format!(
                        "{}: unknown constant {:?}",
                        f.name, p.target
                    )));
                }
                relocs.push(Reloc {
                    offset: at,
                    kind: RelocKind::X86PC32,
                    symbol: p.target.clone(),
                    addend: -4,
                });
                continue;
            }
            if let Some(&target_off) = starts.get(p.target.as_str()) {
                let rel = target_off as i64 - (at as i64 + 4);
                if rel != (rel as i32) as i64 {
                    return Err(EncodeError::enc(format!("{}: call out of range", f.name)));
                }
                out[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
                continue;
            }
            let Some(sig) = env.extern_sig(&p.target) else {
                return Err(EncodeError::enc(format!(
                    "{}: call to unknown function {:?}",
                    f.name, p.target
                )));
            };
            let kind = if p.addr {
                RelocKind::X86PC32
            } else {
                RelocKind::X86PLT32
            };
            relocs.push(Reloc {
                offset: at,
                kind,
                symbol: sig.link_symbol(&p.target).to_owned(),
                addend: -4,
            });
        }
    }

    Ok(X86Encoded {
        text: out,
        funcs,
        funcs_ext,
        relocs,
        debug_funcs,
        lines,
    })
}

struct X86Encoder<'a> {
    func: &'a Function,
    is_entry: bool,
    env: &'a ModuleEnv,
    rf: &'a hi_mir::RegFile,
    landing_pad: bool,
    flush: bool,
    saved: Vec<u8>,
    frame: usize,
    pop_bytes: usize,
    slot_base: i32,
    code: Vec<u8>,
    calls: Vec<Patch>,
    next_label: String,
    frags: Vec<Fragment>,
    frag: Fragment,
    overflow_trap: bool,
    frag_lines: Vec<(usize, usize, i32, i32)>, // (frag_idx, off_in_frag, span, scope)
}

fn encode_function(
    func: &Function,
    is_entry: bool,
    env: &ModuleEnv,
    rf: &hi_mir::RegFile,
) -> Result<X86FuncCode, EncodeError> {
    if func.blocks.is_empty() {
        return Err(EncodeError::enc(format!("{}: function has no blocks", func.name)));
    }
    let pop_bytes = if is_entry {
        0
    } else {
        8 * rf.popped(&func.signature())
    };
    if pop_bytes > 0xffff {
        return Err(EncodeError::enc(format!(
            "{}: {} bytes of stack parameters exceed ret imm16 limit",
            func.name, pop_bytes
        )));
    }
    let spill = spill_bytes(func);
    let calls = function_has_calls(func);
    let mut saved = Vec::new();
    if !is_entry {
        let mut used = 0u64;
        for b in &func.blocks {
            for inst in &b.insts {
                if let Value::VReg(id) = inst.dst
                    && id < 64
                {
                    used |= 1u64 << id;
                }
            }
        }
        for &r in &[RBX, RBP, R12, R13, R14, R15] {
            if (used & (1u64 << r)) != 0 {
                saved.push(r);
            }
        }
        if func.c.is_some() {
            for r in c_arena_colors(hi_mir::Target::X86_64, env.heap, env.profile_bytes > 0) {
                let rb = r as u8;
                if !saved.contains(&rb) {
                    saved.push(rb);
                }
            }
        }
    }

    let out = outgoing_bytes(func, rf, &env.sigs);
    let (frame, slot_base) = if is_entry && env.freestanding {
        (align16(out + spill + 8) - 8, out as i32)
    } else if is_entry {
        (align16(out + spill), out as i32)
    } else if !calls && spill <= 128 && !env.freestanding {
        (0, -(spill as i32))
    } else {
        let pushed = 8 + 8 * saved.len();
        let mut f = out + spill;
        if calls {
            while !(pushed + f).is_multiple_of(16) {
                f += 8;
            }
        }
        (f, out as i32)
    };

    let mut e = X86Encoder {
        func,
        is_entry,
        env,
        rf,
        landing_pad: env.cpu.contains(Features::IBT) && env.indirect.contains(&func.name),
        flush: env.flush && !is_runtime_function(&func.name),
        saved,
        frame,
        pop_bytes,
        slot_base,
        code: Vec::new(),
        calls: Vec::new(),
        next_label: String::new(),
        frags: Vec::with_capacity(func.blocks.len()),
        frag: Fragment::default(),
        overflow_trap: false,
        frag_lines: Vec::new(),
    };

    let cfg = CfgInfo::analyze(func);
    for bi in 0..func.blocks.len() {
        let blk = &func.blocks[bi];
        e.code.clear();
        e.calls.clear();
        e.next_label = if bi + 1 < func.blocks.len() {
            func.blocks[bi + 1].label.clone()
        } else {
            String::new()
        };
        if bi == 0 {
            if func.src.span != 0 {
                let fi = e.frags.len();
                e.frag_lines.push((fi, 0, func.src.span, 0));
            }
            e.prologue()?;
        }
        let mut align = false;
        let innermost_loop = cfg
            .loops
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.block_set.contains(&bi))
            .min_by_key(|(_, lp)| lp.blocks.len())
            .map(|(li, _)| li);
        if let Some(l) = innermost_loop
            && !blk.cold
        {
            let lp = &cfg.loops[l];
            let falls_from_loop =
                bi > 0 && lp.block_set.contains(&(bi - 1)) && cfg.pred[bi].contains(&(bi - 1));
            if !falls_from_loop {
                for &p in &cfg.pred[bi] {
                    if p >= bi && lp.block_set.contains(&p) {
                        align = true;
                        break;
                    }
                }
            }
        }
        e.frag = Fragment {
            label: blk.label.clone(),
            align,
            ..Fragment::default()
        };

        let tail = is_tail_jump(func, is_entry, &env.sigs, blk);
        let mut ii = 0;
        while ii < blk.insts.len() {
            let inst = &blk.insts[ii];
            if bi == 0 && inst.op == Opcode::LoadParam {
                ii += 1;
                continue;
            }
            if ii + 1 < blk.insts.len()
                && !(tail && ii + 1 == blk.insts.len() - 1)
                && e.scaled_add(inst, &blk.insts[ii + 1])
            {
                ii += 2;
                continue;
            }
            if inst.pos != 0 {
                let fi = e.frags.len();
                e.frag_lines.push((fi, e.code.len(), inst.pos, inst.scope));
            }
            if tail && ii == blk.insts.len() - 1 {
                e.tail_call(inst)
                    .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?;
            } else {
                e.instruction(inst)
                    .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?;
            }
            ii += 1;
        }
        let jumps = if tail {
            Vec::new()
        } else {
            e.terminator(&blk.term)
                .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?
        };
        e.frag.body = std::mem::take(&mut e.code);
        e.frag.calls = std::mem::take(&mut e.calls);
        e.frag.jumps = jumps;
        let finished = std::mem::take(&mut e.frag);
        e.frags.push(finished);
    }

    if e.overflow_trap {
        e.code.clear();
        e.calls.clear();
        e.flush_output();
        e.load_imm(RDI, OVERFLOW_EXIT_CODE);
        e.halt();
        e.frags.push(Fragment {
            label: OVERFLOW_LABEL.to_owned(),
            align: false,
            body: std::mem::take(&mut e.code),
            calls: std::mem::take(&mut e.calls),
            jumps: Vec::new(),
        });
    }

    let (code, patches, frag_starts) = relax_and_link(&mut e.frags)
        .map_err(|err| EncodeError::enc(format!("{}: {err}", func.name)))?;

    let mut lines = Vec::new();
    for (fi, off, span, scope) in e.frag_lines {
        if fi < frag_starts.len() {
            let abs = frag_starts[fi] + off;
            if lines.last().is_none_or(|l: &LineEntry| l.span != span) {
                lines.push(LineEntry {
                    offset: abs,
                    span,
                    scope,
                });
            }
        }
    }

    let debug = FuncDebug {
        name: func.name.clone(),
        source_name: func.src.name.clone(),
        span: func.src.span,
        params: func
            .src
            .params
            .iter()
            .enumerate()
            .map(|(i, pname)| DebugParam {
                name: pname.clone(),
                location: Value::None,
                class: func.param_class(i as u64),
            })
            .collect(),
        inlines: func.inlines.clone(),
    };

    Ok(X86FuncCode {
        name: func.name.clone(),
        code,
        patches,
        debug,
        lines,
    })
}

type RelaxedFragments = (Vec<u8>, Vec<Patch>, Vec<usize>);

fn relax_and_link(frags: &mut [Fragment]) -> Result<RelaxedFragments, EncodeError> {
    let jump_size = |j: &Jump| -> usize {
        if !j.long {
            2
        } else if j.cc == 0xff {
            5
        } else {
            6
        }
    };

    let mut starts: HashMap<String, usize> = HashMap::with_capacity(frags.len());
    let mut ends: Vec<Vec<usize>> = vec![Vec::new(); frags.len()];
    let mut total;

    loop {
        starts.clear();
        let mut off = 0usize;
        for (i, f) in frags.iter().enumerate() {
            if f.align && !off.is_multiple_of(16) {
                off = align16(off);
            }
            starts.insert(f.label.clone(), off);
            off += f.body.len();
            ends[i].clear();
            for j in &f.jumps {
                off += jump_size(j);
                ends[i].push(off);
            }
        }
        total = off;

        let mut grew = false;
        for i in 0..frags.len() {
            for j in 0..frags[i].jumps.len() {
                let jp = &mut frags[i].jumps[j];
                let Some(&target) = starts.get(jp.target.as_str()) else {
                    return Err(EncodeError::enc(format!("unresolved label {:?}", jp.target)));
                };
                let rel = target as isize - ends[i][j] as isize;
                if !jp.long && !(-128..=127).contains(&rel) {
                    jp.long = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    let mut out = Vec::with_capacity(total);
    let mut patches = Vec::new();
    let mut frag_starts = Vec::with_capacity(frags.len());
    let final_starts = starts;

    for f in frags.iter() {
        if f.align && !out.len().is_multiple_of(16) {
            let pad = align16(out.len()) - out.len();
            append_nops(&mut out, pad);
        }
        let base = out.len();
        frag_starts.push(base);
        out.extend_from_slice(&f.body);
        for p in &f.calls {
            let mut pp = p.clone();
            pp.at += base;
            patches.push(pp);
        }
        for jp in &f.jumps {
            let end = out.len() + jump_size(jp);
            let rel = final_starts[jp.target.as_str()] as isize - end as isize;
            if !jp.long && jp.cc == 0xff {
                out.extend_from_slice(&[0xeb, rel as i8 as u8]);
            } else if !jp.long {
                out.extend_from_slice(&[0x70 | jp.cc, rel as i8 as u8]);
            } else if jp.cc == 0xff {
                out.push(0xe9);
                out.extend_from_slice(&(rel as i32).to_le_bytes());
            } else {
                out.extend_from_slice(&[0x0f, 0x80 | jp.cc]);
                out.extend_from_slice(&(rel as i32).to_le_bytes());
            }
        }
    }
    Ok((out, patches, frag_starts))
}

fn append_nops(out: &mut Vec<u8>, mut n: usize) {
    const FORMS: &[&[u8]] = &[
        &[0x90],
        &[0x66, 0x90],
        &[0x0f, 0x1f, 0x00],
        &[0x0f, 0x1f, 0x40, 0x00],
        &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    while n > 0 {
        let k = n.min(FORMS.len());
        out.extend_from_slice(FORMS[k - 1]);
        n -= k;
    }
}

impl X86Encoder<'_> {
    fn operand(&self, v: Value) -> Result<Op, EncodeError> {
        match v {
            Value::None => Ok(Op::None),
            Value::VReg(id) => {
                if id >= 64 || ((self.rf.avail | self.rf.fp_avail) & (1u64 << id)) == 0 {
                    // Allow any valid x86 architectural color (e.g. from C ABI / synthetic tests)
                    if id >= 32 {
                        return Err(EncodeError::enc(format!("invalid x86 register color {id}")));
                    }
                }
                if id >= XMM0_COLOR {
                    Ok(Op::Xmm((id - XMM0_COLOR) as u8))
                } else {
                    Ok(Op::Reg(id as u8))
                }
            }
            Value::Imm(imm) => Ok(Op::Imm(imm)),
            Value::StackSlot(off) => {
                if !off.is_multiple_of(8) {
                    return Err(EncodeError::enc(format!("invalid stack slot {off}")));
                }
                Ok(Op::Mem(self.slot_base + off as i32))
            }
        }
    }

    #[inline]
    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    #[inline]
    fn emit32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn rm(&mut self, w: bool, opcode: &[u8], reg: u8, rm: Op) {
        match rm {
            Op::Reg(r) => {
                let rex = rex_byte(w, reg, 0, r);
                if rex != 0x40 {
                    self.code.push(rex);
                }
                self.emit(opcode);
                self.code.push(0xc0 | ((reg & 7) << 3) | (r & 7));
            }
            Op::Mem(disp) => {
                let rex = rex_byte(w, reg, 0, RSP);
                if rex != 0x40 {
                    self.code.push(rex);
                }
                self.emit(opcode);
                if disp == 0 {
                    self.emit(&[0x04 | ((reg & 7) << 3), 0x24]);
                } else if (-128..=127).contains(&disp) {
                    self.emit(&[0x44 | ((reg & 7) << 3), 0x24, disp as i8 as u8]);
                } else {
                    self.emit(&[0x84 | ((reg & 7) << 3), 0x24]);
                    self.emit32(disp as u32);
                }
            }
            _ => {}
        }
    }

    fn byte_rm(&mut self, opcode: &[u8], reg: u8, rm: Op) {
        if let Op::Reg(r) = rm
            && rex_byte(false, reg, 0, r) == 0x40
            && (r >= 4 || reg >= 4)
        {
            self.code.push(0x40);
        }
        self.rm(false, opcode, reg, rm);
    }

    fn load_imm(&mut self, r: u8, v: u64) {
        if v == 0 {
            self.rm(false, &[0x31], r, Op::Reg(r));
            return;
        }
        self.load_imm_keep_flags(r, v);
    }

    fn load_imm_keep_flags(&mut self, r: u8, v: u64) {
        if v <= 0xffff_ffff {
            if r >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0xb8 | (r & 7));
            self.emit32(v as u32);
        } else if fits_i32(v) {
            self.rm(true, &[0xc7], 0, Op::Reg(r));
            self.emit32(v as u32);
        } else {
            self.emit(&[rex_byte(true, 0, 0, r), 0xb8 | (r & 7)]);
            self.emit64(v);
        }
    }

    fn in_reg(&mut self, op: Op, scratch: u8) -> u8 {
        match op {
            Op::Reg(r) => r,
            Op::Imm(v) => {
                self.load_imm(scratch, v);
                scratch
            }
            Op::Mem(_) => {
                self.rm(true, &[0x8b], scratch, op);
                scratch
            }
            Op::Xmm(x) => {
                self.xmm_store(Op::Reg(scratch), x);
                scratch
            }
            Op::None => scratch,
        }
    }

    fn mov(&mut self, dst: Op, src: Op) {
        if dst == Op::None || dst == src {
            return;
        }
        if let Op::Xmm(x) = dst {
            self.xmm_load(x, src);
            return;
        }
        if let Op::Xmm(x) = src {
            self.xmm_store(dst, x);
            return;
        }
        match dst {
            Op::Reg(dr) => match src {
                Op::Reg(sr) => self.rm(true, &[0x89], sr, dst),
                Op::Imm(v) => self.load_imm(dr, v),
                Op::Mem(_) => self.rm(true, &[0x8b], dr, src),
                _ => {}
            },
            Op::Mem(_) => {
                if let Op::Imm(v) = src
                    && fits_i32(v)
                {
                    self.rm(true, &[0xc7], 0, dst);
                    self.emit32(v as u32);
                    return;
                }
                let r = self.in_reg(src, R11);
                self.rm(true, &[0x89], r, dst);
            }
            _ => {}
        }
    }

    fn mov_via(&mut self, dst: Op, src: Op) {
        if matches!(dst, Op::Mem(_))
            && (matches!(src, Op::Mem(_)) || matches!(src, Op::Imm(v) if !fits_i32(v)))
        {
            let r = self.in_reg(src, R10);
            self.rm(true, &[0x89], r, dst);
            return;
        }
        self.mov(dst, src);
    }

    fn alu(&mut self, digit: u8, dst: Op, src: Op) {
        match src {
            Op::Imm(v) if fits_i8(v) => {
                self.rm(true, &[0x83], digit, dst);
                self.code.push(v as u8);
            }
            Op::Imm(v) if fits_i32(v) => {
                self.rm(true, &[0x81], digit, dst);
                self.emit32(v as u32);
            }
            Op::Reg(sr) => self.rm(true, &[(digit << 3) | 1], sr, dst),
            Op::Mem(_) if matches!(dst, Op::Reg(_)) => {
                if let Op::Reg(dr) = dst {
                    self.rm(true, &[(digit << 3) | 3], dr, src);
                }
            }
            _ => {
                let scratch = if dst.is_reg(R11) { R10 } else { R11 };
                let r = self.in_reg(src, scratch);
                self.rm(true, &[(digit << 3) | 1], r, dst);
            }
        }
    }

    fn mem_inst(&mut self, op: u16, reg: u8, base: u8, index: Option<u8>, scale: u8, disp: i32) {
        let rex_index = index.unwrap_or(0);
        self.code.push(rex_byte(true, reg, rex_index, base));
        if op > 0xff {
            self.code.push((op >> 8) as u8);
        }
        self.code.push(op as u8);
        let mod_bits = if disp == 0 && (base & 7) != RBP {
            0x00u8
        } else if (-128..=127).contains(&disp) {
            0x40u8
        } else {
            0x80u8
        };
        if index.is_none() && (base & 7) != RSP {
            self.code.push(mod_bits | ((reg & 7) << 3) | (base & 7));
        } else {
            let idx = index.map_or(4u8, |i| i & 7);
            let sc = match scale {
                2 => 1u8,
                4 => 2,
                8 => 3,
                _ => 0,
            };
            self.emit(&[
                mod_bits | ((reg & 7) << 3) | 4,
                (sc << 6) | (idx << 3) | (base & 7),
            ]);
        }
        match mod_bits {
            0x40 => self.code.push(disp as i8 as u8),
            0x80 => self.emit32(disp as u32),
            _ => {}
        }
    }

    fn lea(&mut self, dst: u8, base: u8, index: Option<u8>, scale: u8, disp: i32) {
        self.mem_inst(0x8d, dst, base, index, scale, disp);
    }

    fn compare(&mut self, a: Op, b: Op) {
        if let (Op::Reg(r), Op::Imm(0)) = (a, b) {
            self.rm(true, &[0x85], r, a);
            return;
        }
        if matches!(a, Op::Mem(_)) && matches!(b, Op::Mem(_)) {
            let r = self.in_reg(b, R11);
            self.alu(ALU_CMP, a, Op::Reg(r));
            return;
        }
        self.alu(ALU_CMP, a, b);
    }

    fn test_bits(&mut self, a: Op, b: Op) {
        match b {
            Op::Imm(v) if fits_i32(v) => {
                self.rm(true, &[0xf7], 0, a);
                self.emit32(v as u32);
            }
            Op::Reg(r) => self.rm(true, &[0x85], r, a),
            Op::Mem(_) if matches!(a, Op::Reg(_)) => {
                if let Op::Reg(r) = a {
                    self.rm(true, &[0x85], r, b);
                }
            }
            _ => {
                let r = self.in_reg(b, R11);
                self.rm(true, &[0x85], r, a);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vex(&mut self, m: u8, w: bool, reg: u8, index: u8, base: u8, vvvv: u8, l: bool, pp: u8) {
        let mut last = ((!vvvv & 15) << 3) | pp;
        if l {
            last |= 4;
        }
        let r = if reg >= 8 { 0 } else { 0x80 };
        if m == 1 && !w && index < 8 && base < 8 {
            self.emit(&[0xc5, r | last]);
            return;
        }
        let mut b1 = r | m;
        if index < 8 {
            b1 |= 0x40;
        }
        if base < 8 {
            b1 |= 0x20;
        }
        if w {
            last |= 0x80;
        }
        self.emit(&[0xc4, b1, last]);
    }

    fn vex3(&mut self, pp: u8, opcode: u8, reg: u8, vvvv: u8, rm: u8) {
        self.vex(2, true, reg, 0, rm, vvvv, false, pp);
        self.emit(&[opcode, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
    }

    fn vop(&mut self, op: u8, l: bool, reg: u8, vvvv: u8, rm: u8) {
        self.vex(1, false, reg, 0, rm, vvvv, l, 1);
        self.emit(&[op, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
    }

    fn sse_op(&mut self, op: u8, reg: u8, rm: u8) {
        self.code.push(0x66);
        self.rm(false, &[0x0f, op], reg, Op::Reg(rm));
    }

    fn sse(&mut self, prefix: u8, op: u8, reg: u8, rm: Op) {
        self.code.push(prefix);
        self.rm(false, &[0x0f, op], reg, rm);
    }

    fn xmm_load(&mut self, xmm: u8, op: Op) {
        let src = match op {
            Op::Xmm(s) => {
                if s != xmm {
                    self.code.push(0x66);
                    self.rm(false, &[0x0f, 0x28], xmm, Op::Reg(s));
                }
                return;
            }
            Op::Imm(v) => {
                self.load_imm(R10, v);
                Op::Reg(R10)
            }
            other => other,
        };
        self.code.push(0x66);
        self.rm(true, &[0x0f, 0x6e], xmm, src);
    }

    fn xmm_store(&mut self, dst: Op, xmm: u8) {
        match dst {
            Op::None => {}
            Op::Xmm(d) => self.xmm_load(d, Op::Xmm(xmm)),
            _ => {
                self.code.push(0x66);
                self.rm(true, &[0x0f, 0x7e], xmm, dst);
            }
        }
    }

    fn xmm_source(&mut self, op: Op, scratch: u8) -> Op {
        match op {
            Op::Xmm(r) => Op::Reg(r),
            Op::Mem(_) => op,
            _ => {
                self.xmm_load(scratch, op);
                Op::Reg(scratch)
            }
        }
    }

    // --- Prologue / Epilogue / Parallel Move ---

    fn prologue(&mut self) -> Result<(), EncodeError> {
        if self.landing_pad {
            self.emit(&ENDBR64);
        }
        let saved = self.saved.clone();
        for &r in &saved {
            if r >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0x50 | (r & 7));
        }
        if self.frame > 4096 {
            // §5.3 stack-probe loop: step down 4096 bytes per iteration and touch [rsp].
            let pages = self.frame / 4096;
            let tail = self.frame % 4096;
            self.load_imm(R11, pages as u64);
            let probe_loop = self.code.len();
            self.alu(ALU_SUB, Op::Reg(RSP), Op::Imm(4096));
            // mov qword ptr [rsp], 0
            self.emit(&[0x48, 0xc7, 0x04, 0x24, 0, 0, 0, 0]);
            self.alu(ALU_SUB, Op::Reg(R11), Op::Imm(1));
            let rel = probe_loop as isize - (self.code.len() as isize + 2);
            self.emit(&[0x75, rel as i8 as u8]); // jnz probe_loop
            if tail > 0 {
                self.alu(ALU_SUB, Op::Reg(RSP), Op::Imm(tail as u64));
                self.emit(&[0x48, 0xc7, 0x04, 0x24, 0, 0, 0, 0]);
            }
        } else if self.frame > 0 {
            self.alu(ALU_SUB, Op::Reg(RSP), Op::Imm(self.frame as u64));
        }
        if self.func.c.is_some() {
            self.c_enter();
        }
        if self.is_entry && !self.env.freestanding {
            self.install_stack_guard();
        }
        if self.is_entry && self.env.heap {
            self.map_arena();
            if self.env.profile_bytes > 0 {
                self.mov(Op::Reg(R13), Op::Reg(R15));
                self.alu(ALU_ADD, Op::Reg(R15), Op::Imm(self.env.profile_bytes as u64));
            }
        }
        let locs = self.rf.arg_locs(&self.func.signature());
        let mut moves = Vec::new();
        for inst in &self.func.blocks[0].insts {
            if inst.op != Opcode::LoadParam {
                break;
            }
            let dst = self.operand(inst.dst)?;
            let idx = inst.b.as_imm().unwrap_or(0) as usize;
            let loc = locs.get(idx).copied().unwrap_or(-1);
            let src = if loc >= 0 {
                self.operand(Value::VReg(loc as u32))?
            } else {
                Op::Mem((self.frame + 8 * self.saved.len() + 8 + 8 * (-1 - loc) as usize) as i32)
            };
            moves.push((dst, src));
        }
        self.parallel_move(moves);
        Ok(())
    }

    fn epilogue(&mut self) {
        if self.func.c.is_some() {
            self.c_leave();
        }
        if self.frame > 0 {
            self.alu(ALU_ADD, Op::Reg(RSP), Op::Imm(self.frame as u64));
        }
        let saved = self.saved.clone();
        for &r in saved.iter().rev() {
            if r >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0x58 | (r & 7));
        }
    }

    fn ret(&mut self) {
        if self.pop_bytes == 0 {
            self.code.push(0xc3);
        } else {
            self.code.push(0xc2);
            self.code
                .extend_from_slice(&(self.pop_bytes as u16).to_le_bytes());
        }
    }

    fn popped(&mut self, sig: &Signature) {
        let pops = 8 * self.rf.popped(sig);
        if pops > 0 {
            self.alu(ALU_SUB, Op::Reg(RSP), Op::Imm(pops as u64));
        }
    }

    fn parallel_move(&mut self, moves: Vec<(Op, Op)>) {
        let mut pending: Vec<(Op, Op)> = moves
            .into_iter()
            .filter(|&(d, s)| d != Op::None && !d.same_loc(s) && d != s)
            .collect();
        while !pending.is_empty() {
            let mut progress = false;
            let mut i = 0;
            while i < pending.len() {
                let dst = pending[i].0;
                let is_read = pending
                    .iter()
                    .enumerate()
                    .any(|(j, &(_, s))| j != i && s.same_loc(dst));
                if is_read {
                    i += 1;
                    continue;
                }
                let (d, s) = pending.remove(i);
                self.mov_via(d, s);
                progress = true;
            }
            if !progress {
                let parked = pending[0].1;
                self.mov(Op::Reg(R11), parked);
                for (_, s) in &mut pending {
                    if s.same_loc(parked) {
                        *s = Op::Reg(R11);
                    }
                }
            }
        }
    }

    // --- C ABI Boundary ---

    fn thread_pointer(&mut self) {
        self.emit(&[0x64, 0x4c, 0x8b, 0x1c, 0x25, 0, 0, 0, 0]);
    }

    fn r11_access(&mut self, store: bool, color: u32, disp: i8) {
        if color >= XMM0_COLOR {
            let x = (color - XMM0_COLOR) as u8;
            self.code.push(0xf2);
            self.code.push(0x41 | ((x >> 3) << 2));
            let op = if store { 0x11 } else { 0x10 };
            self.emit(&[0x0f, op, 0x40 | ((x & 7) << 3) | (R11 & 7), disp as u8]);
            return;
        }
        let r = color as u8;
        let op = if store { 0x89 } else { 0x8b };
        self.emit(&[
            0x49 | ((r >> 3) << 2),
            op,
            0x40 | ((r & 7) << 3) | (R11 & 7),
            disp as u8,
        ]);
    }

    fn c_enter(&mut self) {
        let regs = c_arena_colors(hi_mir::Target::X86_64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.thread_pointer();
            for (i, r) in regs.into_iter().enumerate() {
                self.r11_access(false, r, X86_ARENA_RECORD + 8 * i as i8);
            }
        }
    }

    fn c_leave(&mut self) {
        if self.env.heap {
            self.thread_pointer();
            self.r11_access(true, R15 as u32, X86_ARENA_RECORD);
        }
    }

    fn c_call_before(&mut self, sig: &Signature) {
        let regs = c_arena_colors(hi_mir::Target::X86_64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.thread_pointer();
            for (i, r) in regs.into_iter().enumerate() {
                self.r11_access(true, r, X86_ARENA_RECORD + 8 * i as i8);
            }
        }
        if let Some(c) = &sig.c
            && c.vector_args >= 0
        {
            self.code.push(0xb8);
            self.emit32(c.vector_args as u32);
        }
    }

    fn c_call_after(&mut self, sig: &Signature) {
        if let Some(c) = &sig.c
            && c.ret_buf >= 0
        {
            let loc = c.locs[c.ret_buf as usize];
            self.rm(true, &[0x8b], R11, Op::Mem(8 * (-1 - loc)));
            for (i, &r) in c.results.iter().enumerate() {
                self.r11_access(true, r as u32, 8 * i as i8);
            }
        }
        if self.env.heap {
            self.thread_pointer();
            self.r11_access(false, R15 as u32, X86_ARENA_RECORD);
        }
    }

    // --- Runtime Setup (Stack Guard, Arena, Halt) ---

    fn flush_output(&mut self) {
        if !self.flush {
            return;
        }
        self.code.push(0xe8);
        self.calls.push(Patch {
            at: self.code.len(),
            target: RT_FLUSH.to_owned(),
            data: false,
            addr: false,
            indirect: false,
            device: false,
        });
        self.emit32(0);
    }

    fn halt(&mut self) {
        if self.env.freestanding {
            self.code.push(0xe9);
            self.calls.push(Patch {
                at: self.code.len(),
                target: RT_HALT.to_owned(),
                data: false,
                addr: false,
                indirect: false,
                device: false,
            });
            self.emit32(0);
            return;
        }
        self.load_imm(RAX, X86_EXIT_GROUP);
        self.emit(&[0x0f, 0x05]);
    }

    fn lea_data(&mut self, r: u8, sym: &str) {
        self.emit(&[rex_byte(true, r, 0, 0), 0x8d, ((r & 7) << 3) | 0b101]);
        self.calls.push(Patch {
            at: self.code.len(),
            target: sym.to_owned(),
            data: true,
            addr: false,
            indirect: false,
            device: false,
        });
        self.emit32(0);
    }

    fn map_arena(&mut self) {
        if self.env.freestanding {
            self.lea_data(R15, RT_ARENA_START);
            self.lea_data(R14, RT_ARENA_END);
            return;
        }
        self.load_imm(RSI, ARENA_RESERVE);
        let loop_pos = self.code.len();
        self.load_imm(RDI, 0);
        self.load_imm(RDX, MMAP_PROT);
        self.load_imm(R10, MMAP_FLAGS);
        self.load_imm(R8, u64::MAX);
        self.load_imm(R9, 0);
        self.load_imm(RAX, 9);
        self.emit(&[0x0f, 0x05]);
        self.alu(ALU_CMP, Op::Reg(RAX), Op::Imm(!4095u64));
        let jb = self.code.len();
        self.emit(&[0x72, 0]);
        self.rm(true, &[0xd1], 5, Op::Reg(RSI));
        self.alu(ALU_CMP, Op::Reg(RSI), Op::Imm(ARENA_MINIMUM));
        let back = self.code.len();
        self.emit(&[0x73, (loop_pos as isize - (back as isize + 2)) as i8 as u8]);
        self.load_imm(RDI, ALLOC_TRAP_CODE);
        self.load_imm(RAX, X86_EXIT_GROUP);
        self.emit(&[0x0f, 0x05]);
        let ok = self.code.len();
        self.code[jb + 1] = (ok - (jb + 2)) as u8;
        self.mov(Op::Reg(R15), Op::Reg(RAX));
        self.lea(R14, RAX, Some(RSI), 1, 0);
    }

    fn install_stack_guard(&mut self) {
        let ibt = self.env.cpu.contains(Features::IBT);
        let skip = 12u8 + if ibt { ENDBR64.len() as u8 } else { 0 };
        self.emit(&[0xeb, skip]);
        let handler = self.code.len();
        if ibt {
            self.emit(&ENDBR64);
        }
        self.load_imm(RDI, STACK_OVERFLOW_EXIT_CODE);
        self.load_imm(RAX, X86_EXIT_GROUP);
        self.emit(&[0x0f, 0x05]);

        self.load_imm(RDI, 0);
        self.load_imm(RSI, ALT_STACK_BYTES);
        self.load_imm(RDX, MMAP_PROT);
        self.load_imm(R10, MMAP_ANON_FLAGS);
        self.load_imm(R8, u64::MAX);
        self.load_imm(R9, 0);
        self.load_imm(RAX, 9);
        self.emit(&[0x0f, 0x05]);
        self.alu(ALU_CMP, Op::Reg(RAX), Op::Imm(!4095u64));
        self.emit(&[0x72, 12]);
        self.load_imm(RDI, ALLOC_TRAP_CODE);
        self.load_imm(RAX, X86_EXIT_GROUP);
        self.emit(&[0x0f, 0x05]);

        // stack_t {ss_sp, ss_flags, ss_size}
        self.code.push(0x68);
        self.emit32(ALT_STACK_BYTES as u32);
        self.emit(&[0x6a, 0, 0x50]);
        self.mov(Op::Reg(RDI), Op::Reg(RSP));
        self.load_imm(RSI, 0);
        self.load_imm(RAX, X86_SIGALTSTACK);
        self.emit(&[0x0f, 0x05]);

        // struct sigaction {handler, flags, restorer, mask}
        self.emit(&[0x6a, 0, 0x48, 0x8d, 0x0d]);
        let rel = handler as i32 - (self.code.len() as i32 + 4);
        self.emit32(rel as u32);
        self.emit(&[0x51, 0x68]);
        self.emit32(SA_ONSTACK_RESTORER as u32);
        self.code.push(0x51);
        self.mov(Op::Reg(RSI), Op::Reg(RSP));
        self.load_imm(RDX, 0);
        self.load_imm(R10, 8);
        for sig in [SIG_SEGV, SIG_BUS] {
            self.load_imm(RDI, sig);
            self.load_imm(RAX, X86_RT_SIGACTION);
            self.emit(&[0x0f, 0x05]);
        }
        self.alu(ALU_ADD, Op::Reg(RSP), Op::Imm(56));
    }

    // --- Instructions ---

    fn branch_out(&mut self, cc: u8, target: &str) {
        self.frag.body = std::mem::take(&mut self.code);
        self.frag.calls = std::mem::take(&mut self.calls);
        self.frag.jumps = vec![Jump {
            cc,
            target: target.to_owned(),
            long: false,
        }];
        let finished = std::mem::take(&mut self.frag);
        self.frags.push(finished);
        self.frag = Fragment {
            label: format!("\x00{}", self.frags.len()),
            ..Fragment::default()
        };
    }

    fn scaled_add(&mut self, shl: &Inst, add: &Inst) -> bool {
        let (Value::VReg(dst), Value::VReg(a), Value::Imm(k)) = (shl.dst, shl.a, shl.b) else {
            return false;
        };
        if shl.op != Opcode::Shl || add.op != Opcode::Add || !(1..=3).contains(&k) || add.dst != shl.dst
        {
            return false;
        }
        if dst >= XMM0_COLOR || a >= XMM0_COLOR {
            return false;
        }
        let other = if add.a == shl.dst {
            add.b
        } else if add.b == shl.dst {
            add.a
        } else {
            return false;
        };
        let Value::VReg(o) = other else {
            return false;
        };
        if o == dst || o >= XMM0_COLOR {
            return false;
        }
        self.lea(dst as u8, o as u8, Some(a as u8), 1u8 << k, 0);
        true
    }

    fn instruction(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let dst = self.operand(inst.dst)?;
        let a = self.operand(inst.a)?;
        let b = self.operand(inst.b)?;
        match inst.op {
            Opcode::Mov => self.mov(dst, a),
            Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FSqrt
            | Opcode::FEq
            | Opcode::FNe
            | Opcode::FLt
            | Opcode::FLe
            | Opcode::IntToFloat
            | Opcode::FloatToInt => self.float_op(inst.op, dst, a, b),
            Opcode::Add => self.add(dst, a, b),
            Opcode::Sub => self.sub(dst, a, b),
            Opcode::And => self.bitwise(ALU_AND, dst, a, b),
            Opcode::Or => self.bitwise(ALU_OR, dst, a, b),
            Opcode::Xor => self.bitwise(ALU_XOR, dst, a, b),
            Opcode::Mul => self.mul(dst, a, b),
            Opcode::MulHi => self.mul_hi(5, dst, a, b),
            Opcode::UMulHi => self.mul_hi(4, dst, a, b),
            Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => {
                self.checked(inst.op, dst, a, b)
            }
            Opcode::Div | Opcode::Mod => self.div_mod(inst.op == Opcode::Div, dst, a, b),
            Opcode::Shl => self.shift(4, dst, a, b),
            Opcode::Sar => self.shift(7, dst, a, b),
            Opcode::Popcnt | Opcode::Clz | Opcode::Ctz => self.bit_count(inst.op, dst, a)?,
            Opcode::AndNot => self.and_not(dst, a, b)?,
            Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe => {
                let cond = Cond::of_set_op(inst.op).unwrap();
                self.set(cond, dst, a, b);
            }
            Opcode::Select => {
                let c = self.operand(inst.c)?;
                let d = self.operand(inst.d)?;
                self.select_value(inst.cmp, dst, a, b, c, d);
            }
            Opcode::Call => self.call(inst, dst)?,
            Opcode::Argv => {
                if let Op::Reg(r) = dst {
                    self.lea(r, RSP, None, 1, self.frame as i32);
                } else {
                    self.lea(R10, RSP, None, 1, self.frame as i32);
                    self.mov(dst, Op::Reg(R10));
                }
            }
            Opcode::Alloc => self.alloc(dst, a),
            Opcode::Load => {
                let (base, index, disp) = self.element(a, b)?;
                match dst {
                    Op::Reg(r) => self.mem_inst(0x8b, r, base, index, 8, disp),
                    Op::Xmm(x) => {
                        self.code.push(0x66);
                        self.mem_inst(0x0f6e, x, base, index, 8, disp);
                    }
                    _ => {
                        self.mem_inst(0x8b, R11, base, index, 8, disp);
                        self.mov(dst, Op::Reg(R11));
                    }
                }
            }
            Opcode::Store => {
                let c = self.operand(inst.c)?;
                if matches!(b, Op::Mem(_)) {
                    self.mem_addr(a, b)?;
                    self.store_r10(c);
                } else {
                    let (base, index, disp) = self.element(a, b)?;
                    match c {
                        Op::Xmm(x) => {
                            self.code.push(0x66);
                            self.mem_inst(0x0f7e, x, base, index, 8, disp);
                        }
                        Op::Imm(v) if fits_i32(v) => {
                            self.mem_inst(0xc7, 0, base, index, 8, disp);
                            self.emit32(v as u32);
                        }
                        _ => {
                            let r = self.in_reg(c, R11);
                            self.mem_inst(0x89, r, base, index, 8, disp);
                        }
                    }
                }
            }
            Opcode::StoreByte => {
                let c = self.operand(inst.c)?;
                let base = self.in_reg(a, R10);
                if let Op::Imm(v) = b {
                    self.lea(R10, base, None, 1, v as i32);
                } else {
                    let idx = self.in_reg(b, R11);
                    self.lea(R10, base, Some(idx), 1, 0);
                }
                let v = self.in_reg(c, R11);
                self.emit(&[
                    rex_byte(false, v, 0, R10) | 0x40,
                    0x88,
                    ((v & 7) << 3) | (R10 & 7),
                ]);
            }
            Opcode::LoadByte => {
                let base = self.in_reg(a, R10);
                if let Op::Imm(v) = b {
                    self.lea(R10, base, None, 1, v as i32);
                } else {
                    let idx = self.in_reg(b, R11);
                    self.lea(R10, base, Some(idx), 1, 0);
                }
                self.emit(&[0x45, 0x0f, 0xb6, 0x12]); // movzx r10d, byte [r10]
                self.mov(dst, Op::Reg(R10));
            }
            Opcode::Sys => self.sys(inst, dst)?,
            Opcode::ProfileBase => self.mov(dst, Op::Reg(R13)),
            Opcode::DataAddr => self.data_addr(&inst.target, dst),
            Opcode::FuncAddr => self.func_addr(&inst.target, dst),
            Opcode::CallIndirect => self.call_indirect(inst, dst)?,
            Opcode::Atomic => self.atomic(inst, dst)?,
            Opcode::Spawn => self.spawn(inst)?,
            Opcode::Join => self.join(inst, dst)?,
            Opcode::Fence => {
                if inst.target == hi_mir::FENCE_IO {
                    self.calls.push(Patch {
                        at: self.code.len(),
                        target: String::new(),
                        data: false,
                        addr: false,
                        indirect: false,
                        device: true,
                    });
                }
                self.emit(&[0x0f, 0xae, 0xf0]); // mfence
            }
            Opcode::MMIORead => self.mmio_read(inst, dst, a),
            Opcode::MMIOWrite => {
                let c = self.operand(inst.c)?;
                self.mmio_write(inst, a, c);
            }
            Opcode::Prefetch => {
                if let Op::Imm(v) = b {
                    let d = (v as i64).wrapping_mul(8);
                    if d != (d as i32) as i64 {
                        return Ok(());
                    }
                }
                self.mem_addr(a, b)?;
                self.emit(&[0x41, 0x0f, 0x18, 0x0a]); // prefetcht0 [r10]
            }
            Opcode::Vector => self.vector(inst)?,
            Opcode::HeapMark => self.mov(dst, Op::Reg(R15)),
            Opcode::HeapReset => self.mov(Op::Reg(R15), a),
            Opcode::LoadParam => {
                return Err(EncodeError::enc("parameter load outside entry block head"));
            }
            Opcode::Phi => return Err(EncodeError::enc("phi reached x86-64 encoder")),
            other => {
                return Err(EncodeError::enc(format!(
                    "unsupported x86-64 opcode {other}"
                )));
            }
        }
        Ok(())
    }

    fn add(&mut self, dst: Op, mut a: Op, mut b: Op) {
        if matches!(a, Op::Imm(_)) && !matches!(b, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        if let Op::Reg(dr) = dst {
            if a.same_loc(dst) {
                self.alu(ALU_ADD, dst, b);
            } else if b.same_loc(dst) {
                self.alu(ALU_ADD, dst, a);
            } else if let (Op::Reg(ar), Op::Reg(br)) = (a, b) {
                self.lea(dr, ar, Some(br), 1, 0);
            } else if let (Op::Reg(ar), Op::Imm(v)) = (a, b)
                && fits_i32(v)
            {
                self.lea(dr, ar, None, 1, v as i32);
            } else {
                self.mov(dst, a);
                self.alu(ALU_ADD, dst, b);
            }
        } else if matches!(dst, Op::Mem(_))
            && a.same_loc(dst)
            && (matches!(b, Op::Reg(_)) || b.is_imm32())
        {
            self.alu(ALU_ADD, dst, b);
        } else {
            let r = self.in_reg(a, R11);
            if r != R11 {
                self.mov(Op::Reg(R11), a);
            }
            self.alu(ALU_ADD, Op::Reg(R11), b);
            self.mov(dst, Op::Reg(R11));
        }
    }

    fn sub(&mut self, dst: Op, a: Op, b: Op) {
        if let Op::Reg(dr) = dst {
            if a.same_loc(dst) {
                self.alu(ALU_SUB, dst, b);
            } else if b.same_loc(dst) {
                self.rm(true, &[0xf7], 3, dst); // neg dst
                if !matches!(a, Op::Imm(0)) {
                    self.alu(ALU_ADD, dst, a);
                }
            } else if let (Op::Reg(ar), Op::Imm(v)) = (a, b)
                && fits_i32(v)
                && fits_i32(v.wrapping_neg())
            {
                self.lea(dr, ar, None, 1, v.wrapping_neg() as i32);
            } else {
                self.mov(dst, a);
                self.alu(ALU_SUB, dst, b);
            }
        } else if matches!(dst, Op::Mem(_))
            && a.same_loc(dst)
            && (matches!(b, Op::Reg(_)) || b.is_imm32())
        {
            self.alu(ALU_SUB, dst, b);
        } else {
            self.mov(Op::Reg(R11), a);
            self.alu(ALU_SUB, Op::Reg(R11), b);
            self.mov(dst, Op::Reg(R11));
        }
    }

    fn bitwise(&mut self, digit: u8, dst: Op, mut a: Op, mut b: Op) {
        if matches!(a, Op::Imm(_)) && !matches!(b, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        if a.same_loc(dst) && (matches!(dst, Op::Reg(_)) || matches!(b, Op::Reg(_)) || b.is_imm32())
        {
            self.alu(digit, dst, b);
        } else if matches!(dst, Op::Reg(_)) && b.same_loc(dst) {
            self.alu(digit, dst, a);
        } else if matches!(dst, Op::Reg(_)) {
            self.mov(dst, a);
            self.alu(digit, dst, b);
        } else {
            self.mov(Op::Reg(R11), a);
            self.alu(digit, Op::Reg(R11), b);
            self.mov(dst, Op::Reg(R11));
        }
    }

    fn mul(&mut self, dst: Op, mut a: Op, mut b: Op) {
        if matches!(a, Op::Imm(_)) && !matches!(b, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R11,
        };
        if let Op::Imm(v) = b
            && fits_i32(v)
            && !matches!(a, Op::Imm(_))
        {
            if fits_i8(v) {
                self.rm(true, &[0x6b], r, a);
                self.code.push(v as u8);
            } else {
                self.rm(true, &[0x69], r, a);
                self.emit32(v as u32);
            }
        } else if a.is_reg(r) {
            self.imul_rm(r, b);
        } else if b.is_reg(r) {
            self.imul_rm(r, a);
        } else {
            self.mov(Op::Reg(r), a);
            self.imul_rm(r, b);
        }
        self.mov(dst, Op::Reg(r));
    }

    fn imul_rm(&mut self, r: u8, mut src: Op) {
        if let Op::Imm(v) = src {
            let s = if r == R11 { R10 } else { R11 };
            self.load_imm(s, v);
            src = Op::Reg(s);
        }
        self.rm(true, &[0x0f, 0xaf], r, src);
    }

    fn mul_hi(&mut self, digit: u8, dst: Op, mut a: Op, mut b: Op) {
        if b.is_reg(RAX) {
            std::mem::swap(&mut a, &mut b);
        }
        if let Op::Imm(v) = b {
            self.load_imm(R11, v);
            b = Op::Reg(R11);
        }
        self.mov(Op::Reg(RAX), a);
        self.rm(true, &[0xf7], digit, b);
        self.mov(dst, Op::Reg(RDX));
    }

    fn checked(&mut self, op: Opcode, dst: Op, mut a: Op, mut b: Op) {
        if op != Opcode::SubChecked && matches!(a, Op::Imm(_)) && !matches!(b, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        let mut r = match dst {
            Op::Reg(dr) => dr,
            _ => R11,
        };
        if Op::Reg(r).same_loc(a) {
            // already in place
        } else if op != Opcode::SubChecked && Op::Reg(r).same_loc(b) {
            std::mem::swap(&mut a, &mut b);
        } else if Op::Reg(r).same_loc(b) {
            r = R11;
            self.mov(Op::Reg(r), a);
        } else if op == Opcode::MulChecked && b.is_imm32() && !matches!(a, Op::Imm(_)) {
            // 3-operand imul
        } else {
            self.mov(Op::Reg(r), a);
            a = Op::Reg(r);
        }
        match op {
            Opcode::AddChecked => self.alu(ALU_ADD, Op::Reg(r), b),
            Opcode::SubChecked => self.alu(ALU_SUB, Op::Reg(r), b),
            _ => {
                if let Op::Imm(v) = b
                    && fits_i32(v)
                {
                    if fits_i8(v) {
                        self.rm(true, &[0x6b], r, a);
                        self.code.push(v as u8);
                    } else {
                        self.rm(true, &[0x69], r, a);
                        self.emit32(v as u32);
                    }
                } else {
                    self.imul_rm(r, b);
                }
            }
        }
        self.branch_out(COND_OVERFLOW, OVERFLOW_LABEL);
        self.overflow_trap = true;
        self.mov(dst, Op::Reg(r));
    }

    fn div_mod(&mut self, quotient: bool, dst: Op, a: Op, mut b: Op) {
        if matches!(b, Op::Imm(_)) || b.is_reg(RAX) || b.is_reg(RDX) {
            self.mov(Op::Reg(R11), b);
            b = Op::Reg(R11);
        }
        self.mov(Op::Reg(RAX), a);
        self.emit(&[0x48, 0x99]); // cqo
        self.rm(true, &[0xf7], 7, b); // idiv r/m
        self.mov(dst, Op::Reg(if quotient { RAX } else { RDX }));
    }

    fn shift(&mut self, digit: u8, dst: Op, a: Op, b: Op) {
        if let Op::Imm(imm) = b {
            let count = (imm & 63) as u8;
            if let Op::Imm(av) = a {
                let op = if digit == 7 { Opcode::Sar } else { Opcode::Shl };
                let v = eval_op(op, av, imm).unwrap_or(0);
                self.mov(dst, Op::Imm(v));
                return;
            }
            if count == 0 {
                self.mov(dst, a);
                return;
            }
            if digit == 4
                && count == 1
                && let (Op::Reg(dr), Op::Reg(ar)) = (dst, a)
                && ar != dr
            {
                self.lea(dr, ar, Some(ar), 1, 0);
                return;
            }
            let target = if matches!(dst, Op::Mem(_)) && !a.same_loc(dst) {
                Op::Reg(R11)
            } else {
                dst
            };
            self.mov(target, a);
            if count == 1 {
                self.rm(true, &[0xd1], digit, target);
            } else {
                self.rm(true, &[0xc1], digit, target);
                self.code.push(count);
            }
            self.mov(dst, target);
            return;
        }
        if self.env.cpu.contains(Features::BMI2) {
            let count = self.in_reg(b, R10);
            let src = self.in_reg(a, R11);
            let t = match dst {
                Op::Reg(dr) => dr,
                _ => R11,
            };
            let pp = if digit == 7 { 2 } else { 1 };
            self.vex3(pp, 0xf7, t, count, src);
            self.mov(dst, Op::Reg(t));
            return;
        }
        if let Op::Reg(dr) = dst
            && dr != RCX
            && !b.is_reg(dr)
        {
            self.mov(dst, a);
            self.mov(Op::Reg(RCX), b);
            self.rm(true, &[0xd3], digit, dst);
            return;
        }
        self.mov(Op::Reg(R11), a);
        self.mov(Op::Reg(RCX), b);
        self.rm(true, &[0xd3], digit, Op::Reg(R11));
        self.mov(dst, Op::Reg(R11));
    }

    fn bit_count(&mut self, op: Opcode, dst: Op, a: Op) -> Result<(), EncodeError> {
        let src = self.in_reg(a, R10);
        let t = match dst {
            Op::Reg(dr) => dr,
            _ => R11,
        };
        match op {
            Opcode::Popcnt => {
                if !self.env.cpu.contains(Features::POPCNT) {
                    return Err(EncodeError::enc(
                        "x86-64: popcnt requires POPCNT CPU feature",
                    ));
                }
                self.code.push(0xf3);
                self.rm(true, &[0x0f, 0xb8], t, Op::Reg(src));
                self.mov(dst, Op::Reg(t));
            }
            Opcode::Clz if self.env.cpu.contains(Features::LZCNT) => {
                self.code.push(0xf3);
                self.rm(true, &[0x0f, 0xbd], t, Op::Reg(src));
                self.mov(dst, Op::Reg(t));
            }
            Opcode::Ctz if self.env.cpu.contains(Features::BMI1) => {
                self.code.push(0xf3);
                self.rm(true, &[0x0f, 0xbc], t, Op::Reg(src));
                self.mov(dst, Op::Reg(t));
            }
            Opcode::Clz => {
                self.rm(true, &[0x0f, 0xbd], R11, Op::Reg(src));
                self.load_imm_keep_flags(R10, u64::MAX);
                self.rm(true, &[0x0f, 0x44], R11, Op::Reg(R10));
                self.load_imm_keep_flags(R10, 63);
                self.alu(ALU_SUB, Op::Reg(R10), Op::Reg(R11));
                self.mov(dst, Op::Reg(R10));
            }
            _ => {
                self.rm(true, &[0x0f, 0xbc], R11, Op::Reg(src));
                self.load_imm_keep_flags(R10, 64);
                self.rm(true, &[0x0f, 0x44], R11, Op::Reg(R10));
                self.mov(dst, Op::Reg(R11));
            }
        }
        Ok(())
    }

    fn and_not(&mut self, dst: Op, a: Op, b: Op) -> Result<(), EncodeError> {
        if !self.env.cpu.contains(Features::BMI1) {
            return Err(EncodeError::enc(
                "x86-64: andn requires BMI1 CPU feature",
            ));
        }
        let x = self.in_reg(a, R10);
        let y = self.in_reg(b, R11);
        let t = match dst {
            Op::Reg(dr) => dr,
            _ => R11,
        };
        self.vex3(0, 0xf2, t, y, x);
        self.mov(dst, Op::Reg(t));
        Ok(())
    }

    fn set(&mut self, mut cond: Cond, dst: Op, mut a: Op, mut b: Op) {
        if let (Op::Imm(av), Op::Imm(bv)) = (a, b) {
            let v = u64::from(cond.holds(av, bv));
            self.mov(dst, Op::Imm(v));
            return;
        }
        if matches!(a, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
            cond = cond.swapped();
        }
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R10,
        };
        let clear_first = !Op::Reg(r).same_loc(a) && !Op::Reg(r).same_loc(b);
        if clear_first {
            self.load_imm(r, 0);
        }
        self.compare(a, b);
        self.byte_rm(&[0x0f, 0x90 | cond_code(cond)], 0, Op::Reg(r));
        if !clear_first {
            self.byte_rm(&[0x0f, 0xb6], r, Op::Reg(r));
        }
        self.mov(dst, Op::Reg(r));
    }

    fn select_value(&mut self, mut cond: Cond, dst: Op, mut a: Op, mut b: Op, c: Op, d: Op) {
        if cond == Cond::NZ {
            b = Op::Imm(0);
        }
        if let (Op::Imm(av), Op::Imm(bv)) = (a, b) {
            self.mov(dst, if cond.holds(av, bv) { c } else { d });
            return;
        }
        if matches!(a, Op::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
            cond = cond.swapped();
        }
        if matches!(cond, Cond::TestZ | Cond::TestNZ) {
            self.test_bits(a, b);
        } else if matches!(a, Op::Mem(_)) && b == Op::Imm(0) {
            self.alu(ALU_CMP, a, b);
        } else {
            self.compare(a, b);
        }
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R10,
        };
        let cc = cond_code(cond);
        if c.is_reg(r) {
            let src = if let Op::Imm(v) = d {
                self.load_imm_keep_flags(R11, v);
                Op::Reg(R11)
            } else {
                d
            };
            self.rm(true, &[0x0f, 0x40 | (cc ^ 1)], r, src);
        } else if d.is_reg(r) {
            let src = if let Op::Imm(v) = c {
                self.load_imm_keep_flags(R11, v);
                Op::Reg(R11)
            } else {
                c
            };
            self.rm(true, &[0x0f, 0x40 | cc], r, src);
        } else {
            if let Op::Imm(v) = d {
                self.load_imm_keep_flags(r, v);
            } else {
                self.mov(Op::Reg(r), d);
            }
            let src = if let Op::Imm(v) = c {
                self.load_imm_keep_flags(R11, v);
                Op::Reg(R11)
            } else {
                c
            };
            self.rm(true, &[0x0f, 0x40 | cc], r, src);
        }
        if matches!(dst, Op::Mem(_)) {
            self.mov(dst, Op::Reg(r));
        }
    }

    // --- Scalar Floating Point (SSE2) ---

    fn float_op(&mut self, op: Opcode, dst: Op, mut a: Op, mut b: Op) {
        let xmm_out = |d: Op| match d {
            Op::Xmm(x) => x,
            _ => XMM15,
        };
        match op {
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
                let code = match op {
                    Opcode::FAdd => 0x58,
                    Opcode::FSub => 0x5c,
                    Opcode::FMul => 0x59,
                    _ => 0x5e,
                };
                let mut out = xmm_out(dst);
                if b == Op::Xmm(out) && a != Op::Xmm(out) {
                    if matches!(op, Opcode::FAdd | Opcode::FMul) {
                        std::mem::swap(&mut a, &mut b);
                    } else {
                        out = XMM15;
                    }
                }
                self.xmm_load(out, a);
                let src = self.xmm_source(b, XMM14);
                self.sse(0xf2, code, out, src);
                self.xmm_store(dst, out);
            }
            Opcode::FSqrt => {
                let out = xmm_out(dst);
                let src = self.xmm_source(a, XMM14);
                self.sse(0xf2, 0x51, out, src);
                self.xmm_store(dst, out);
            }
            Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => {
                let pred = match op {
                    Opcode::FEq => 0u8,
                    Opcode::FLt => 1,
                    Opcode::FLe => 2,
                    _ => 4,
                };
                self.xmm_load(XMM15, a);
                let src = self.xmm_source(b, XMM14);
                self.sse(0xf2, 0xc2, XMM15, src);
                self.code.push(pred);
                self.code.push(0x66);
                self.rm(true, &[0x0f, 0x7e], XMM15, Op::Reg(R10));
                self.alu(ALU_AND, Op::Reg(R10), Op::Imm(1));
                self.mov(dst, Op::Reg(R10));
            }
            Opcode::IntToFloat => {
                let src = if matches!(a, Op::Imm(_) | Op::Xmm(_)) {
                    Op::Reg(self.in_reg(a, R10))
                } else {
                    a
                };
                let out = xmm_out(dst);
                self.code.push(0x66);
                self.rm(false, &[0x0f, 0x57], out, Op::Reg(out));
                self.code.push(0xf2);
                self.rm(true, &[0x0f, 0x2a], out, src);
                self.xmm_store(dst, out);
            }
            Opcode::FloatToInt => self.float_to_int(dst, a),
            _ => {}
        }
    }

    fn float_to_int(&mut self, dst: Op, a: Op) {
        let x = match a {
            Op::Xmm(r) => r,
            _ => {
                self.xmm_load(XMM15, a);
                XMM15
            }
        };
        self.code.push(0xf2);
        self.rm(true, &[0x0f, 0x2c], R10, Op::Reg(x)); // cvttsd2si r10, x
        self.load_imm(R11, 1u64 << 63);
        self.alu(ALU_CMP, Op::Reg(R10), Op::Reg(R11));
        let jne = self.code.len();
        self.emit(&[0x75, 0]);
        self.code.push(0x66);
        self.rm(false, &[0x0f, 0x2e], x, Op::Reg(x)); // ucomisd x, x
        let jp = self.code.len();
        self.emit(&[0x7a, 0]);
        self.code.push(0x66);
        self.rm(false, &[0x0f, 0x57], XMM14, Op::Reg(XMM14));
        self.code.push(0x66);
        self.rm(false, &[0x0f, 0x2e], x, Op::Reg(XMM14));
        let jbe = self.code.len();
        self.emit(&[0x76, 0]);
        self.rm(true, &[0xff], 1, Op::Reg(R10)); // dec r10
        let jmp = self.code.len();
        self.emit(&[0xeb, 0]);
        let nan = self.code.len();
        self.rm(false, &[0x31], R10, Op::Reg(R10));
        let done = self.code.len();
        self.code[jne + 1] = (done - (jne + 2)) as u8;
        self.code[jp + 1] = (nan - (jp + 2)) as u8;
        self.code[jbe + 1] = (done - (jbe + 2)) as u8;
        self.code[jmp + 1] = (done - (jmp + 2)) as u8;
        self.mov(dst, Op::Reg(R10));
    }

    // --- Memory & Arena ---

    fn mem_addr(&mut self, base: Op, index: Op) -> Result<(), EncodeError> {
        let b = self.in_reg(base, R10);
        if let Op::Imm(imm) = index {
            let d = (imm as i64).wrapping_mul(8);
            if d != (d as i32) as i64 {
                return Err(EncodeError::enc(format!(
                    "array offset {} out of range",
                    imm as i64
                )));
            }
            self.lea(R10, b, None, 1, d as i32);
            return Ok(());
        }
        let i = self.in_reg(index, R11);
        self.lea(R10, b, Some(i), 8, 0);
        Ok(())
    }

    fn element(&mut self, base: Op, index: Op) -> Result<(u8, Option<u8>, i32), EncodeError> {
        let b = self.in_reg(base, R10);
        if let Op::Imm(imm) = index {
            let d = (imm as i64).wrapping_mul(8);
            if d != (d as i32) as i64 {
                return Err(EncodeError::enc(format!(
                    "array offset {} out of range",
                    imm as i64
                )));
            }
            return Ok((b, None, d as i32));
        }
        let i = self.in_reg(index, R11);
        Ok((b, Some(i), 0))
    }

    fn store_r10(&mut self, v: Op) {
        if let Op::Xmm(x) = v {
            self.emit(&[
                0x66,
                rex_byte(true, x, 0, R10),
                0x0f,
                0x7e,
                ((x & 7) << 3) | (R10 & 7),
            ]);
            return;
        }
        if let Op::Imm(imm) = v
            && fits_i32(imm)
        {
            self.emit(&[rex_byte(true, 0, 0, R10), 0xc7, R10 & 7]);
            self.emit32(imm as u32);
            return;
        }
        let r = self.in_reg(v, R11);
        self.emit(&[rex_byte(true, r, 0, R10), 0x89, ((r & 7) << 3) | (R10 & 7)]);
    }

    fn alloc(&mut self, dst: Op, words: Op) {
        self.mov(Op::Reg(R11), Op::Reg(R14));
        self.rm(true, &[0x29], R15, Op::Reg(R11)); // sub r11, r15
        self.rm(true, &[0xc1], 5, Op::Reg(R11)); // shr r11, 3
        self.code.push(3);
        let w = if matches!(words, Op::Mem(_)) || matches!(words, Op::Imm(v) if v > (1 << 27)) {
            self.mov(Op::Reg(R10), words);
            Op::Reg(R10)
        } else {
            words
        };
        if matches!(w, Op::Imm(_)) {
            self.alu(ALU_CMP, Op::Reg(R11), w);
        } else if let Op::Reg(wr) = w {
            self.rm(true, &[0x39], wr, Op::Reg(R11));
        }
        let jae = self.code.len();
        self.emit(&[0x73, 0]);
        self.flush_output();
        self.code.push(0xbf);
        self.emit32(ALLOC_TRAP_CODE as u32);
        self.halt();
        let ok = self.code.len();
        self.code[jae + 1] = (ok - (jae + 2)) as u8;
        match w {
            Op::Imm(v) => self.lea(R11, R15, None, 1, (v as i64 * 8) as i32),
            Op::Reg(wr) => self.lea(R11, R15, Some(wr), 8, 0),
            _ => {}
        }
        self.mov(dst, Op::Reg(R15));
        self.mov(Op::Reg(R15), Op::Reg(R11));
    }

    fn data_addr(&mut self, sym: &str, dst: Op) {
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R10,
        };
        self.lea_data(r, sym);
        if dst != Op::Reg(r) {
            self.mov(dst, Op::Reg(r));
        }
    }

    fn func_addr(&mut self, sym: &str, dst: Op) {
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R10,
        };
        self.emit(&[rex_byte(true, r, 0, 0), 0x8d, ((r & 7) << 3) | 0b101]);
        self.calls.push(Patch {
            at: self.code.len(),
            target: sym.to_owned(),
            data: false,
            addr: true,
            indirect: false,
            device: false,
        });
        self.emit32(0);
        if dst != Op::Reg(r) {
            self.mov(dst, Op::Reg(r));
        }
    }

    // --- Calls & Tail Calls ---

    fn place_arguments(&mut self, inst: &Inst, sig: &Signature) -> Result<(), EncodeError> {
        if sig.params.len() != inst.args.len() {
            return Err(EncodeError::enc(format!(
                "call to {:?} does not match signature",
                inst.target
            )));
        }
        let locs = self.rf.arg_locs(sig);
        for (i, &loc) in locs.iter().enumerate() {
            if loc < 0 {
                let src = self.operand(inst.args[i])?;
                self.mov_via(Op::Mem(8 * (-1 - loc)), src);
            }
        }
        let mut moves = Vec::new();
        for (i, &loc) in locs.iter().enumerate() {
            if loc >= 0 {
                let src = self.operand(inst.args[i])?;
                let dst = self.operand(Value::VReg(loc as u32))?;
                moves.push((dst, src));
            }
        }
        self.parallel_move(moves);
        Ok(())
    }

    fn call(&mut self, inst: &Inst, dst: Op) -> Result<(), EncodeError> {
        let Some(sig) = self.env.sigs.get(&inst.target).cloned() else {
            return Err(EncodeError::enc(format!(
                "call to unknown function {:?}",
                inst.target
            )));
        };
        self.place_arguments(inst, &sig)?;
        if sig.c.is_some() {
            self.c_call_before(&sig);
        }
        self.code.push(0xe8);
        self.calls.push(Patch {
            at: self.code.len(),
            target: inst.target.clone(),
            data: false,
            addr: false,
            indirect: false,
            device: false,
        });
        self.emit32(0);
        if sig.c.is_some() {
            self.c_call_after(&sig);
        }
        self.popped(&sig);
        let rc = self.rf.result_color(&sig);
        if rc >= 0 {
            let res = self.operand(Value::VReg(rc as u32))?;
            self.mov(dst, res);
        }
        Ok(())
    }

    fn call_indirect(&mut self, inst: &Inst, dst: Op) -> Result<(), EncodeError> {
        let sig = parse_indirect_sig(&inst.target)?;
        let code = self.operand(inst.a)?;
        if !matches!(code, Op::Reg(_) | Op::Mem(_)) {
            return Err(EncodeError::enc(format!("indirect call through {}", inst.a)));
        }
        self.place_arguments(inst, &sig)?;
        self.calls.push(Patch {
            at: self.code.len(),
            target: inst.target.clone(),
            data: false,
            addr: false,
            indirect: true,
            device: false,
        });
        self.rm(false, &[0xff], 2, code); // call r/m64
        self.popped(&sig);
        let rc = self.rf.result_color(&sig);
        if rc >= 0 {
            let res = self.operand(Value::VReg(rc as u32))?;
            self.mov(dst, res);
        }
        Ok(())
    }

    fn tail_call(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let Some(sig) = call_sig(&self.env.sigs, inst) else {
            return Err(EncodeError::enc(format!(
                "tail call to {:?} lacks signature",
                inst.target
            )));
        };
        let code = if inst.op == Opcode::CallIndirect {
            let op = self.operand(inst.a)?;
            if !matches!(op, Op::Reg(_) | Op::Mem(_)) {
                return Err(EncodeError::enc(format!(
                    "indirect tail call through {}",
                    inst.a
                )));
            }
            Some(op)
        } else {
            None
        };
        self.place_arguments(inst, &sig)?;
        if let Some(c) = code {
            self.mov(Op::Reg(RAX), c);
        }
        let pops = 8 * self.rf.popped(&sig);
        if self.pop_bytes != 0 || pops != 0 {
            self.tail_shuffle(self.rf.stack_args(&sig), pops);
        } else {
            self.epilogue();
        }
        if inst.op == Opcode::CallIndirect {
            self.calls.push(Patch {
                at: self.code.len(),
                target: inst.target.clone(),
                data: false,
                addr: false,
                indirect: true,
                device: false,
            });
            self.rm(false, &[0xff], 4, Op::Reg(RAX)); // jmp rax
        } else {
            self.code.push(0xe9);
            self.calls.push(Patch {
                at: self.code.len(),
                target: inst.target.clone(),
                data: false,
                addr: false,
                indirect: false,
                device: false,
            });
            self.emit32(0);
        }
        Ok(())
    }

    fn tail_shuffle(&mut self, words: usize, pops: usize) {
        let s = self.frame + 8 * self.saved.len();
        let shift = s + self.pop_bytes - pops;
        self.rm(true, &[0x8b], R11, Op::Mem(s as i32));
        let saved = self.saved.clone();
        for (i, &r) in saved.iter().enumerate() {
            self.rm(
                true,
                &[0x8b],
                r,
                Op::Mem((self.frame + 8 * (saved.len() - 1 - i)) as i32),
            );
        }
        for j in (0..words).rev() {
            self.rm(true, &[0x8b], R10, Op::Mem((8 * j) as i32));
            self.rm(true, &[0x89], R10, Op::Mem((shift + 8 + 8 * j) as i32));
        }
        self.rm(true, &[0x89], R11, Op::Mem(shift as i32));
        self.alu(ALU_ADD, Op::Reg(RSP), Op::Imm(shift as u64));
    }

    // --- Syscall, Atomics, Threads, MMIO ---

    fn sys(&mut self, inst: &Inst, dst: Op) -> Result<(), EncodeError> {
        if self.env.freestanding {
            match inst.target.as_str() {
                "write" => {
                    let mut moves = Vec::with_capacity(inst.args.len());
                    for (i, &arg) in inst.args.iter().enumerate() {
                        let src = self.operand(arg)?;
                        moves.push((Op::Reg(self.rf.arg_color[i] as u8), src));
                    }
                    self.parallel_move(moves);
                    self.code.push(0xe8);
                    self.calls.push(Patch {
                        at: self.code.len(),
                        target: RT_WRITE.to_owned(),
                        data: false,
                        addr: false,
                        indirect: false,
                        device: false,
                    });
                    self.emit32(0);
                    self.mov(dst, Op::Reg(RAX));
                    return Ok(());
                }
                "futex_wait" | "futex_wake" | "mbind" => {
                    self.mov(dst, Op::Imm(0));
                    return Ok(());
                }
                other => {
                    return Err(EncodeError::enc(format!(
                        "freestanding target does not support syscall {other}"
                    )));
                }
            }
        }
        let call = linux_syscall(&inst.target, hi_mir::Target::X86_64)?;
        let mut moves = Vec::new();
        for (i, arg) in call.args.iter().enumerate() {
            if arg.operand >= 0 {
                let src = self.operand(inst.args[arg.operand as usize])?;
                moves.push((Op::Reg(X86_SYS_REGS[i]), src));
            }
        }
        self.parallel_move(moves);
        for (i, arg) in call.args.iter().enumerate() {
            if arg.operand < 0 {
                self.load_imm(X86_SYS_REGS[i], arg.value);
            }
        }
        self.load_imm(RAX, call.number);
        self.emit(&[0x0f, 0x05]);
        self.mov(dst, Op::Reg(RAX));
        Ok(())
    }

    fn atomic(&mut self, inst: &Inst, dst: Op) -> Result<(), EncodeError> {
        let base = self.operand(inst.args[0])?;
        let idx = self.operand(inst.args[1])?;
        self.mem_addr(base, idx)?;
        let m0 = R10 & 7;
        match inst.target.as_str() {
            hi_mir::ATOMIC_GET => {
                self.emit(&[rex_byte(true, R11, 0, R10), 0x8b, m0 | ((R11 & 7) << 3)]);
            }
            hi_mir::ATOMIC_SET => {
                let v = self.operand(inst.args[2])?;
                self.mov(Op::Reg(R11), v);
                self.emit(&[rex_byte(true, R11, 0, R10), 0x87, m0 | ((R11 & 7) << 3)]);
            }
            hi_mir::ATOMIC_ADD => {
                let v = self.operand(inst.args[2])?;
                self.mov(Op::Reg(R11), v);
                self.emit(&[
                    0xf0,
                    rex_byte(true, R11, 0, R10),
                    0x0f,
                    0xc1,
                    m0 | ((R11 & 7) << 3),
                ]);
            }
            hi_mir::ATOMIC_CAS => {
                let exp = self.operand(inst.args[2])?;
                let nv = self.operand(inst.args[3])?;
                self.mov(Op::Reg(RAX), exp);
                self.mov(Op::Reg(R11), nv);
                self.emit(&[
                    0xf0,
                    rex_byte(true, R11, 0, R10),
                    0x0f,
                    0xb1,
                    m0 | ((R11 & 7) << 3),
                ]);
                self.mov(Op::Reg(R11), Op::Reg(RAX));
            }
            other => return Err(EncodeError::enc(format!("unknown atomic {other:?}"))),
        }
        self.mov(dst, Op::Reg(R11));
        Ok(())
    }

    fn spawn(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.mov(Op::Reg(R11), task);
        self.emit(&[0x41, 0x53]); // push r11
        self.load_imm(RDI, 0);
        self.load_imm(RSI, THREAD_STACK_BYTES);
        self.load_imm(RDX, MMAP_PROT);
        self.load_imm(R10, MMAP_FLAGS);
        self.load_imm(R8, u64::MAX);
        self.load_imm(R9, 0);
        self.load_imm(RAX, 9);
        self.emit(&[0x0f, 0x05]);
        self.code.push(0x5a); // pop rdx
        self.alu(ALU_CMP, Op::Reg(RAX), Op::Imm(!4095u64));
        let fail_map = self.code.len();
        self.emit(&[0x0f, 0x83, 0, 0, 0, 0]);
        self.lea(RSI, RAX, None, 1, THREAD_STACK_BYTES as i32);
        let mut flags = CLONE_FLAGS;
        if self.env.thread_areas {
            self.thread_area();
            flags |= CLONE_SET_TLS;
        }
        self.mov(Op::Reg(R10), Op::Reg(RDX));
        self.load_imm(RDI, flags);
        if !self.env.thread_areas {
            self.load_imm(R8, 0);
        }
        self.load_imm(RAX, 56); // clone
        self.emit(&[0x0f, 0x05]);
        self.rm(true, &[0x85], RAX, Op::Reg(RAX));
        let fail_clone = self.code.len();
        self.emit(&[0x0f, 0x88, 0, 0, 0, 0]);
        let parent = self.code.len();
        self.emit(&[0x0f, 0x85, 0, 0, 0, 0]);
        // Child
        self.mov(Op::Reg(RBX), Op::Reg(R10));
        self.map_arena();
        self.emit(&[0x48, 0x8b, 0x7b, 16, 0x48, 0x8b, 0x73, 24, 0xe8]);
        self.calls.push(Patch {
            at: self.code.len(),
            target: inst.target.clone(),
            data: false,
            addr: false,
            indirect: false,
            device: false,
        });
        self.emit32(0);
        self.emit(&[0x48, 0x89, 0x43, 8]);
        self.load_imm(RDI, 0);
        self.load_imm(RAX, X86_EXIT_THREAD);
        self.emit(&[0x0f, 0x05]);
        let fail = self.code.len();
        self.load_imm(RDI, ALLOC_TRAP_CODE);
        self.load_imm(RAX, X86_EXIT_GROUP);
        self.emit(&[0x0f, 0x05]);
        let done = self.code.len();
        put_rel32(&mut self.code[fail_map + 2..], fail as isize - (fail_map as isize + 6));
        put_rel32(
            &mut self.code[fail_clone + 2..],
            fail as isize - (fail_clone as isize + 6),
        );
        put_rel32(&mut self.code[parent + 2..], done as isize - (parent as isize + 6));
        Ok(())
    }

    fn thread_area(&mut self) {
        self.lea_data(R9, "__hi_tls_area");
        self.lea_data(RCX, "__hi_tls_area_end");
        self.emit(&[0x4c, 0x29, 0xc9, 0x48, 0x29, 0xce, 0x48, 0x81, 0xe6, 0x00, 0xf0, 0xff, 0xff]);
        self.lea_data(R8, "__hi_tls_block");
        self.emit(&[0x4d, 0x29, 0xc8, 0x49, 0x01, 0xf0]);
        self.lea_data(R10, "__hi_tls_image");
        self.lea_data(R11, "__hi_tls_image_end");
        let loop_pos = self.code.len();
        self.emit(&[0x4d, 0x39, 0xda]);
        let jae = self.code.len();
        self.emit(&[0x73, 0]);
        self.emit(&[
            0x41, 0x0f, 0xb6, 0x02, 0x41, 0x88, 0x00, 0x49, 0xff, 0xc2, 0x49, 0xff, 0xc0,
        ]);
        let rel = loop_pos as isize - (self.code.len() as isize + 2);
        self.emit(&[0xeb, rel as i8 as u8]);
        let end = self.code.len();
        self.code[jae + 1] = (end - (jae + 2)) as u8;
        self.lea_data(R8, "__hi_tls_tp");
        self.emit(&[
            0x49, 0x8b, 0x40, 0x28, 0x4d, 0x29, 0xc8, 0x49, 0x01, 0xf0, 0x4d, 0x89, 0x00, 0x49,
            0x89, 0x40, 0x28,
        ]);
    }

    fn join(&mut self, inst: &Inst, dst: Op) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.mov(Op::Reg(RDI), task);
        let loop_pos = self.code.len();
        self.emit(&[0x8b, 0x17]); // mov edx, [rdi]
        self.rm(false, &[0x85], RDX, Op::Reg(RDX));
        let jz = self.code.len();
        self.emit(&[0x74, 0]);
        self.load_imm(RSI, FUTEX_WAIT);
        self.load_imm(R10, 0);
        self.load_imm(RAX, 202); // futex
        self.emit(&[0x0f, 0x05]);
        let back = self.code.len();
        self.emit(&[0xeb, (loop_pos as isize - (back as isize + 2)) as i8 as u8]);
        let done = self.code.len();
        self.code[jz + 1] = (done - (jz + 2)) as u8;
        self.emit(&[0x48, 0x8b, 0x47, 8]); // mov rax, [rdi+8]
        self.mov(dst, Op::Reg(RAX));
        Ok(())
    }

    fn mmio_read(&mut self, inst: &Inst, dst: Op, a: Op) {
        self.mov(Op::Reg(R10), a);
        let r = match dst {
            Op::Reg(dr) => dr,
            _ => R11,
        };
        let modrm = ((r & 7) << 3) | (R10 & 7);
        self.calls.push(Patch {
            at: self.code.len(),
            target: String::new(),
            data: false,
            addr: false,
            indirect: false,
            device: true,
        });
        match inst.b.as_imm().unwrap_or(8) {
            1 => self.emit(&[rex_byte(false, r, 0, R10), 0x0f, 0xb6, modrm]),
            2 => self.emit(&[rex_byte(false, r, 0, R10), 0x0f, 0xb7, modrm]),
            4 => self.emit(&[rex_byte(false, r, 0, R10), 0x8b, modrm]),
            _ => self.emit(&[rex_byte(true, r, 0, R10), 0x8b, modrm]),
        }
        if !matches!(dst, Op::Reg(_)) {
            self.mov(dst, Op::Reg(r));
        }
    }

    fn mmio_write(&mut self, inst: &Inst, a: Op, c: Op) {
        let v = self.in_reg(c, R11);
        self.mov(Op::Reg(R10), a);
        let modrm = ((v & 7) << 3) | (R10 & 7);
        self.calls.push(Patch {
            at: self.code.len(),
            target: String::new(),
            data: false,
            addr: false,
            indirect: false,
            device: true,
        });
        match inst.b.as_imm().unwrap_or(8) {
            1 => self.emit(&[rex_byte(false, v, 0, R10), 0x88, modrm]),
            2 => self.emit(&[0x66, rex_byte(false, v, 0, R10), 0x89, modrm]),
            4 => self.emit(&[rex_byte(false, v, 0, R10), 0x89, modrm]),
            _ => self.emit(&[rex_byte(true, v, 0, R10), 0x89, modrm]),
        }
    }

    // --- Vector Loops (SSE2 & AVX2) ---

    fn vector(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let prog = parse_vector_program(&inst.target)?;
        let dst = self.operand(inst.a)?;
        let src1 = self.operand(inst.b)?;
        let src2 = self.operand(inst.c)?;
        let count = self.operand(inst.d)?;
        let mut others = vec![dst, src2];
        if prog.strides != [1, 1] {
            others.push(Op::Xmm(15));
        }
        let args = self.vector_args(&inst.args, &others)?;
        if let Some(fd) = prog.fold() {
            return self.vector_fold(inst, fd, &prog, &args, dst, src1, src2, count);
        }
        if self.env.cpu.contains(Features::AVX2) {
            return self.vector_avx2(inst, &prog, &args, dst, src1, src2, count);
        }
        if prog.strides != [1, 1] {
            return Err(EncodeError::enc(format!(
                "vector {:?}: strided sources require AVX2",
                inst.target
            )));
        }
        let red = prog.reduction();
        if let Some(r) = red {
            if r == "and" {
                self.emit(&[0x66, 0x0f, 0x76, 0xed]); // pcmpeqd xmm5, xmm5
            } else {
                self.emit(&[0x66, 0x0f, 0xef, 0xed]); // pxor xmm5, xmm5
            }
        }
        self.mov(Op::Reg(R10), count);
        self.rm(true, &[0xc1], 4, Op::Reg(R10));
        self.code.push(3);
        let jz = self.code.len();
        self.emit(&[0x0f, 0x84, 0, 0, 0, 0]);
        if prog.uses_c() {
            let c = self.in_reg(src2, R11);
            self.emit(&[
                0x66,
                rex_byte(true, 2, 0, c),
                0x0f,
                0x6e,
                0xc0 | (2 << 3) | (c & 7),
                0x66,
                0x0f,
                0x6c,
                0xd2,
            ]);
        }
        let loop_pos = self.code.len();
        self.alu(ALU_SUB, Op::Reg(R10), Op::Imm(16));
        if prog.kind != "fill" {
            self.sse_vec_mem(0x6f, 0, src1);
        }
        if prog.uses_y() {
            self.sse_vec_mem(0x6f, 1, src2);
        }
        let result = match prog.kind.as_str() {
            "fill" => 2,
            "copy" => 0,
            _ => self.sse_steps(&prog.steps, &args)?,
        };
        if let Some(r) = red {
            let opc = sse_lane_opcode(r)?;
            self.emit(&[0x66, 0x0f, opc, 0xc0 | (5 << 3) | result]);
        } else {
            self.sse_vec_mem(0x7f, result, dst);
        }
        self.rm(true, &[0x85], R10, Op::Reg(R10));
        let back = self.code.len();
        self.emit(&[0x0f, 0x85, 0, 0, 0, 0]);
        put_rel32(&mut self.code[back + 2..], loop_pos as isize - (back as isize + 6));
        let done = self.code.len();
        put_rel32(&mut self.code[jz + 2..], done as isize - (jz as isize + 6));
        if let Some(r) = red {
            let opc = sse_lane_opcode(r)?;
            self.emit(&[0x66, 0x0f, 0x70, 0xf5, 0x4e, 0x66, 0x0f, opc, 0xc0 | (5 << 3) | 6]);
            let out = self.operand(inst.dst)?;
            self.xmm_store(out, 5);
        }
        Ok(())
    }

    fn sse_vec_mem(&mut self, op: u8, xmm: u8, base: Op) {
        let b = self.in_reg(base, R11);
        let mut rex = 0x42u8;
        if b >= 8 {
            rex |= 1;
        }
        self.emit(&[0xf3, rex, 0x0f, op]);
        if (b & 7) == 5 {
            self.emit(&[0x44 | (xmm << 3), 0x10 | (b & 7), 0]);
        } else {
            self.emit(&[0x04 | (xmm << 3), 0x10 | (b & 7)]);
        }
    }

    fn avx_vec_mem(&mut self, op: u8, ymm: u8, base: Op) {
        let b = self.in_reg(base, R11);
        self.vex(1, false, ymm, R10, b, 0, true, 2);
        self.code.push(op);
        if (b & 7) == 5 {
            self.emit(&[0x44 | (ymm << 3), 0x10 | (b & 7), 0]);
        } else {
            self.emit(&[0x04 | (ymm << 3), 0x10 | (b & 7)]);
        }
    }

    fn vector_args(&mut self, args: &[Value], others: &[Op]) -> Result<Vec<u8>, EncodeError> {
        let mut regs = vec![0u8; args.len()];
        let mut ops = Vec::with_capacity(args.len());
        let mut taken = 0u16;
        for &op in others {
            if let Op::Xmm(r) = op
                && r >= 8
            {
                taken |= 1u16 << (r - 8);
            }
        }
        let mut assigned = vec![false; args.len()];
        for (i, &a) in args.iter().enumerate() {
            let op = self.operand(a)?;
            if let Op::Xmm(r) = op
                && r >= 8
                && (taken & (1u16 << (r - 8))) == 0
            {
                regs[i] = r;
                assigned[i] = true;
                taken |= 1u16 << (r - 8);
            }
            ops.push(op);
        }
        let mut next = 8u8;
        for i in 0..regs.len() {
            if assigned[i] {
                continue;
            }
            while (taken & (1u16 << (next - 8))) != 0 {
                next += 1;
            }
            if next > 15 {
                return Err(EncodeError::enc("vector invariants exceed XMM8..XMM15"));
            }
            regs[i] = next;
            taken |= 1u16 << (next - 8);
        }
        for (i, &op) in ops.iter().enumerate() {
            let r = regs[i];
            if op != Op::Xmm(r) {
                self.xmm_load(r, op);
            }
            if self.env.cpu.contains(Features::AVX2) {
                self.vex(2, false, r, 0, r, 0, true, 1);
                self.emit(&[0x59, 0xc0 | ((r & 7) << 3) | (r & 7)]);
            } else {
                self.sse_op(0x6c, r, r);
            }
        }
        Ok(regs)
    }

    fn sse_steps(&mut self, steps: &[VecStep], args: &[u8]) -> Result<u8, EncodeError> {
        let mut regs = lane_reg_map(args);
        let mut result = 0u8;
        let mut tmp = 3u8;
        for (idx, st) in steps.iter().enumerate() {
            let a = resolve_lane_reg(&regs, &st.a)?;
            self.sse_op(0x6f, tmp, a);
            match st.op.as_str() {
                "shl" => {
                    self.emit(&[0x66, 0x0f, 0x73, 0xf0 | tmp, st.shift as u8]);
                }
                "sar" => {
                    // Emulate 64-bit arithmetic right shift via logical shift + sign mask:
                    // tmp = (a >>u k) | (sign_mask << (64 - k))
                    let k = (st.shift & 63) as u8;
                    if k > 0 {
                        self.emit(&[0x66, 0x0f, 0x73, 0xd0 | tmp, k]); // psrlq tmp, k
                        self.sse_op(0xef, 6, 6); // pxor xmm6, xmm6
                        self.sse_op(0x66, 6, a); // pcmpgtd xmm6, a (high dword sign in bits 63:32, 127:96)
                        self.emit(&[0x66, 0x0f, 0x70, 0xc0 | (6 << 3) | 6, 0xf5]); // pshufd xmm6, xmm6, 0xf5
                        self.emit(&[0x66, 0x0f, 0x73, 0xf0 | 6, 64 - k]); // psllq xmm6, 64-k
                        self.sse_op(0xeb, tmp, 6); // por tmp, xmm6
                    }
                }
                "fsqrt" => {
                    self.emit(&[0x66, 0x0f, 0x51, 0xc0 | (tmp << 3) | tmp]);
                }
                "mul" => {
                    let b = resolve_lane_reg(&regs, &st.b)?;
                    self.sse_op(0x6f, 6, a);
                    self.emit(&[0x66, 0x0f, 0x73, 0xd0 | 6, 32]);
                    self.sse_op(0xf4, 6, b);
                    self.sse_op(0x6f, 7, b);
                    self.emit(&[0x66, 0x0f, 0x73, 0xd0 | 7, 32]);
                    self.sse_op(0xf4, 7, a);
                    self.sse_op(0xd4, 6, 7);
                    self.emit(&[0x66, 0x0f, 0x73, 0xf0 | 6, 32]);
                    self.sse_op(0xf4, tmp, b);
                    self.sse_op(0xd4, tmp, 6);
                }
                op => {
                    let b = resolve_lane_reg(&regs, &st.b)?;
                    let opc = sse_lane_opcode(op)?;
                    self.sse_op(opc, tmp, b);
                }
            }
            regs.insert("t0".to_owned(), tmp);
            regs.insert(format!("t{idx}"), tmp);
            result = tmp;
            tmp = 7 - tmp;
        }
        Ok(result)
    }

    fn avx_steps(&mut self, steps: &[VecStep], args: &[u8]) -> Result<u8, EncodeError> {
        let mut regs = lane_reg_map(args);
        let mut result = 0u8;
        let mut tmp = 3u8;
        for (idx, st) in steps.iter().enumerate() {
            let a = resolve_lane_reg(&regs, &st.a)?;
            match st.op.as_str() {
                "shl" => {
                    self.vex(1, false, 6, 0, a, tmp, true, 1);
                    self.emit(&[0x73, 0xc0 | (6 << 3) | (a & 7), st.shift as u8]);
                }
                "sar" => {
                    let k = (st.shift & 63) as u8;
                    if k == 0 {
                        self.vop(0x6f, true, tmp, 0, a);
                    } else {
                        self.vex(1, false, 2, 0, a, tmp, true, 1);
                        self.emit(&[0x73, 0xc0 | (2 << 3) | (a & 7), k]); // vpsrlq tmp, a, k
                        self.vop(0xef, true, 6, 6, 6); // vpxor ymm6, ymm6, ymm6
                        self.vop(0x66, true, 6, 6, a); // vpcmpgtd ymm6, ymm6, a
                        self.vex(1, false, 6, 0, 6, 0, true, 1);
                        self.emit(&[0x70, 0xc0 | (6 << 3) | 6, 0xf5]); // vpshufd ymm6, ymm6, 0xf5
                        self.vex(1, false, 6, 0, 6, 6, true, 1);
                        self.emit(&[0x73, 0xc0 | (6 << 3) | 6, 64 - k]); // vpsllq ymm6, ymm6, 64-k
                        self.vop(0xeb, true, tmp, tmp, 6); // vpor tmp, tmp, ymm6
                    }
                }
                "fsqrt" => self.vop(0x51, true, tmp, 0, a),
                "mul" => {
                    let b = resolve_lane_reg(&regs, &st.b)?;
                    self.vex(1, false, 2, 0, a, 6, true, 1);
                    self.emit(&[0x73, 0xc0 | (2 << 3) | (a & 7), 32]);
                    self.vop(0xf4, true, 6, 6, b);
                    self.vex(1, false, 2, 0, b, 7, true, 1);
                    self.emit(&[0x73, 0xc0 | (2 << 3) | (b & 7), 32]);
                    self.vop(0xf4, true, 7, 7, a);
                    self.vop(0xd4, true, 6, 6, 7);
                    self.vex(1, false, 6, 0, 6, 6, true, 1);
                    self.emit(&[0x73, 0xc0 | (6 << 3) | 6, 32]);
                    self.vop(0xf4, true, tmp, a, b);
                    self.vop(0xd4, true, tmp, tmp, 6);
                }
                op => {
                    let b = resolve_lane_reg(&regs, &st.b)?;
                    let opc = sse_lane_opcode(op)?;
                    self.vop(opc, true, tmp, a, b);
                }
            }
            regs.insert("t0".to_owned(), tmp);
            regs.insert(format!("t{idx}"), tmp);
            result = tmp;
            tmp = 7 - tmp;
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn vector_avx2(
        &mut self,
        inst: &Inst,
        prog: &VecProg,
        args: &[u8],
        dst: Op,
        src1: Op,
        src2: Op,
        count: Op,
    ) -> Result<(), EncodeError> {
        let mut stride = 1u64;
        for &s in &prog.strides {
            if s != 1 && stride != 1 && s != stride {
                return Err(EncodeError::enc(format!(
                    "vector {:?}: unequal strides",
                    inst.target
                )));
            }
            if s != 1 {
                stride = s;
            }
        }
        let red = prog.reduction();
        if let Some(r) = red {
            if r == "and" {
                self.vop(0x76, true, 5, 5, 5);
            } else {
                self.vop(0xef, true, 5, 5, 5);
            }
        }
        self.mov(Op::Reg(R10), count);
        self.rm(true, &[0xc1], 4, Op::Reg(R10));
        self.code.push(3);
        let jz = self.code.len();
        self.emit(&[0x0f, 0x84, 0, 0, 0, 0]);
        if prog.uses_c() {
            let c = self.in_reg(src2, R11);
            self.vex(1, true, 2, 0, c, 0, false, 1);
            self.emit(&[0x6e, 0xc0 | (2 << 3) | (c & 7)]);
            self.vex(2, false, 2, 0, 2, 0, true, 1);
            self.emit(&[0x59, 0xc0 | (2 << 3) | 2]);
        }
        if stride != 1 {
            self.load_imm(R11, stride);
            self.vex(1, true, 15, 0, R11, 0, false, 1);
            self.emit(&[0x6e, 0xc0 | (7 << 3) | (R11 & 7)]);
            self.vex(1, false, 7, 0, 15, 15, false, 1);
            self.emit(&[0x73, 0xc0 | (7 << 3) | 7, 8]);
            self.load_imm(R11, 2 * stride);
            self.vex(1, true, 3, 0, R11, 0, false, 1);
            self.emit(&[0x6e, 0xc0 | (3 << 3) | (R11 & 7)]);
            self.vex(2, false, 3, 0, 3, 0, false, 1);
            self.emit(&[0x59, 0xc0 | (3 << 3) | 3]);
            self.vop(0xd4, false, 3, 3, 15);
            self.vex(3, false, 15, 0, 3, 15, true, 1);
            self.emit(&[0x38, 0xc0 | (7 << 3) | 3, 1]);
        }
        let loop_pos = self.code.len();
        self.alu(ALU_SUB, Op::Reg(R10), Op::Imm(32));
        if prog.kind != "fill" {
            self.avx_load_lane(0, src1, prog.strides[0])?;
        }
        if prog.uses_y() {
            self.avx_load_lane(1, src2, prog.strides[1])?;
        }
        let result = match prog.kind.as_str() {
            "fill" => 2,
            "copy" => 0,
            _ => self.avx_steps(&prog.steps, args)?,
        };
        if let Some(r) = red {
            let opc = sse_lane_opcode(r)?;
            self.vop(opc, true, 5, 5, result);
        } else {
            self.avx_vec_mem(0x7f, result, dst);
        }
        self.rm(true, &[0x85], R10, Op::Reg(R10));
        let back = self.code.len();
        self.emit(&[0x0f, 0x85, 0, 0, 0, 0]);
        put_rel32(&mut self.code[back + 2..], loop_pos as isize - (back as isize + 6));
        let done = self.code.len();
        put_rel32(&mut self.code[jz + 2..], done as isize - (jz as isize + 6));
        if let Some(r) = red {
            let opc = sse_lane_opcode(r)?;
            self.vex(3, false, 5, 0, 6, 0, true, 1);
            self.emit(&[0x39, 0xc0 | (5 << 3) | 6, 1]);
            self.vop(opc, false, 5, 5, 6);
            self.vex(1, false, 6, 0, 5, 0, false, 1);
            self.emit(&[0x70, 0xc0 | (6 << 3) | 5, 0x4e]);
            self.vop(opc, false, 5, 5, 6);
        }
        self.emit(&[0xc5, 0xf8, 0x77]); // vzeroupper
        if red.is_some() {
            let out = self.operand(inst.dst)?;
            self.xmm_store(out, 5);
        }
        Ok(())
    }

    fn avx_load_lane(&mut self, ymm: u8, base: Op, s: u64) -> Result<(), EncodeError> {
        if s == 1 {
            self.avx_vec_mem(0x6f, ymm, base);
            return Ok(());
        }
        self.rm(true, &[0x69], R11, Op::Reg(R10));
        self.emit32(s as u32);
        match base {
            Op::Reg(_) | Op::Mem(_) => self.rm(true, &[0x03], R11, base),
            Op::Imm(v) if fits_i32(v) => self.alu(ALU_ADD, Op::Reg(R11), base),
            _ => return Err(EncodeError::enc("unsupported gather base")),
        }
        self.vop(0x76, true, 3, 3, 3);
        self.vex(2, true, ymm, 15, R11, 3, true, 1);
        self.emit(&[0x91, ((ymm & 7) << 3) | 4, (3 << 6) | (7 << 3) | (R11 & 7)]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vector_fold(
        &mut self,
        inst: &Inst,
        name: &str,
        prog: &VecProg,
        args: &[u8],
        init: Op,
        src1: Op,
        src2: Op,
        count: Op,
    ) -> Result<(), EncodeError> {
        let avx = self.env.cpu.contains(Features::AVX2);
        let lanes = if avx { 4u64 } else { 2u64 };
        let scalar = match name {
            "fadd" => 0x58u8,
            "fsub" => 0x5c,
            "fmul" => 0x59,
            _ => return Err(EncodeError::enc(format!("unsupported x86 fold {name:?}"))),
        };
        self.xmm_load(5, init);
        if prog.uses_c() {
            let c = self.in_reg(src2, R11);
            if avx {
                self.vex(1, true, 2, 0, c, 0, false, 1);
                self.emit(&[0x6e, 0xc0 | (2 << 3) | (c & 7)]);
                self.vex(2, false, 2, 0, 2, 0, true, 1);
                self.emit(&[0x59, 0xc0 | (2 << 3) | 2]);
            } else {
                self.emit(&[
                    0x66,
                    rex_byte(true, 2, 0, c),
                    0x0f,
                    0x6e,
                    0xc0 | (2 << 3) | (c & 7),
                    0x66,
                    0x0f,
                    0x6c,
                    0xd2,
                ]);
            }
        }
        self.rm(true, &[0x31], R10, Op::Reg(R10));
        self.alu(ALU_CMP, Op::Reg(R10), count);
        let skip = self.code.len();
        self.emit(&[0x0f, 0x83, 0, 0, 0, 0]);
        let loop_pos = self.code.len();
        self.fold_load(0, src1, avx);
        if prog.uses_y() {
            self.fold_load(1, src2, avx);
        }
        let r = if avx {
            self.avx_steps(&prog.steps, args)?
        } else {
            self.sse_steps(&prog.steps, args)?
        };
        let combine = |e: &mut Self, xmm: u8| {
            if avx {
                e.vex(1, false, 5, 0, xmm, 5, false, 3);
                e.emit(&[scalar, 0xc0 | (5 << 3) | xmm]);
            } else {
                e.sse(0xf2, scalar, 5, Op::Reg(xmm));
            }
        };
        let high = |e: &mut Self, dst: u8, src: u8| {
            if avx {
                e.vex(1, false, dst, 0, src, src, false, 1);
                e.emit(&[0x15, 0xc0 | (dst << 3) | src]);
            } else {
                e.emit(&[0x66, 0x0f, 0x70, 0xc0 | (dst << 3) | src, 0xee]);
            }
        };
        combine(self, r);
        high(self, 6, r);
        combine(self, 6);
        if avx {
            self.vex(3, false, r, 0, 6, 0, true, 1);
            self.emit(&[0x19, 0xc0 | (r << 3) | 6, 1]);
            combine(self, 6);
            high(self, 7, 6);
            combine(self, 7);
        }
        self.alu(ALU_ADD, Op::Reg(R10), Op::Imm(lanes));
        self.alu(ALU_CMP, Op::Reg(R10), count);
        let back = self.code.len();
        self.emit(&[0x0f, 0x82, 0, 0, 0, 0]);
        put_rel32(&mut self.code[back + 2..], loop_pos as isize - (back as isize + 6));
        let done = self.code.len();
        put_rel32(&mut self.code[skip + 2..], done as isize - (skip as isize + 6));
        if avx {
            self.emit(&[0xc5, 0xf8, 0x77]);
        }
        let out = self.operand(inst.dst)?;
        self.xmm_store(out, 5);
        Ok(())
    }

    fn fold_load(&mut self, xmm: u8, base: Op, avx: bool) {
        let b = self.in_reg(base, R11);
        if avx {
            self.vex(1, false, xmm, R10, b, 0, true, 2);
            self.code.push(0x6f);
        } else {
            let mut rex = 0x42u8;
            if b >= 8 {
                rex |= 1;
            }
            self.emit(&[0xf3, rex, 0x0f, 0x6f]);
        }
        if (b & 7) == 5 {
            self.emit(&[0x44 | (xmm << 3), 0xd0 | (b & 7), 0]);
        } else {
            self.emit(&[0x04 | (xmm << 3), 0xd0 | (b & 7)]);
        }
    }

    // --- Terminators ---

    fn terminator(&mut self, t: &Term) -> Result<Vec<Jump>, EncodeError> {
        let jump = |cc: u8, target: &str| Jump {
            cc,
            target: target.to_owned(),
            long: false,
        };
        match t.kind {
            TermKind::Branch => {
                if t.then_label == self.next_label {
                    Ok(Vec::new())
                } else {
                    Ok(vec![jump(0xff, &t.then_label)])
                }
            }
            TermKind::Return => {
                let v = self.operand(t.value)?;
                let rc = self.rf.result_color(&self.func.signature());
                if rc >= 0 {
                    let res = self.operand(Value::VReg(rc as u32))?;
                    self.mov(res, v);
                }
                self.epilogue();
                self.ret();
                Ok(Vec::new())
            }
            TermKind::Exit => {
                let v = self.operand(t.value)?;
                if let Op::Imm(imm) = v {
                    self.load_imm(RDI, imm & 0xffff_ffff);
                } else {
                    self.mov(Op::Reg(RDI), v);
                }
                self.halt();
                Ok(Vec::new())
            }
            TermKind::If => {
                let mut a = self.operand(t.a)?;
                let mut b = self.operand(t.b)?;
                let mut cond = t.cmp;
                if cond == Cond::NZ {
                    b = Op::Imm(0);
                }
                if let (Op::Imm(av), Op::Imm(bv)) = (a, b) {
                    let target = if cond.holds(av, bv) {
                        &t.then_label
                    } else {
                        &t.else_label
                    };
                    return if target == &self.next_label {
                        Ok(Vec::new())
                    } else {
                        Ok(vec![jump(0xff, target)])
                    };
                }
                if matches!(a, Op::Imm(_)) {
                    std::mem::swap(&mut a, &mut b);
                    cond = cond.swapped();
                }
                if matches!(cond, Cond::TestZ | Cond::TestNZ) {
                    self.test_bits(a, b);
                } else if matches!(a, Op::Mem(_)) && b == Op::Imm(0) {
                    self.alu(ALU_CMP, a, b);
                } else {
                    self.compare(a, b);
                }
                let cc = cond_code(cond);
                if t.then_label == self.next_label {
                    Ok(vec![jump(cc ^ 1, &t.else_label)])
                } else if t.else_label == self.next_label {
                    Ok(vec![jump(cc, &t.then_label)])
                } else {
                    Ok(vec![jump(cc, &t.then_label), jump(0xff, &t.else_label)])
                }
            }
        }
    }
}

fn sse_lane_opcode(op: &str) -> Result<u8, EncodeError> {
    Ok(match op {
        "add" => 0xd4,
        "sub" => 0xfb,
        "and" => 0xdb,
        "or" => 0xeb,
        "xor" => 0xef,
        "fadd" => 0x58,
        "fsub" => 0x5c,
        "fmul" => 0x59,
        "fdiv" => 0x5e,
        other => return Err(EncodeError::enc(format!("no SSE2/AVX2 lane op {other:?}"))),
    })
}

fn lane_reg_map(args: &[u8]) -> HashMap<String, u8> {
    let mut m = HashMap::new();
    m.insert("x".to_owned(), 0);
    m.insert("y".to_owned(), 1);
    m.insert("c".to_owned(), 2);
    for (i, &r) in args.iter().enumerate() {
        m.insert(format!("c{}", i + 1), r);
    }
    m
}

fn resolve_lane_reg(map: &HashMap<String, u8>, name: &str) -> Result<u8, EncodeError> {
    if let Some(&r) = map.get(name) {
        return Ok(r);
    }
    if let Some(idx) = vector_arg_index(name)
        && let Some(&r) = map.get(&format!("c{}", idx + 1))
    {
        return Ok(r);
    }
    Err(EncodeError::enc(format!("unknown vector operand {name:?}")))
}

#[inline]
fn put_rel32(dst: &mut [u8], rel: isize) {
    dst[..4].copy_from_slice(&(rel as i32).to_le_bytes());
}

/// Ensures `reduce_identity` is referenced when x86 vector reductions are tested.
#[allow(dead_code)]
fn _x86_reduce_id(r: &str) -> u64 {
    reduce_identity(r)
}
