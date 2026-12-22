//! State-of-the-art, Rayon-parallelized RISC-V 64 (RV64GC + Zba/Zbb/Zicond/Zicbop/V) encoder.
//!
//! Features:
//! - Full LP64D / HILANG calling convention, callee-pops stack args, tail calls (`auipc`+`jalr`)
//! - Iterative branch widening (`b.cc` -> inverted `b.!cc` + `jal`/`auipc+jalr`) for large functions
//! - Optimal recursive 64-bit immediate materialization
//! - Extensions: `Zba` (`sh3add`), `Zbb` (`clz`/`ctz`/`cpop`/`andn`), `Zicond` (`czero.eqz`/`czero.nez`),
//!   `Zicbop` (`prefetch.r`), and RVV 1.0 strip-mined VLA `OpVector` (`vsetvli`/`vle64.v`/`vse64.v`/`vred*`/`vfredosum.vs`)
//! - Paired `auipc`+`addi` `.Lpcrel_hi` relocations (`RvPcRelHi20`, `RvPcRelLo12I`, `RvCallPlt`)
//! - IEEE-754 D-extension FP with explicit rounding modes and NaN-safe `fcvt.l.d`
//! - Linux `ecall`, `fence`/`amoadd.d`/`amoswap.d`/`lr.d`+`sc.d` atomics, `clone`/`futex`, MMIO, C ABI

use std::collections::HashMap;

use hi_mir::{
    Cond, DebugParam, Features, FuncDebug, FuncMap, FuncMapExt, Function, Inst, LineEntry, Module,
    Opcode, RegFile, Reloc, RelocKind, STACK_OVERFLOW_EXIT_CODE, Signature, Target, Term,
    TermKind, Value, pair_label, reg_file_of,
};
use rayon::prelude::*;

use crate::common::{
    ALLOC_TRAP_CODE, ALT_STACK_BYTES, ARENA_MINIMUM, ARENA_RESERVE, CLONE_FLAGS, EncodeError,
    FUTEX_WAIT, GENERIC_CLONE, GENERIC_EXIT, GENERIC_EXIT_GROUP, GENERIC_FUTEX, GENERIC_MMAP,
    GENERIC_RT_SIGACTION, GENERIC_SIGALTSTACK, MMAP_ANON_FLAGS, MMAP_FLAGS, MMAP_PROT, ModuleEnv,
    RT_ARENA_END, RT_ARENA_START, RT_FLUSH, RT_HALT, RT_WRITE, SA_ONSTACK, SIG_BUS, SIG_SEGV,
    THREAD_STACK_BYTES, VARIANT1_ARENA_RECORD, VecStep, align16, c_arena_colors, call_sig,
    function_layout_order, is_runtime_function, is_tail_jump, linux_syscall, outgoing_bytes,
    overwrites_link, param_head, parse_indirect_sig, parse_vector_program, reduce_identity,
    saved_callee, spill_bytes, vector_arg_index,
};

pub const ZERO: u32 = 0;
pub const RA: u32 = 1;
pub const SP: u32 = 2;
pub const TP: u32 = 4;
pub const T0: u32 = 5;
pub const T1: u32 = 6;
pub const T2: u32 = 7;
pub const A0: u32 = 10;
pub const A1: u32 = 11;
pub const A2: u32 = 12;
pub const A3: u32 = 13;
pub const A7: u32 = 17;
pub const S9: u32 = 25;
pub const S10: u32 = 26;
pub const S11: u32 = 27;
pub const T3: u32 = 28;
pub const T4: u32 = 29;
pub const T5: u32 = 30;
pub const T6: u32 = 31;
pub const F0_COLOR: u32 = 32;
const FT0: u32 = 0;
const FT1: u32 = 1;

// Major opcodes
const OP_LOAD: u32 = 0x03;
const OP_LOAD_FP: u32 = 0x07;
const OP_FENCE: u32 = 0x0f;
const OP_OP_IMM: u32 = 0x13;
const OP_AUIPC: u32 = 0x17;
const OP_OP_IMM32: u32 = 0x1b;
const OP_STORE: u32 = 0x23;
const OP_STORE_FP: u32 = 0x27;
const OP_AMO: u32 = 0x2f;
const OP_OP: u32 = 0x33;
const OP_LUI: u32 = 0x37;
const OP_FP: u32 = 0x53;
const OP_V: u32 = 0x57;
const OP_BRANCH: u32 = 0x63;
const OP_JALR: u32 = 0x67;
const OP_JAL: u32 = 0x6f;

// funct3 / funct7
const F3_ADD: u32 = 0x0;
const F3_SLL: u32 = 0x1;
const F3_SLT: u32 = 0x2;
const F3_SLTU: u32 = 0x3;
const F3_XOR: u32 = 0x4;
const F3_SRL: u32 = 0x5;
const F3_SRA: u32 = 0x5;
const F3_OR: u32 = 0x6;
const F3_AND: u32 = 0x7;
const F3_BEQ: u32 = 0x0;
const F3_BNE: u32 = 0x1;
const F3_BLT: u32 = 0x4;
const F3_BGE: u32 = 0x5;
const F3_BLTU: u32 = 0x6;
const F3_BGEU: u32 = 0x7;
const F3_LW: u32 = 0x2;
const F3_LD: u32 = 0x3;
const F3_LBU: u32 = 0x4;
const F3_SD: u32 = 0x3;
const F3_D: u32 = 0x3;
const F3_MUL: u32 = 0x0;
const F3_MULH: u32 = 0x1;
const F3_MULHU: u32 = 0x3;
const F3_DIV: u32 = 0x4;
const F3_REM: u32 = 0x6;
const F7_SUB: u32 = 0x20;
const F7_SRA: u32 = 0x20;
const F7_M: u32 = 0x01;
const F7_ZBA: u32 = 0x10;
const F7_ZBB: u32 = 0x20;
const F3_SH3ADD: u32 = 0x6;
const F3_ANDN: u32 = 0x7;
const F7_ZICOND: u32 = 0x07;
const F3_CZEQZ: u32 = 0x5;
const F3_CZNEZ: u32 = 0x7;
const ROUND_RNE: u32 = 0;
const ROUND_RTZ: u32 = 1;

pub const RV_ECALL: u32 = 0x0000_0073;
pub const RV_EBREAK: u32 = 0x0010_0073;
pub const RV_NOP: u32 = 0x0000_0013;
pub const RV_RET: u32 = 0x0000_8067;
pub const RV_FENCE_RWRW: u32 = (3 << 24) | (3 << 20) | OP_FENCE;
pub const RV_FENCE_IORW: u32 = (15 << 24) | (15 << 20) | OP_FENCE;
pub const RV_PREFETCH_R: u32 = (1 << 20) | (F3_OR << 12) | OP_OP_IMM;

// RVV constants
const RVV_ACC: u32 = 4;
const RVV_X: u32 = 8;
const RVV_Y: u32 = 12;
const RVV_C: u32 = 16;
const RVV_T: u32 = 20;
const RVV_ARGS: [u32; 2] = [0, 28];
const RVV_E64M4: u32 = 0xda;
const RVV_OPIVV: u32 = 0;
const RVV_OPFVV: u32 = 1;
const RVV_OPMVV: u32 = 2;
const RVV_OPIVI: u32 = 3;
const RVV_OPIVX: u32 = 4;
const RVV_OPFVF: u32 = 5;
const RVV_OPMVX: u32 = 6;
const RVV_CFG: u32 = 7;

#[inline]
const fn r_type(f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
    ((f7 & 0x7f) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | ((f3 & 7) << 12)
        | ((rd & 31) << 7)
        | op
}

#[inline]
const fn i_type(imm: u32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
    ((imm & 0xfff) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | ((rd & 31) << 7) | op
}

#[inline]
const fn s_type(imm: u32, rs2: u32, rs1: u32, f3: u32, op: u32) -> u32 {
    (((imm >> 5) & 0x7f) << 25)
        | ((rs2 & 31) << 20)
        | ((rs1 & 31) << 15)
        | ((f3 & 7) << 12)
        | ((imm & 0x1f) << 7)
        | op
}

#[inline]
const fn u_type(imm: u32, rd: u32, op: u32) -> u32 {
    ((imm & 0xf_ffff) << 12) | ((rd & 31) << 7) | op
}

#[inline]
const fn fp_type(f7: u32, rs2: u32, rs1: u32, rm: u32, rd: u32) -> u32 {
    r_type(f7, rs2, rs1, rm, rd, OP_FP)
}

#[inline]
const fn patch_branch_imm(mut word: u32, rel: i64) -> u32 {
    let u = rel as u32;
    word &= !0xfe00_0f80;
    word |= ((u >> 12) & 1) << 31;
    word |= ((u >> 5) & 0x3f) << 25;
    word |= ((u >> 1) & 0xf) << 8;
    word |= ((u >> 11) & 1) << 7;
    word
}

#[inline]
const fn patch_jump_imm(mut word: u32, rel: i64) -> u32 {
    let u = rel as u32;
    word &= !0xffff_f000;
    word |= ((u >> 20) & 1) << 31;
    word |= ((u >> 1) & 0x3ff) << 21;
    word |= ((u >> 11) & 1) << 20;
    word |= ((u >> 12) & 0xff) << 12;
    word
}

#[inline]
const fn b_type(imm: i64, rs2: u32, rs1: u32, f3: u32, op: u32) -> u32 {
    let word = ((rs2 & 31) << 20) | ((rs1 & 31) << 15) | ((f3 & 7) << 12) | op;
    patch_branch_imm(word, imm)
}

#[inline]
const fn j_type(imm: i64, rd: u32, op: u32) -> u32 {
    let word = ((rd & 31) << 7) | op;
    patch_jump_imm(word, imm)
}

#[inline]
const fn rvv_arith(f6: u32, f3: u32, vd: u32, vs2: u32, vs1: u32) -> u32 {
    (f6 << 26) | (1 << 25) | ((vs2 & 31) << 20) | ((vs1 & 31) << 15) | (f3 << 12) | ((vd & 31) << 7) | OP_V
}

#[inline]
const fn rvv_setvl(rd: u32, rs1: u32, vtype: u32) -> u32 {
    (vtype << 20) | ((rs1 & 31) << 15) | (RVV_CFG << 12) | ((rd & 31) << 7) | OP_V
}

#[inline]
const fn rvv_setivl(rd: u32, uimm: u32, vtype: u32) -> u32 {
    (3 << 30) | (vtype << 20) | ((uimm & 31) << 15) | (RVV_CFG << 12) | ((rd & 31) << 7) | OP_V
}

#[inline]
const fn rvv_unit_stride(store: bool, vd: u32, rs1: u32) -> u32 {
    let op = if store { 0x27 } else { 0x07 };
    (1 << 25) | ((rs1 & 31) << 15) | (7 << 12) | ((vd & 31) << 7) | op
}

#[inline]
const fn fits_imm12(v: i64) -> bool {
    v >= -2048 && v <= 2047
}

#[inline]
const fn fits_branch(rel: i64) -> bool {
    rel >= -4096 && rel <= 4094
}

#[inline]
const fn fits_jump(rel: i64) -> bool {
    rel >= -1_048_576 && rel <= 1_048_574
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RvOp {
    Reg(u32),
    Imm(u64),
    Slot(usize),
    Stack(usize),
    Fp(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RvPatchKind {
    PcRel,
    Jump,
    Branch,
    FarJump,
    Data,
    Func,
    Indirect,
    Device,
}

#[derive(Debug, Clone)]
struct RvPatch {
    kind: RvPatchKind,
    at: usize, // byte offset inside function
    target: String,
}

struct RvFuncCode {
    name: String,
    code: Vec<u8>,
    labels: HashMap<String, usize>,
    patches: Vec<RvPatch>,
    debug: FuncDebug,
    lines: Vec<LineEntry>,
}

pub struct RvEncoded {
    pub text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub funcs_ext: Vec<FuncMapExt>,
    pub relocs: Vec<Reloc>,
    pub debug_funcs: Vec<FuncDebug>,
    pub lines: Vec<LineEntry>,
}

/// Encodes the exact canonical RISC-V 64 entry startup runtime prefix
/// (`install_stack_guard` + optional `map_arena` + profile reservation)
/// for bit-exact L2 lifting verification.
pub(crate) fn entry_runtime_prefix(m: &Module) -> Option<Vec<u8>> {
    if m.freestanding {
        return None;
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = RvEncoder {
        func: &dummy,
        is_entry: true,
        env: &env,
        rf,
        frame: 0,
        pop_bytes: 0,
        out: 0,
        saved: Vec::new(),
        slot_base: 0,
        argv_base: 0,
        flush: false,
        code: Vec::new(),
        labels: HashMap::new(),
        patches: Vec::new(),
        jump_bytes: HashMap::new(),
        next_label: String::new(),
        lines: Vec::new(),
    };
    e.install_stack_guard();
    if env.heap {
        e.map_arena();
        if env.profile_bytes > 0 {
            e.emit_word(i_type(0, S11, F3_ADD, S9, OP_OP_IMM));
            e.load_imm(T0, env.profile_bytes as u64);
            e.emit_word(r_type(0, T0, S11, F3_ADD, S11, OP_OP));
        }
    }
    Some(e.code)
}

/// Encodes a single `Opcode::Vector`, `Opcode::Spawn`, or `Opcode::Join` instruction
/// with `slot_base` into RISC-V 64 words (plus optional `auipc+jalr` word index for
/// `Spawn`) for bit-exact L2 lifting verification.
pub(crate) fn encode_macro_inst(
    m: &Module,
    slot_base: usize,
    inst: &Inst,
) -> Option<(Vec<u32>, Option<usize>)> {
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = RvEncoder {
        func: &dummy,
        is_entry: false,
        env: &env,
        rf,
        frame: 0,
        pop_bytes: 0,
        out: 0,
        saved: Vec::new(),
        slot_base,
        argv_base: 0,
        flush: false,
        code: Vec::new(),
        labels: HashMap::new(),
        patches: Vec::new(),
        jump_bytes: HashMap::new(),
        next_label: String::new(),
        lines: Vec::new(),
    };
    match inst.op {
        Opcode::Vector => e.rvv_vector(inst).ok()?,
        Opcode::Spawn => e.spawn(inst).ok()?,
        Opcode::Join => e.join(inst).ok()?,
        _ => return None,
    }
    let mut call_word = None;
    for p in &e.patches {
        if p.kind == RvPatchKind::PcRel && p.target == inst.target {
            call_word = Some(p.at / 4);
        } else {
            return None;
        }
    }
    let words: Vec<u32> = e
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    Some((words, call_word))
}

/// Rayon-parallel RISC-V 64 module encoder.
pub fn encode_module(m: &Module) -> Result<RvEncoded, EncodeError> {
    if m.functions.is_empty() {
        return Err(EncodeError::enc("module has no functions"));
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let order = function_layout_order(m);

    let encoded_res: Vec<Result<RvFuncCode, EncodeError>> = order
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

    let mut out = Vec::with_capacity(encoded.iter().map(|f| f.code.len() + 16).sum());
    let mut starts: HashMap<&str, usize> = HashMap::with_capacity(encoded.len());
    let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(encoded.len());
    let mut funcs = Vec::with_capacity(encoded.len());
    let mut funcs_ext = Vec::with_capacity(encoded.len());
    let mut debug_funcs = Vec::with_capacity(encoded.len());
    let mut lines = Vec::new();

    for (idx, ef) in encoded.iter().enumerate() {
        while !out.len().is_multiple_of(16) {
            out.extend_from_slice(&RV_NOP.to_le_bytes());
        }
        let start = out.len();
        starts.insert(ef.name.as_str(), start);
        by_name.insert(ef.name.as_str(), idx);
        let fm = FuncMap {
            name: ef.name.clone(),
            offset: start,
            size: ef.code.len(),
        };
        funcs.push(fm.clone());
        let mut ext = FuncMapExt {
            base: fm,
            ..FuncMapExt::default()
        };
        for p in &ef.patches {
            match p.kind {
                RvPatchKind::Indirect => {
                    ext.indirect.insert(p.at, p.target.clone());
                }
                RvPatchKind::Device => {
                    ext.device.insert(p.at);
                }
                _ => {}
            }
        }
        funcs_ext.push(ext);
        debug_funcs.push(ef.debug.clone());
        for row in &ef.lines {
            lines.push(LineEntry {
                offset: row.offset + start,
                span: row.span,
                scope: row.scope,
            });
        }
        out.extend_from_slice(&ef.code);
    }

    let mut relocs = Vec::new();
    for ef in &encoded {
        let base = starts[ef.name.as_str()];
        for p in &ef.patches {
            let at = base + p.at;
            match p.kind {
                RvPatchKind::Indirect | RvPatchKind::Device => continue,
                RvPatchKind::Data => {
                    if !env.has_link_data(&p.target) {
                        return Err(EncodeError::enc(format!(
                            "{}: unknown constant {:?}",
                            ef.name, p.target
                        )));
                    }
                    relocs.push(Reloc {
                        offset: at,
                        kind: RelocKind::RvPcRelHi20,
                        symbol: p.target.clone(),
                        addend: 0,
                    });
                    relocs.push(Reloc {
                        offset: at + 4,
                        kind: RelocKind::RvPcRelLo12I,
                        symbol: pair_label(at),
                        addend: 0,
                    });
                    continue;
                }
                RvPatchKind::Func => {
                    if let Some(sig) = env.extern_sig(&p.target)
                        && !starts.contains_key(p.target.as_str())
                    {
                        relocs.push(Reloc {
                            offset: at,
                            kind: RelocKind::RvPcRelHi20,
                            symbol: sig.link_symbol(&p.target).to_owned(),
                            addend: 0,
                        });
                        relocs.push(Reloc {
                            offset: at + 4,
                            kind: RelocKind::RvPcRelLo12I,
                            symbol: pair_label(at),
                            addend: 0,
                        });
                        continue;
                    }
                }
                RvPatchKind::PcRel => {
                    if let Some(sig) = env.extern_sig(&p.target)
                        && !ef.labels.contains_key(&p.target)
                        && !starts.contains_key(p.target.as_str())
                    {
                        relocs.push(Reloc {
                            offset: at,
                            kind: RelocKind::RvCallPlt,
                            symbol: sig.link_symbol(&p.target).to_owned(),
                            addend: 0,
                        });
                        continue;
                    }
                }
                RvPatchKind::Jump | RvPatchKind::Branch | RvPatchKind::FarJump => {}
            }
            let target = resolve_rv_target(&p.target, ef, &starts, &by_name, &encoded)?;
            let rel = target as i64 - at as i64;
            match p.kind {
                RvPatchKind::PcRel | RvPatchKind::Func | RvPatchKind::FarJump => {
                    let hi_signed = (rel + 0x800) >> 12;
                    if !(-(1 << 19)..(1 << 19)).contains(&hi_signed) {
                        return Err(EncodeError::enc(format!("{}: pcrel out of range", ef.name)));
                    }
                    let hi = (hi_signed as u32) & 0xf_ffff;
                    let lo = (rel as u32) & 0xfff;
                    let w0 = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    let w1 = u32::from_le_bytes(out[at + 4..at + 8].try_into().unwrap());
                    out[at..at + 4].copy_from_slice(&((w0 & 0xfff) | (hi << 12)).to_le_bytes());
                    out[at + 4..at + 8]
                        .copy_from_slice(&((w1 & 0xf_ffff) | (lo << 20)).to_le_bytes());
                }
                RvPatchKind::Jump => {
                    if !fits_jump(rel) {
                        return Err(EncodeError::enc(format!("{}: jump out of range", ef.name)));
                    }
                    let w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    out[at..at + 4].copy_from_slice(&patch_jump_imm(w, rel).to_le_bytes());
                }
                RvPatchKind::Branch => {
                    if !fits_branch(rel) {
                        return Err(EncodeError::enc(format!("{}: branch out of range", ef.name)));
                    }
                    let w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    out[at..at + 4].copy_from_slice(&patch_branch_imm(w, rel).to_le_bytes());
                }
                _ => {}
            }
        }
    }

    Ok(RvEncoded {
        text: out,
        funcs,
        funcs_ext,
        relocs,
        debug_funcs,
        lines,
    })
}

fn resolve_rv_target(
    target: &str,
    ef: &RvFuncCode,
    starts: &HashMap<&str, usize>,
    by_name: &HashMap<&str, usize>,
    encoded: &[RvFuncCode],
) -> Result<usize, EncodeError> {
    if let Some(&off) = ef.labels.get(target) {
        return Ok(starts[ef.name.as_str()] + off);
    }
    if let Some(&off) = starts.get(target) {
        return Ok(off);
    }
    if let Some((fn_name, lbl)) = target.rsplit_once(':')
        && let Some(&fidx) = by_name.get(fn_name)
        && let Some(&lo) = encoded[fidx].labels.get(lbl)
    {
        return Ok(starts[fn_name] + lo);
    }
    Err(EncodeError::enc(format!("unresolved RISC-V label {target:?}")))
}

struct RvEncoder<'a> {
    func: &'a Function,
    is_entry: bool,
    env: &'a ModuleEnv,
    rf: &'a RegFile,
    frame: usize,
    pop_bytes: usize,
    out: usize,
    saved: Vec<u32>,
    slot_base: usize,
    argv_base: usize,
    flush: bool,
    code: Vec<u8>,
    labels: HashMap<String, usize>,
    patches: Vec<RvPatch>,
    jump_bytes: HashMap<usize, u32>,
    next_label: String,
    lines: Vec<LineEntry>,
}

fn encode_function(
    func: &Function,
    is_entry: bool,
    env: &ModuleEnv,
    rf: &RegFile,
) -> Result<RvFuncCode, EncodeError> {
    if func.blocks.is_empty() {
        return Err(EncodeError::enc(format!("{}: function has no blocks", func.name)));
    }
    let out = outgoing_bytes(func, rf, &env.sigs);
    let mut saved = Vec::new();
    if !is_entry {
        saved = saved_callee(func, rf.callee_saved());
        if overwrites_link(func, is_entry, env.freestanding, &env.sigs) {
            saved.push(RA);
        }
        if func.c.is_some() {
            for r in c_arena_colors(Target::RiscV64, env.heap, env.profile_bytes > 0) {
                if !saved.contains(&r) {
                    saved.push(r);
                }
            }
        }
    }
    let slot_base = out + 8 * saved.len();
    let frame = align16(slot_base + spill_bytes(func));
    let pop_bytes = if is_entry {
        0
    } else {
        8 * rf.popped(&func.signature())
    };

    let mut e = RvEncoder {
        func,
        is_entry,
        env,
        rf,
        frame,
        pop_bytes,
        out,
        saved,
        slot_base,
        argv_base: frame,
        flush: env.flush && !is_runtime_function(&func.name),
        code: Vec::new(),
        labels: HashMap::new(),
        patches: Vec::new(),
        jump_bytes: HashMap::new(),
        next_label: String::new(),
        lines: Vec::new(),
    };

    loop {
        e.emit_function()?;
        if !e.widen_branches() {
            break;
        }
        e.code.clear();
        e.patches.clear();
        e.lines.clear();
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

    Ok(RvFuncCode {
        name: func.name.clone(),
        code: e.code,
        labels: e.labels,
        patches: e.patches,
        debug,
        lines: e.lines,
    })
}

impl RvEncoder<'_> {
    fn operand(&self, v: Value) -> Result<RvOp, EncodeError> {
        match v {
            Value::VReg(id) => {
                if id >= 64 {
                    return Err(EncodeError::enc(format!("invalid RISC-V color {id}")));
                }
                if id >= F0_COLOR {
                    Ok(RvOp::Fp(id - F0_COLOR))
                } else {
                    Ok(RvOp::Reg(id))
                }
            }
            Value::Imm(imm) => Ok(RvOp::Imm(imm)),
            Value::StackSlot(off) => Ok(RvOp::Slot(off as usize)),
            Value::None => Err(EncodeError::enc("missing RISC-V operand")),
        }
    }

    #[inline]
    fn emit_word(&mut self, w: u32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    fn patch_local_branch(&mut self, at: usize, target: usize) {
        let w = u32::from_le_bytes(self.code[at..at + 4].try_into().unwrap());
        let patched = patch_branch_imm(w, target as i64 - at as i64);
        self.code[at..at + 4].copy_from_slice(&patched.to_le_bytes());
    }

    fn patch_local_jump(&mut self, at: usize, target: usize) {
        let w = u32::from_le_bytes(self.code[at..at + 4].try_into().unwrap());
        let patched = patch_jump_imm(w, target as i64 - at as i64);
        self.code[at..at + 4].copy_from_slice(&patched.to_le_bytes());
    }

    fn widen_branches(&mut self) -> bool {
        if self.code.len() < 4096 {
            return false;
        }
        let mut changed = false;
        for (i, p) in self.patches.iter().enumerate() {
            if !matches!(p.kind, RvPatchKind::Branch | RvPatchKind::Jump) {
                continue;
            }
            let Some(&target) = self.labels.get(&p.target) else {
                continue;
            };
            let mut rel = target as i64 - p.at as i64;
            if p.kind == RvPatchKind::Branch {
                if fits_branch(rel) {
                    continue;
                }
                rel -= 4;
            } else if fits_jump(rel) {
                continue;
            }
            self.jump_bytes.insert(i, if fits_jump(rel) { 4 } else { 8 });
            changed = true;
        }
        changed
    }

    fn emit_function(&mut self) -> Result<(), EncodeError> {
        if self.is_entry && !self.env.freestanding {
            self.install_stack_guard();
        }
        if self.is_entry && self.env.heap {
            self.map_arena();
            if self.env.profile_bytes > 0 {
                self.emit_word(i_type(0, S11, F3_ADD, S9, OP_OP_IMM));
                self.load_imm(T0, self.env.profile_bytes as u64);
                self.emit_word(r_type(0, T0, S11, F3_ADD, S11, OP_OP));
            }
        }
        if self.func.src.span != 0 {
            self.lines.push(LineEntry {
                offset: 0,
                span: self.func.src.span,
                scope: 0,
            });
        }
        self.emit_prologue()?;

        for bi in 0..self.func.blocks.len() {
            let blk = &self.func.blocks[bi];
            self.labels.insert(blk.label.clone(), self.code.len());
            self.next_label = if bi + 1 < self.func.blocks.len() {
                self.func.blocks[bi + 1].label.clone()
            } else {
                String::new()
            };
            let first = if bi == 0 { param_head(blk) } else { 0 };
            let tail = is_tail_jump(self.func, self.is_entry, &self.env.sigs, blk);
            for ii in first..blk.insts.len() {
                let inst = &blk.insts[ii];
                if inst.pos != 0 && self.lines.last().is_none_or(|l| l.span != inst.pos) {
                    self.lines.push(LineEntry {
                        offset: self.code.len(),
                        span: inst.pos,
                        scope: inst.scope,
                    });
                }
                if tail && ii + 1 == blk.insts.len() {
                    self.tail_call(inst).map_err(|err| {
                        EncodeError::enc(format!("{}/{}: {err}", self.func.name, blk.label))
                    })?;
                } else {
                    self.instruction(inst).map_err(|err| {
                        EncodeError::enc(format!("{}/{}: {err}", self.func.name, blk.label))
                    })?;
                }
            }
            if tail {
                continue;
            }
            self.terminator(&blk.term)
                .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", self.func.name, blk.label)))?;
        }
        Ok(())
    }

    fn load_imm(&mut self, rd: u32, value: u64) {
        let v = value as i64;
        if fits_imm12(v) {
            self.emit_word(i_type(value as u32, ZERO, F3_ADD, rd, OP_OP_IMM));
            return;
        }
        if v == (v as i32) as i64 {
            let hi = ((v.wrapping_add(0x800) >> 12) as u32) & 0xf_ffff;
            let lo = (value as u32) & 0xfff;
            self.emit_word(u_type(hi, rd, OP_LUI));
            if lo != 0 {
                self.emit_word(i_type(lo, rd, F3_ADD, rd, OP_OP_IMM32));
            }
            return;
        }
        let lo = (v << 52) >> 52;
        let mut upper = v.wrapping_sub(lo) >> 12;
        let mut shift = 12u32;
        while (upper & 1) == 0 {
            upper >>= 1;
            shift += 1;
        }
        self.load_imm(rd, upper as u64);
        self.emit_word(i_type(shift, rd, F3_SLL, rd, OP_OP_IMM));
        if lo != 0 {
            self.emit_word(i_type(lo as u32, rd, F3_ADD, rd, OP_OP_IMM));
        }
    }

    fn adjust_sp(&mut self, delta: i64) {
        if fits_imm12(delta) {
            self.emit_word(i_type(delta as u32, SP, F3_ADD, SP, OP_OP_IMM));
            return;
        }
        let mag = delta.unsigned_abs();
        self.load_imm(T0, mag);
        if delta < 0 {
            self.emit_word(r_type(F7_SUB, T0, SP, F3_ADD, SP, OP_OP));
        } else {
            self.emit_word(r_type(0, T0, SP, F3_ADD, SP, OP_OP));
        }
    }

    fn stack_disp(&self, slot: usize) -> Result<usize, EncodeError> {
        let disp = self.slot_base + slot;
        if !slot.is_multiple_of(8) || disp + 8 > self.frame {
            return Err(EncodeError::enc(format!("stack slot {slot} outside frame")));
        }
        Ok(disp)
    }

    fn load_sp(&mut self, rd: u32, offset: usize) -> Result<(), EncodeError> {
        if !fits_imm12(offset as i64) {
            return Err(EncodeError::enc(format!("stack offset {offset} out of range")));
        }
        self.emit_word(i_type(offset as u32, SP, F3_LD, rd, OP_LOAD));
        Ok(())
    }

    fn store_sp(&mut self, rs2: u32, offset: usize) -> Result<(), EncodeError> {
        if !fits_imm12(offset as i64) {
            return Err(EncodeError::enc(format!("stack offset {offset} out of range")));
        }
        self.emit_word(s_type(offset as u32, rs2, SP, F3_SD, OP_STORE));
        Ok(())
    }

    fn load_slot(&mut self, rd: u32, slot: usize) -> Result<(), EncodeError> {
        let disp = self.stack_disp(slot)?;
        if fits_imm12(disp as i64) {
            self.emit_word(i_type(disp as u32, SP, F3_LD, rd, OP_LOAD));
            return Ok(());
        }
        self.load_imm(rd, disp as u64);
        self.emit_word(r_type(0, SP, rd, F3_ADD, rd, OP_OP));
        self.emit_word(i_type(0, rd, F3_LD, rd, OP_LOAD));
        Ok(())
    }

    fn store_slot(&mut self, rs2: u32, slot: usize, scratch: u32) -> Result<(), EncodeError> {
        let disp = self.stack_disp(slot)?;
        if fits_imm12(disp as i64) {
            self.emit_word(s_type(disp as u32, rs2, SP, F3_SD, OP_STORE));
            return Ok(());
        }
        let addr = if scratch == rs2 {
            if T2 == rs2 { T1 } else { T2 }
        } else {
            scratch
        };
        self.load_imm(addr, disp as u64);
        self.emit_word(r_type(0, SP, addr, F3_ADD, addr, OP_OP));
        self.emit_word(s_type(0, rs2, addr, F3_SD, OP_STORE));
        Ok(())
    }

    fn load_into_reg(&mut self, op: RvOp, rd: u32) -> Result<(), EncodeError> {
        match op {
            RvOp::Reg(r) => {
                if r != rd {
                    self.emit_word(i_type(0, r, F3_ADD, rd, OP_OP_IMM));
                }
                Ok(())
            }
            RvOp::Imm(v) => {
                self.load_imm(rd, v);
                Ok(())
            }
            RvOp::Slot(s) => self.load_slot(rd, s),
            RvOp::Stack(off) => self.load_sp(rd, off),
            RvOp::Fp(f) => {
                self.emit_word(fp_type(0x71, 0, f, 0, rd));
                Ok(())
            }
        }
    }

    fn operand_reg(&mut self, op: RvOp, fallback: u32) -> Result<u32, EncodeError> {
        match op {
            RvOp::Reg(r) => Ok(r),
            RvOp::Imm(0) => Ok(ZERO),
            _ => {
                self.load_into_reg(op, fallback)?;
                Ok(fallback)
            }
        }
    }

    fn reg_of(&mut self, op: RvOp, scratch: u32) -> Result<u32, EncodeError> {
        match op {
            RvOp::Reg(r) => Ok(r),
            _ => {
                self.load_into_reg(op, scratch)?;
                Ok(scratch)
            }
        }
    }

    fn store(&mut self, dst: RvOp, src: u32, scratch: u32) -> Result<(), EncodeError> {
        match dst {
            RvOp::Reg(r) => {
                if r != src {
                    self.emit_word(i_type(0, src, F3_ADD, r, OP_OP_IMM));
                }
                Ok(())
            }
            RvOp::Slot(s) => self.store_slot(src, s, scratch),
            RvOp::Stack(off) => self.store_sp(src, off),
            RvOp::Fp(f) => {
                self.emit_word(fp_type(0x79, 0, src, 0, f));
                Ok(())
            }
            RvOp::Imm(_) => Err(EncodeError::enc("invalid RISC-V assignment destination")),
        }
    }

    fn fp_in(&mut self, op: RvOp, f: u32, scratch: u32) -> Result<u32, EncodeError> {
        match op {
            RvOp::Fp(r) => Ok(r),
            RvOp::Slot(s) => {
                let disp = self.stack_disp(s)?;
                if fits_imm12(disp as i64) {
                    self.emit_word(i_type(disp as u32, SP, F3_D, f, OP_LOAD_FP));
                    return Ok(f);
                }
                let r = self.operand_reg(op, scratch)?;
                self.emit_word(fp_type(0x79, 0, r, 0, f));
                Ok(f)
            }
            _ => {
                let r = self.operand_reg(op, scratch)?;
                self.emit_word(fp_type(0x79, 0, r, 0, f));
                Ok(f)
            }
        }
    }

    fn mov(&mut self, dst: RvOp, src: RvOp) -> Result<(), EncodeError> {
        if dst == src {
            return Ok(());
        }
        if let RvOp::Fp(df) = dst {
            let f = self.fp_in(src, df, T0)?;
            if f != df {
                self.emit_word(fp_type(0x11, f, f, 0, df));
            }
            return Ok(());
        }
        if let (RvOp::Slot(s), RvOp::Fp(sf)) = (dst, src)
            && let Ok(disp) = self.stack_disp(s)
            && fits_imm12(disp as i64)
        {
            self.emit_word(s_type(disp as u32, sf, SP, F3_D, OP_STORE_FP));
            return Ok(());
        }
        if let RvOp::Reg(dr) = dst {
            return self.load_into_reg(src, dr);
        }
        let r = self.operand_reg(src, T0)?;
        self.store(dst, r, T1)
    }

    fn parallel_move(&mut self, moves: Vec<(RvOp, RvOp)>) -> Result<(), EncodeError> {
        let mut pending: Vec<(RvOp, RvOp)> = moves.into_iter().filter(|&(d, s)| d != s).collect();
        while !pending.is_empty() {
            let mut progress = false;
            let mut i = 0;
            while i < pending.len() {
                let dst = pending[i].0;
                let read = pending
                    .iter()
                    .enumerate()
                    .any(|(j, &(_, s))| j != i && s == dst);
                if read {
                    i += 1;
                    continue;
                }
                let (d, s) = pending.remove(i);
                self.mov(d, s)?;
                progress = true;
            }
            if !progress {
                let parked = pending[0].1;
                self.load_into_reg(parked, T2)?;
                for (_, s) in &mut pending {
                    if *s == parked {
                        *s = RvOp::Reg(T2);
                    }
                }
            }
        }
        Ok(())
    }

    fn save_restore(&mut self, load: bool, r: u32, offset: usize) -> Result<(), EncodeError> {
        if r < F0_COLOR {
            if load {
                self.load_sp(r, offset)
            } else {
                self.store_sp(r, offset)
            }
        } else {
            if !fits_imm12(offset as i64) {
                return Err(EncodeError::enc(format!("stack offset {offset} out of range")));
            }
            let f = r - F0_COLOR;
            if load {
                self.emit_word(i_type(offset as u32, SP, F3_D, f, OP_LOAD_FP));
            } else {
                self.emit_word(s_type(offset as u32, f, SP, F3_D, OP_STORE_FP));
            }
            Ok(())
        }
    }

    fn emit_prologue(&mut self) -> Result<(), EncodeError> {
        if self.frame > 4096 {
            // §5.3 stack-probe loop: step sp down 4096 bytes per iteration and touch [sp].
            let pages = self.frame / 4096;
            let tail = self.frame % 4096;
            self.load_imm(T0, pages as u64);
            self.load_imm(T1, (-4096i64) as u64);
            // .probe_loop:
            self.emit_word(r_type(0, T1, SP, F3_ADD, SP, OP_OP)); // add sp, sp, t1
            self.emit_word(s_type(0, ZERO, SP, F3_SD, OP_STORE)); // sd zero, 0(sp)
            self.emit_word(i_type(0xfff, T0, F3_ADD, T0, OP_OP_IMM)); // addi t0, t0, -1
            self.emit_word(b_type(-12, ZERO, T0, F3_BNE, OP_BRANCH)); // bne t0, zero, -12
            if tail > 0 {
                self.adjust_sp(-(tail as i64));
                self.emit_word(s_type(0, ZERO, SP, F3_SD, OP_STORE)); // sd zero, 0(sp)
            }
        } else if self.frame > 0 {
            self.adjust_sp(-(self.frame as i64));
        }
        let saved = self.saved.clone();
        for (i, &r) in saved.iter().enumerate() {
            self.save_restore(false, r, self.out + 8 * i)?;
        }
        if self.func.c.is_some() {
            self.c_enter();
        }
        let locs = self.rf.arg_locs(&self.func.signature());
        let mut moves = Vec::new();
        let head = param_head(&self.func.blocks[0]);
        for inst in &self.func.blocks[0].insts[..head] {
            let dst = self.operand(inst.dst)?;
            let idx = inst.b.as_imm().unwrap_or(0) as usize;
            let loc = locs.get(idx).copied().unwrap_or(-1);
            let src = if loc >= 0 {
                self.operand(Value::VReg(loc as u32))?
            } else {
                RvOp::Stack(self.frame + 8 * (-1 - loc) as usize)
            };
            moves.push((dst, src));
        }
        self.parallel_move(moves)
    }

    fn emit_epilogue(&mut self) -> Result<(), EncodeError> {
        if self.func.c.is_some() {
            self.c_leave();
        }
        let saved = self.saved.clone();
        for (i, &r) in saved.iter().enumerate() {
            self.save_restore(true, r, self.out + 8 * i)?;
        }
        let free = self.frame + self.pop_bytes;
        if free > 0 {
            self.adjust_sp(free as i64);
        }
        self.emit_word(RV_RET);
        Ok(())
    }

    fn popped(&mut self, sig: &Signature) {
        let pops = 8 * self.rf.popped(sig);
        if pops > 0 {
            self.adjust_sp(-(pops as i64));
        }
    }

    // --- C ABI Boundary ---

    fn record_address(&mut self) {
        self.emit_word(i_type(VARIANT1_ARENA_RECORD as u32, TP, F3_ADD, T0, OP_OP_IMM));
    }

    fn access_t0(&mut self, store: bool, r: u32, disp: usize) {
        if r >= F0_COLOR {
            let f = r - F0_COLOR;
            if store {
                self.emit_word(s_type(disp as u32, f, T0, F3_D, OP_STORE_FP));
            } else {
                self.emit_word(i_type(disp as u32, T0, F3_D, f, OP_LOAD_FP));
            }
        } else if store {
            self.emit_word(s_type(disp as u32, r, T0, F3_SD, OP_STORE));
        } else {
            self.emit_word(i_type(disp as u32, T0, F3_LD, r, OP_LOAD));
        }
    }

    fn c_enter(&mut self) {
        let regs = c_arena_colors(Target::RiscV64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.record_address();
            for (i, r) in regs.into_iter().enumerate() {
                self.access_t0(false, r, 8 * i);
            }
        }
    }

    fn c_leave(&mut self) {
        if self.env.heap {
            self.record_address();
            self.access_t0(true, S11, 0);
        }
    }

    fn c_call_before(&mut self) {
        let regs = c_arena_colors(Target::RiscV64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.record_address();
            for (i, r) in regs.into_iter().enumerate() {
                self.access_t0(true, r, 8 * i);
            }
        }
    }

    fn c_call_after(&mut self, sig: &Signature) -> Result<(), EncodeError> {
        if let Some(c) = &sig.c
            && c.ret_buf >= 0
        {
            let off = 8 * (-1 - c.locs[c.ret_buf as usize]) as usize;
            self.load_sp(T0, off)?;
            for (i, &r) in c.results.iter().enumerate() {
                self.access_t0(true, r as u32, 8 * i);
            }
        }
        if self.env.heap {
            self.record_address();
            self.access_t0(false, S11, 0);
        }
        Ok(())
    }

    // --- Runtime Setup ---

    fn emit_address(&mut self, rd: u32, sym: &str) {
        let at = self.code.len();
        self.emit_word(u_type(0, rd, OP_AUIPC));
        self.emit_word(i_type(0, rd, F3_ADD, rd, OP_OP_IMM));
        self.patches.push(RvPatch {
            kind: RvPatchKind::Data,
            at,
            target: sym.to_owned(),
        });
    }

    fn call_symbol(&mut self, target: &str) {
        let at = self.code.len();
        self.emit_word(u_type(0, RA, OP_AUIPC));
        self.emit_word(i_type(0, RA, 0, RA, OP_JALR));
        self.patches.push(RvPatch {
            kind: RvPatchKind::PcRel,
            at,
            target: target.to_owned(),
        });
    }

    fn map_arena(&mut self) {
        if self.env.freestanding {
            self.emit_address(S11, RT_ARENA_START);
            self.emit_address(S10, RT_ARENA_END);
            return;
        }
        self.load_imm(A1, ARENA_RESERVE);
        let lp = self.code.len();
        self.load_imm(A0, 0);
        self.load_imm(A2, MMAP_PROT);
        self.load_imm(A3, MMAP_FLAGS);
        self.load_imm(A3 + 1, u64::MAX);
        self.load_imm(A3 + 2, 0);
        self.load_imm(A7, GENERIC_MMAP);
        self.emit_word(RV_ECALL);
        self.load_imm(T0, !4095u64);
        let ok_at = self.code.len();
        self.emit_word(b_type(0, T0, A0, F3_BLTU, OP_BRANCH));
        self.emit_word(i_type(1, A1, F3_SRL, A1, OP_OP_IMM));
        self.load_imm(T0, ARENA_MINIMUM);
        let back_at = self.code.len();
        self.emit_word(b_type(0, T0, A1, F3_BGEU, OP_BRANCH));
        self.load_imm(A0, ALLOC_TRAP_CODE);
        self.load_imm(A7, GENERIC_EXIT_GROUP);
        self.emit_word(RV_ECALL);
        let done = self.code.len();
        self.patch_local_branch(ok_at, done);
        self.patch_local_branch(back_at, lp);
        self.emit_word(i_type(0, A0, F3_ADD, S11, OP_OP_IMM));
        self.emit_word(r_type(0, A1, A0, F3_ADD, S10, OP_OP));
    }

    fn install_stack_guard(&mut self) {
        let skip_at = self.code.len();
        self.emit_word(j_type(0, ZERO, OP_JAL));
        let handler = self.code.len();
        self.load_imm(A0, STACK_OVERFLOW_EXIT_CODE);
        self.load_imm(A7, GENERIC_EXIT_GROUP);
        self.emit_word(RV_ECALL);
        let after_handler = self.code.len();
        self.patch_local_jump(skip_at, after_handler);

        self.load_imm(A0, 0);
        self.load_imm(A1, ALT_STACK_BYTES);
        self.load_imm(A2, MMAP_PROT);
        self.load_imm(A3, MMAP_ANON_FLAGS);
        self.load_imm(A3 + 1, u64::MAX);
        self.load_imm(A3 + 2, 0);
        self.load_imm(A7, GENERIC_MMAP);
        self.emit_word(RV_ECALL);
        self.load_imm(T0, !4095u64);
        let ok_at = self.code.len();
        self.emit_word(b_type(0, T0, A0, F3_BLTU, OP_BRANCH));
        self.load_imm(A0, ALLOC_TRAP_CODE);
        self.load_imm(A7, GENERIC_EXIT_GROUP);
        self.emit_word(RV_ECALL);
        let mapped = self.code.len();
        self.patch_local_branch(ok_at, mapped);

        self.adjust_sp(-64);
        self.emit_word(s_type(0, A0, SP, F3_SD, OP_STORE));
        self.emit_word(s_type(8, ZERO, SP, F3_SD, OP_STORE));
        self.load_imm(T0, ALT_STACK_BYTES);
        self.emit_word(s_type(16, T0, SP, F3_SD, OP_STORE));
        self.emit_word(i_type(0, SP, F3_ADD, A0, OP_OP_IMM));
        self.load_imm(A1, 0);
        self.load_imm(A7, GENERIC_SIGALTSTACK);
        self.emit_word(RV_ECALL);

        let auipc_at = self.code.len();
        let rel = handler as i64 - auipc_at as i64;
        let hi = ((rel + 0x800) >> 12) as u32 & 0xf_ffff;
        let lo = (rel as u32) & 0xfff;
        self.emit_word(u_type(hi, T0, OP_AUIPC));
        self.emit_word(i_type(lo, T0, F3_ADD, T0, OP_OP_IMM));
        self.emit_word(s_type(0, T0, SP, F3_SD, OP_STORE));
        self.load_imm(T1, SA_ONSTACK);
        self.emit_word(s_type(8, T1, SP, F3_SD, OP_STORE));
        self.emit_word(s_type(16, ZERO, SP, F3_SD, OP_STORE));
        self.emit_word(s_type(24, ZERO, SP, F3_SD, OP_STORE));
        for sig in [SIG_SEGV, SIG_BUS] {
            self.load_imm(A0, sig);
            self.emit_word(i_type(0, SP, F3_ADD, A1, OP_OP_IMM));
            self.load_imm(A2, 0);
            self.load_imm(A3, 8);
            self.load_imm(A7, GENERIC_RT_SIGACTION);
            self.emit_word(RV_ECALL);
        }
        self.adjust_sp(64);
    }

    // --- Instructions ---

    fn add_scaled(&mut self, rd: u32, base: u32, index: u32) {
        if self.env.cpu.contains(Features::ZBA) {
            self.emit_word(r_type(F7_ZBA, base, index, F3_SH3ADD, rd, OP_OP));
            return;
        }
        self.emit_word(i_type(3, index, F3_SLL, index, OP_OP_IMM));
        self.emit_word(r_type(0, index, base, F3_ADD, rd, OP_OP));
    }

    fn czero(&mut self, nez: bool, rd: u32, v: u32, cond: u32) {
        let f3 = if nez { F3_CZNEZ } else { F3_CZEQZ };
        self.emit_word(r_type(F7_ZICOND, cond, v, f3, rd, OP_OP));
    }

    fn instruction(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        match inst.op {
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
            | Opcode::FloatToInt => self.float_op(inst),
            Opcode::Mov => {
                let dst = self.operand(inst.dst)?;
                let src = self.operand(inst.a)?;
                self.mov(dst, src)
            }
            Opcode::Popcnt | Opcode::Clz | Opcode::Ctz => {
                if !self.env.cpu.contains(Features::ZBB) {
                    return Err(EncodeError::enc(format!(
                        "riscv64: {} requires Zbb CPU feature",
                        inst.op
                    )));
                }
                let dst = self.operand(inst.dst)?;
                let a = self.operand(inst.a)?;
                let x = self.operand_reg(a, T0)?;
                let imm = match inst.op {
                    Opcode::Clz => 0x600u32,
                    Opcode::Ctz => 0x601,
                    _ => 0x602,
                };
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                self.emit_word(i_type(imm, x, F3_SLL, rd, OP_OP_IMM));
                self.store(dst, rd, T1)
            }
            Opcode::AndNot => {
                if !self.env.cpu.contains(Features::ZBB) {
                    return Err(EncodeError::enc(
                        "riscv64: andn requires Zbb CPU feature",
                    ));
                }
                let dst = self.operand(inst.dst)?;
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                let x = self.operand_reg(a, T0)?;
                let y = self.operand_reg(b, T2)?;
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                self.emit_word(r_type(F7_ZBB, y, x, F3_ANDN, rd, OP_OP));
                self.store(dst, rd, T1)
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::MulHi
            | Opcode::UMulHi
            | Opcode::Div
            | Opcode::Mod
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::Sar => {
                let dst = self.operand(inst.dst)?;
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                self.arithmetic(inst.op, dst, a, b)
            }
            Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe => {
                let cond = Cond::of_set_op(inst.op).unwrap();
                let dst = self.operand(inst.dst)?;
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                self.setcc(cond, dst, a, b)
            }
            Opcode::Select => self.select_value(inst),
            Opcode::Call => self.call(inst),
            Opcode::Argv => {
                let dst = self.operand(inst.dst)?;
                self.load_imm(T0, self.argv_base as u64);
                self.emit_word(r_type(0, T0, SP, F3_ADD, T0, OP_OP));
                self.store(dst, T0, T1)
            }
            Opcode::Alloc | Opcode::Load | Opcode::Store | Opcode::HeapMark | Opcode::HeapReset => {
                self.memory_op(inst)
            }
            Opcode::LoadByte => {
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                let dst = self.operand(inst.dst)?;
                self.load_into_reg(a, T0)?;
                self.load_into_reg(b, T1)?;
                self.emit_word(r_type(0, T1, T0, F3_ADD, T0, OP_OP));
                self.emit_word(i_type(0, T0, F3_LBU, T0, OP_LOAD));
                self.store(dst, T0, T1)
            }
            Opcode::StoreByte => {
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                let c = self.operand(inst.c)?;
                self.load_into_reg(a, T0)?;
                self.load_into_reg(b, T1)?;
                self.emit_word(r_type(0, T1, T0, F3_ADD, T0, OP_OP));
                self.load_into_reg(c, T2)?;
                self.emit_word(s_type(0, T2, T0, 0, OP_STORE));
                Ok(())
            }
            Opcode::Fence => {
                if inst.target == hi_mir::FENCE_IO {
                    self.patches.push(RvPatch {
                        kind: RvPatchKind::Device,
                        at: self.code.len(),
                        target: String::new(),
                    });
                    self.emit_word(RV_FENCE_IORW);
                } else {
                    self.emit_word(RV_FENCE_RWRW);
                }
                Ok(())
            }
            Opcode::FuncAddr => {
                let dst = self.operand(inst.dst)?;
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                let at = self.code.len();
                self.emit_word(u_type(0, rd, OP_AUIPC));
                self.emit_word(i_type(0, rd, F3_ADD, rd, OP_OP_IMM));
                self.patches.push(RvPatch {
                    kind: RvPatchKind::Func,
                    at,
                    target: inst.target.clone(),
                });
                self.store(dst, rd, T1)
            }
            Opcode::CallIndirect => self.call_indirect(inst),
            Opcode::MMIORead => self.mmio_read(inst),
            Opcode::MMIOWrite => self.mmio_write(inst),
            Opcode::Prefetch => {
                if !self.env.cpu.contains(Features::ZICBOP) {
                    return Ok(());
                }
                let a = self.operand(inst.a)?;
                let b = self.operand(inst.b)?;
                self.load_into_reg(a, T0)?;
                self.load_into_reg(b, T1)?;
                self.add_scaled(T0, T0, T1);
                self.emit_word(RV_PREFETCH_R | (T0 << 15));
                Ok(())
            }
            Opcode::Vector => {
                if !self.env.cpu.contains(Features::V) {
                    return Err(EncodeError::enc(
                        "vector instruction on RISC-V without V extension",
                    ));
                }
                self.rvv_vector(inst)
            }
            Opcode::Sys => self.sys(inst),
            Opcode::Atomic => self.atomic(inst),
            Opcode::Spawn => self.spawn(inst),
            Opcode::Join => self.join(inst),
            Opcode::ProfileBase => {
                let dst = self.operand(inst.dst)?;
                self.store(dst, S9, T1)
            }
            Opcode::DataAddr => {
                let dst = self.operand(inst.dst)?;
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                self.emit_address(rd, &inst.target);
                self.store(dst, rd, T1)
            }
            Opcode::LoadParam => {
                Err(EncodeError::enc("parameter load outside entry block head"))
            }
            Opcode::Phi => Err(EncodeError::enc("phi reached RISC-V encoder")),
            other => Err(EncodeError::enc(format!("unsupported RISC-V opcode {other}"))),
        }
    }

    fn arithmetic(&mut self, op: Opcode, dst: RvOp, a: RvOp, b: RvOp) -> Result<(), EncodeError> {
        let (f7, f3, imm_ok) = match op {
            Opcode::Add => (0, F3_ADD, true),
            Opcode::Sub => (F7_SUB, F3_ADD, false),
            Opcode::Mul => (F7_M, F3_MUL, false),
            Opcode::MulHi => (F7_M, F3_MULH, false),
            Opcode::UMulHi => (F7_M, F3_MULHU, false),
            Opcode::Div => (F7_M, F3_DIV, false),
            Opcode::Mod => (F7_M, F3_REM, false),
            Opcode::And => (0, F3_AND, true),
            Opcode::Or => (0, F3_OR, true),
            Opcode::Xor => (0, F3_XOR, true),
            Opcode::Shl => (0, F3_SLL, true),
            Opcode::Sar => (F7_SRA, F3_SRA, true),
            _ => return Err(EncodeError::enc(format!("unsupported ALU op {op}"))),
        };
        let left = self.operand_reg(a, T0)?;
        let rd = match dst {
            RvOp::Reg(r) => r,
            _ => T0,
        };
        if matches!(op, Opcode::Shl | Opcode::Sar)
            && let RvOp::Imm(imm) = b
        {
            self.emit_word(i_type((f7 << 5) | ((imm & 63) as u32), left, f3, rd, OP_OP_IMM));
            return self.store(dst, rd, T1);
        }
        if op == Opcode::Sub
            && let RvOp::Imm(imm) = b
        {
            let neg = (imm as i64).wrapping_neg();
            if fits_imm12(neg) && (imm as i64) != -2048 {
                self.emit_word(i_type(neg as u32, left, F3_ADD, rd, OP_OP_IMM));
                return self.store(dst, rd, T1);
            }
        }
        if imm_ok
            && let RvOp::Imm(imm) = b
            && fits_imm12(imm as i64)
        {
            self.emit_word(i_type(imm as u32, left, f3, rd, OP_OP_IMM));
            return self.store(dst, rd, T1);
        }
        let right = self.operand_reg(b, T2)?;
        self.emit_word(r_type(f7, right, left, f3, rd, OP_OP));
        self.store(dst, rd, T1)
    }

    fn cond_bit(&mut self, cond: Cond, rd: u32, left: u32, right: u32) -> Result<bool, EncodeError> {
        match cond {
            Cond::NZ => {
                self.emit_word(r_type(0, left, ZERO, F3_SLTU, rd, OP_OP));
                Ok(false)
            }
            Cond::Eq | Cond::Ne => {
                let diff = if right != ZERO {
                    self.emit_word(r_type(0, right, left, F3_XOR, rd, OP_OP));
                    rd
                } else {
                    left
                };
                if cond == Cond::Eq {
                    self.emit_word(i_type(1, diff, F3_SLTU, rd, OP_OP_IMM));
                } else {
                    self.emit_word(r_type(0, diff, ZERO, F3_SLTU, rd, OP_OP));
                }
                Ok(false)
            }
            Cond::Lt => {
                self.emit_word(r_type(0, right, left, F3_SLT, rd, OP_OP));
                Ok(false)
            }
            Cond::Gt => {
                self.emit_word(r_type(0, left, right, F3_SLT, rd, OP_OP));
                Ok(false)
            }
            Cond::Le => {
                self.emit_word(r_type(0, left, right, F3_SLT, rd, OP_OP));
                Ok(true)
            }
            Cond::Ge => {
                self.emit_word(r_type(0, right, left, F3_SLT, rd, OP_OP));
                Ok(true)
            }
            Cond::TestZ | Cond::TestNZ => {
                self.emit_word(r_type(0, right, left, F3_AND, rd, OP_OP));
                if cond == Cond::TestZ {
                    self.emit_word(i_type(1, rd, F3_SLTU, rd, OP_OP_IMM));
                } else {
                    self.emit_word(r_type(0, rd, ZERO, F3_SLTU, rd, OP_OP));
                }
                Ok(false)
            }
        }
    }

    fn setcc(&mut self, cond: Cond, dst: RvOp, a: RvOp, b: RvOp) -> Result<(), EncodeError> {
        let left = self.operand_reg(a, T1)?;
        let right = self.operand_reg(b, T2)?;
        let rd = match dst {
            RvOp::Reg(r) => r,
            _ => T0,
        };
        if self.cond_bit(cond, rd, left, right)? {
            self.emit_word(i_type(1, rd, F3_XOR, rd, OP_OP_IMM));
        }
        self.store(dst, rd, T1)
    }

    fn select_value(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let dst = self.operand(inst.dst)?;
        let a = self.operand(inst.a)?;
        let c = self.operand(inst.c)?;
        let d = self.operand(inst.d)?;
        let left = self.operand_reg(a, T1)?;
        if self.env.cpu.contains(Features::ZICOND) {
            let (cond, inverted) = if inst.cmp == Cond::NZ {
                if left == T1 {
                    self.emit_word(i_type(0, T1, F3_ADD, T0, OP_OP_IMM));
                    (T0, false)
                } else {
                    (left, false)
                }
            } else {
                let b = self.operand(inst.b)?;
                let right = self.operand_reg(b, T2)?;
                let inv = self.cond_bit(inst.cmp, T0, left, right)?;
                (T0, inv)
            };
            let mut on_true = self.operand_reg(c, T1)?;
            let mut on_false = self.operand_reg(d, T2)?;
            if inverted {
                std::mem::swap(&mut on_true, &mut on_false);
            }
            self.czero(false, T1, on_true, cond);
            self.czero(true, T2, on_false, cond);
            let rd = match dst {
                RvOp::Reg(r) => r,
                _ => T0,
            };
            self.emit_word(r_type(0, T2, T1, F3_OR, rd, OP_OP));
            return self.store(dst, rd, T1);
        }
        let right = if inst.cmp == Cond::NZ {
            ZERO
        } else {
            let b = self.operand(inst.b)?;
            self.operand_reg(b, T2)?
        };
        let inverted = self.cond_bit(inst.cmp, T0, left, right)?;
        if inverted {
            self.emit_word(i_type(0xfff, T0, F3_ADD, T0, OP_OP_IMM));
        } else {
            self.emit_word(r_type(F7_SUB, T0, ZERO, F3_ADD, T0, OP_OP));
        }
        let on_true = self.operand_reg(c, T1)?;
        let on_false = self.operand_reg(d, T2)?;
        self.emit_word(r_type(0, on_false, on_true, F3_XOR, T1, OP_OP));
        self.emit_word(r_type(0, T0, T1, F3_AND, T1, OP_OP));
        let rd = match dst {
            RvOp::Reg(r) => r,
            _ => T0,
        };
        self.emit_word(r_type(0, on_false, T1, F3_XOR, rd, OP_OP));
        self.store(dst, rd, T1)
    }

    // --- Floating Point (D-extension) ---

    fn float_op(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if inst.dst.is_none() {
            return Ok(());
        }
        let dst = self.operand(inst.dst)?;
        let a = self.operand(inst.a)?;
        let fp_out = match dst {
            RvOp::Fp(f) => f,
            _ => FT0,
        };
        match inst.op {
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
                let b = self.operand(inst.b)?;
                let f7 = match inst.op {
                    Opcode::FAdd => 0x01,
                    Opcode::FSub => 0x05,
                    Opcode::FMul => 0x09,
                    _ => 0x0d,
                };
                let fa = self.fp_in(a, FT0, T0)?;
                let fb = self.fp_in(b, FT1, T1)?;
                self.emit_word(fp_type(f7, fb, fa, ROUND_RNE, fp_out));
                self.mov(dst, RvOp::Fp(fp_out))
            }
            Opcode::FSqrt => {
                let fa = self.fp_in(a, FT0, T0)?;
                self.emit_word(fp_type(0x2d, 0, fa, ROUND_RNE, fp_out));
                self.mov(dst, RvOp::Fp(fp_out))
            }
            Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => {
                let b = self.operand(inst.b)?;
                let f3 = match inst.op {
                    Opcode::FEq | Opcode::FNe => 2,
                    Opcode::FLt => 1,
                    _ => 0,
                };
                let fa = self.fp_in(a, FT0, T0)?;
                let fb = self.fp_in(b, FT1, T1)?;
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                self.emit_word(fp_type(0x51, fb, fa, f3, rd));
                if inst.op == Opcode::FNe {
                    self.emit_word(i_type(1, rd, F3_XOR, rd, OP_OP_IMM));
                }
                self.store(dst, rd, T1)
            }
            Opcode::IntToFloat => {
                let r = self.operand_reg(a, T0)?;
                self.emit_word(fp_type(0x69, 2, r, ROUND_RNE, fp_out));
                self.mov(dst, RvOp::Fp(fp_out))
            }
            Opcode::FloatToInt => {
                let fa = self.fp_in(a, FT0, T0)?;
                self.emit_word(fp_type(0x61, 2, fa, ROUND_RTZ, T0));
                self.emit_word(fp_type(0x51, fa, fa, 2, T1));
                self.emit_word(r_type(F7_SUB, T1, ZERO, F3_ADD, T1, OP_OP));
                let rd = match dst {
                    RvOp::Reg(r) => r,
                    _ => T0,
                };
                self.emit_word(r_type(0, T1, T0, F3_AND, rd, OP_OP));
                self.store(dst, rd, T1)
            }
            _ => Ok(()),
        }
    }

    // --- Memory, Arena, MMIO ---

    fn memory_op(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let dst = if inst.dst.is_none() {
            None
        } else {
            Some(self.operand(inst.dst)?)
        };
        if inst.op == Opcode::HeapMark {
            if let Some(d) = dst {
                return self.store(d, S11, T1);
            }
            return Ok(());
        }
        let a = self.operand(inst.a)?;
        match inst.op {
            Opcode::HeapReset => return self.load_into_reg(a, S11),
            Opcode::Alloc => {
                self.emit_word(r_type(F7_SUB, S11, S10, F3_ADD, T0, OP_OP));
                self.emit_word(i_type(3, T0, F3_SRL, T0, OP_OP_IMM));
                self.load_into_reg(a, T1)?;
                let bgeu = self.code.len();
                self.emit_word(0);
                if self.flush {
                    self.call_symbol(RT_FLUSH);
                }
                self.emit_word(i_type(ALLOC_TRAP_CODE as u32, ZERO, F3_ADD, A0, OP_OP_IMM));
                if self.env.freestanding {
                    self.call_symbol(RT_HALT);
                } else {
                    self.emit_word(i_type(
                        GENERIC_EXIT_GROUP as u32,
                        ZERO,
                        F3_ADD,
                        A7,
                        OP_OP_IMM,
                    ));
                    self.emit_word(RV_ECALL);
                }
                let ok = self.code.len();
                let word = b_type(ok as i64 - bgeu as i64, T1, T0, F3_BGEU, OP_BRANCH);
                self.code[bgeu..bgeu + 4].copy_from_slice(&word.to_le_bytes());
                self.emit_word(i_type(0, T1, F3_ADD, T2, OP_OP_IMM));
                self.add_scaled(T2, S11, T2);
                if let Some(d) = dst {
                    self.store(d, S11, T1)?;
                }
                self.emit_word(i_type(0, T2, F3_ADD, S11, OP_OP_IMM));
                return Ok(());
            }
            _ => {}
        }
        let b = self.operand(inst.b)?;
        self.load_into_reg(a, T0)?;
        let off = if let RvOp::Imm(imm) = b
            && fits_imm12((imm as i64).wrapping_mul(8))
        {
            (imm as i64) * 8
        } else {
            self.load_into_reg(b, T1)?;
            self.add_scaled(T0, T0, T1);
            0
        };
        if inst.op == Opcode::Load {
            let d = dst.unwrap();
            if let RvOp::Fp(f) = d {
                self.emit_word(i_type(off as u32, T0, F3_D, f, OP_LOAD_FP));
                return Ok(());
            }
            let rd = match d {
                RvOp::Reg(r) => r,
                _ => T2,
            };
            self.emit_word(i_type(off as u32, T0, F3_LD, rd, OP_LOAD));
            return self.store(d, rd, T1);
        }
        let c = self.operand(inst.c)?;
        if let RvOp::Fp(f) = c {
            self.emit_word(s_type(off as u32, f, T0, F3_D, OP_STORE_FP));
            return Ok(());
        }
        let src = match c {
            RvOp::Reg(r) => r,
            RvOp::Imm(0) => ZERO,
            _ => {
                self.load_into_reg(c, T2)?;
                T2
            }
        };
        self.emit_word(s_type(off as u32, src, T0, F3_SD, OP_STORE));
        Ok(())
    }

    fn mmio_read(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let a = self.operand(inst.a)?;
        let dst = self.operand(inst.dst)?;
        let rs = self.reg_of(a, T0)?;
        let rd = match dst {
            RvOp::Reg(r) => r,
            _ => T1,
        };
        let f3 = match inst.b.as_imm().unwrap_or(8) {
            1 => 4,
            2 => 5,
            4 => 6,
            _ => 3,
        };
        self.patches.push(RvPatch {
            kind: RvPatchKind::Device,
            at: self.code.len(),
            target: String::new(),
        });
        self.emit_word(i_type(0, rs, f3, rd, OP_LOAD));
        self.store(dst, rd, T2)
    }

    fn mmio_write(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let a = self.operand(inst.a)?;
        let c = self.operand(inst.c)?;
        let rs = self.reg_of(a, T0)?;
        let v = self.reg_of(c, T1)?;
        let f3 = match inst.b.as_imm().unwrap_or(8) {
            1 => 0,
            2 => 1,
            4 => 2,
            _ => 3,
        };
        self.patches.push(RvPatch {
            kind: RvPatchKind::Device,
            at: self.code.len(),
            target: String::new(),
        });
        self.emit_word(s_type(0, v, rs, f3, OP_STORE));
        Ok(())
    }

    // --- Calls, Tail Calls, Syscall, Atomics, Spawn/Join ---

    fn place_arguments(&mut self, inst: &Inst, sig: &Signature) -> Result<(), EncodeError> {
        let locs = self.rf.arg_locs(sig);
        let mut moves = Vec::with_capacity(inst.args.len());
        for (i, &v) in inst.args.iter().enumerate() {
            let arg = self.operand(v)?;
            let loc = locs[i];
            if loc < 0 {
                self.mov(RvOp::Stack(8 * (-1 - loc) as usize), arg)?;
            } else {
                let dst = self.operand(Value::VReg(loc as u32))?;
                moves.push((dst, arg));
            }
        }
        self.parallel_move(moves)
    }

    fn call(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let Some(sig) = self.env.sigs.get(&inst.target).cloned() else {
            return Err(EncodeError::enc(format!(
                "call to unknown function {:?}",
                inst.target
            )));
        };
        self.place_arguments(inst, &sig)?;
        if sig.c.is_some() {
            self.c_call_before();
        }
        self.call_symbol(&inst.target);
        if sig.c.is_some() {
            self.c_call_after(&sig)?;
        }
        self.popped(&sig);
        if !inst.dst.is_none() {
            let dst = self.operand(inst.dst)?;
            let rc = self.rf.result_color(&sig);
            if rc >= 0 {
                let res = self.operand(Value::VReg(rc as u32))?;
                self.mov(dst, res)?;
            }
        }
        Ok(())
    }

    fn call_indirect(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let sig = parse_indirect_sig(&inst.target)?;
        let code = self.operand(inst.a)?;
        self.place_arguments(inst, &sig)?;
        let r = self.reg_of(code, T0)?;
        self.patches.push(RvPatch {
            kind: RvPatchKind::Indirect,
            at: self.code.len(),
            target: inst.target.clone(),
        });
        self.emit_word(i_type(0, r, 0, RA, OP_JALR));
        self.popped(&sig);
        if !inst.dst.is_none() {
            let dst = self.operand(inst.dst)?;
            let rc = self.rf.result_color(&sig);
            if rc >= 0 {
                let res = self.operand(Value::VReg(rc as u32))?;
                self.mov(dst, res)?;
            }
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
            Some(self.operand(inst.a)?)
        } else {
            None
        };
        self.place_arguments(inst, &sig)?;
        if let Some(c) = code {
            self.load_into_reg(c, T1)?;
        }
        let pops = 8 * self.rf.popped(&sig);
        let shift = self.frame + self.pop_bytes - pops;
        let saved = self.saved.clone();
        for (i, &r) in saved.iter().enumerate() {
            self.save_restore(true, r, self.out + 8 * i)?;
        }
        let words = if shift > 0 { self.rf.stack_args(&sig) } else { 0 };
        if words > 0 {
            if fits_imm12(shift as i64) {
                self.emit_word(i_type(shift as u32, SP, F3_ADD, T0, OP_OP_IMM));
            } else {
                self.load_imm(T0, shift as u64);
                self.emit_word(r_type(0, T0, SP, F3_ADD, T0, OP_OP));
            }
            for j in (0..words).rev() {
                self.emit_word(i_type((8 * j) as u32, SP, F3_LD, T2, OP_LOAD));
                self.emit_word(s_type((8 * j) as u32, T2, T0, F3_SD, OP_STORE));
            }
        }
        if shift > 0 {
            self.adjust_sp(shift as i64);
        }
        if inst.op == Opcode::CallIndirect {
            self.patches.push(RvPatch {
                kind: RvPatchKind::Indirect,
                at: self.code.len(),
                target: inst.target.clone(),
            });
            self.emit_word(i_type(0, T1, 0, ZERO, OP_JALR));
        } else {
            let at = self.code.len();
            self.emit_word(u_type(0, T1, OP_AUIPC));
            self.emit_word(i_type(0, T1, 0, ZERO, OP_JALR));
            self.patches.push(RvPatch {
                kind: RvPatchKind::PcRel,
                at,
                target: inst.target.clone(),
            });
        }
        Ok(())
    }

    fn sys(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if self.env.freestanding {
            match inst.target.as_str() {
                "write" => {
                    let mut moves = Vec::with_capacity(inst.args.len());
                    for (i, &arg) in inst.args.iter().enumerate() {
                        let src = self.operand(arg)?;
                        moves.push((RvOp::Reg(A0 + i as u32), src));
                    }
                    self.parallel_move(moves)?;
                    self.call_symbol(RT_WRITE);
                }
                "futex_wait" | "futex_wake" | "mbind" => {
                    self.load_imm(A0, 0);
                }
                other => {
                    return Err(EncodeError::enc(format!(
                        "freestanding target does not support syscall {other}"
                    )));
                }
            }
        } else {
            let call = linux_syscall(&inst.target, Target::RiscV64)?;
            let mut moves = Vec::with_capacity(call.args.len());
            for (i, arg) in call.args.iter().enumerate() {
                let src = if arg.operand >= 0 {
                    self.operand(inst.args[arg.operand as usize])?
                } else {
                    RvOp::Imm(arg.value)
                };
                moves.push((RvOp::Reg(A0 + i as u32), src));
            }
            self.parallel_move(moves)?;
            self.load_imm(A7, call.number);
            self.emit_word(RV_ECALL);
        }
        if !inst.dst.is_none() {
            let dst = self.operand(inst.dst)?;
            self.store(dst, A0, T1)?;
        }
        Ok(())
    }

    fn atomic(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let base = self.operand(inst.args[0])?;
        let idx = self.operand(inst.args[1])?;
        self.load_into_reg(base, T0)?;
        self.load_into_reg(idx, T1)?;
        self.add_scaled(T0, T0, T1);
        match inst.target.as_str() {
            hi_mir::ATOMIC_GET => {
                self.emit_word(RV_FENCE_RWRW);
                self.emit_word(i_type(0, T0, F3_LD, T1, OP_LOAD));
                self.emit_word(RV_FENCE_RWRW);
            }
            hi_mir::ATOMIC_SET => {
                let v = self.operand(inst.args[2])?;
                self.load_into_reg(v, T2)?;
                self.emit_word(RV_FENCE_RWRW);
                self.emit_word(s_type(0, T2, T0, F3_SD, OP_STORE));
                self.emit_word(RV_FENCE_RWRW);
                return Ok(());
            }
            hi_mir::ATOMIC_ADD => {
                let v = self.operand(inst.args[2])?;
                self.load_into_reg(v, T2)?;
                // amoadd.d.aqrl t1, t2, (t0): funct5=0x00, aq=1, rl=1 -> funct7=0x03
                self.emit_word(r_type(0x03, T2, T0, 3, T1, OP_AMO));
            }
            hi_mir::ATOMIC_CAS => {
                let exp = self.operand(inst.args[2])?;
                let nv = self.operand(inst.args[3])?;
                self.parallel_move(vec![(RvOp::Reg(T3), exp), (RvOp::Reg(T4), nv)])?;
                let lp = self.code.len();
                // lr.d.aqrl t1, (t0): funct5=0x02, aq=1, rl=1 -> funct7=0x0b
                self.emit_word(r_type(0x0b, 0, T0, 3, T1, OP_AMO));
                let done_at = self.code.len();
                self.emit_word(b_type(0, T3, T1, F3_BNE, OP_BRANCH));
                // sc.d.rl t2, t4, (t0): funct5=0x03, rl=1 -> funct7=0x0d
                self.emit_word(r_type(0x0d, T4, T0, 3, T2, OP_AMO));
                let retry = self.code.len();
                self.emit_word(b_type(lp as i64 - retry as i64, ZERO, T2, F3_BNE, OP_BRANCH));
                let done = self.code.len();
                self.patch_local_branch(done_at, done);
            }
            other => return Err(EncodeError::enc(format!("unknown atomic {other:?}"))),
        }
        if !inst.dst.is_none() {
            let dst = self.operand(inst.dst)?;
            self.store(dst, T1, T2)?;
        }
        Ok(())
    }

    fn spawn(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.load_into_reg(task, T3)?;
        self.load_imm(A0, 0);
        self.load_imm(A1, THREAD_STACK_BYTES);
        self.load_imm(A2, MMAP_PROT);
        self.load_imm(A3, MMAP_FLAGS);
        self.load_imm(A3 + 1, u64::MAX);
        self.load_imm(A3 + 2, 0);
        self.load_imm(A7, GENERIC_MMAP);
        self.emit_word(RV_ECALL);
        self.load_imm(T0, !4095u64);
        let fail_map = self.code.len();
        self.emit_word(b_type(0, T0, A0, F3_BGEU, OP_BRANCH));
        self.load_imm(T0, THREAD_STACK_BYTES);
        self.emit_word(r_type(0, T0, A0, F3_ADD, A1, OP_OP));
        self.emit_word(i_type((-16i32) as u32, A1, F3_ADD, A1, OP_OP_IMM));
        self.emit_word(s_type(0, T3, A1, F3_SD, OP_STORE));
        self.load_imm(A0, CLONE_FLAGS);
        self.emit_word(i_type(0, T3, F3_ADD, A2, OP_OP_IMM));
        self.load_imm(A3, 0);
        self.emit_word(i_type(0, T3, F3_ADD, A3 + 1, OP_OP_IMM));
        self.load_imm(A7, GENERIC_CLONE);
        self.emit_word(RV_ECALL);
        let fail_clone = self.code.len();
        self.emit_word(b_type(0, ZERO, A0, F3_BLT, OP_BRANCH));
        let parent_at = self.code.len();
        self.emit_word(b_type(0, ZERO, A0, F3_BNE, OP_BRANCH));
        // Child
        self.map_arena();
        self.emit_word(i_type(0, SP, F3_LD, 8, OP_LOAD)); // ld s0, 0(sp)
        self.emit_word(i_type(16, 8, F3_LD, A0, OP_LOAD));
        self.emit_word(i_type(24, 8, F3_LD, A1, OP_LOAD));
        self.call_symbol(&inst.target);
        self.emit_word(s_type(8, A0, 8, F3_SD, OP_STORE));
        self.load_imm(A0, 0);
        self.load_imm(A7, GENERIC_EXIT);
        self.emit_word(RV_ECALL);
        let fail = self.code.len();
        self.load_imm(A0, ALLOC_TRAP_CODE);
        self.load_imm(A7, GENERIC_EXIT_GROUP);
        self.emit_word(RV_ECALL);
        let done = self.code.len();
        self.patch_local_branch(fail_map, fail);
        self.patch_local_branch(fail_clone, fail);
        self.patch_local_branch(parent_at, done);
        Ok(())
    }

    fn join(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.load_into_reg(task, T3)?;
        let lp = self.code.len();
        self.emit_word(i_type(0, T3, F3_LW, A2, OP_LOAD));
        let done_at = self.code.len();
        self.emit_word(b_type(0, ZERO, A2, F3_BEQ, OP_BRANCH));
        self.emit_word(i_type(0, T3, F3_ADD, A0, OP_OP_IMM));
        self.load_imm(A1, FUTEX_WAIT);
        self.load_imm(A3, 0);
        self.load_imm(A7, GENERIC_FUTEX);
        self.emit_word(RV_ECALL);
        let back = self.code.len();
        self.emit_word(j_type(lp as i64 - back as i64, ZERO, OP_JAL));
        let done = self.code.len();
        self.patch_local_branch(done_at, done);
        self.emit_word(i_type(8, T3, F3_LD, A0, OP_LOAD));
        if !inst.dst.is_none() {
            let dst = self.operand(inst.dst)?;
            self.store(dst, A0, T1)?;
        }
        Ok(())
    }

    // --- RVV 1.0 Strip-Mined Vector Loops ---

    fn rvv_steps(&mut self, steps: &[VecStep]) -> Result<u32, EncodeError> {
        let mut reg: HashMap<String, u32> = HashMap::new();
        reg.insert("x".to_owned(), RVV_X);
        reg.insert("y".to_owned(), RVV_Y);
        reg.insert("c".to_owned(), RVV_C);
        for (i, &r) in RVV_ARGS.iter().enumerate() {
            reg.insert(format!("c{}", i + 1), r);
        }
        let mut result = RVV_X;
        let mut out = RVV_T;
        for (idx, st) in steps.iter().enumerate() {
            let a = resolve_rvv_reg(&reg, &st.a)?;
            match st.op.as_str() {
                "shl" | "sar" => {
                    let f6 = if st.op == "sar" { 0x29 } else { 0x25 };
                    if st.shift < 32 {
                        self.emit_word(rvv_arith(f6, RVV_OPIVI, out, a, st.shift as u32));
                    } else {
                        self.load_imm(T1, st.shift);
                        self.emit_word(rvv_arith(f6, RVV_OPIVX, out, a, T1));
                    }
                }
                "fsqrt" => self.emit_word(rvv_arith(0x13, RVV_OPFVV, out, a, 0)),
                op => {
                    let b = resolve_rvv_reg(&reg, &st.b)?;
                    let (f6, f3) = match op {
                        "add" => (0x00, RVV_OPIVV),
                        "sub" => (0x02, RVV_OPIVV),
                        "and" => (0x09, RVV_OPIVV),
                        "or" => (0x0a, RVV_OPIVV),
                        "xor" => (0x0b, RVV_OPIVV),
                        "mul" => (0x25, RVV_OPMVV),
                        "fadd" => (0x00, RVV_OPFVV),
                        "fsub" => (0x02, RVV_OPFVV),
                        "fmul" => (0x24, RVV_OPFVV),
                        "fdiv" => (0x20, RVV_OPFVV),
                        other => return Err(EncodeError::enc(format!("no RVV lane op {other:?}"))),
                    };
                    self.emit_word(rvv_arith(f6, f3, out, a, b));
                }
            }
            reg.insert("t0".to_owned(), out);
            reg.insert(format!("t{idx}"), out);
            result = out;
            out = RVV_T + 24 - out;
        }
        Ok(result)
    }

    fn rvv_vector(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let prog = parse_vector_program(&inst.target)?;
        let red = prog.reduction().map(str::to_owned);
        let fd = prog.fold().map(str::to_owned);
        let uses_c = prog.uses_c();
        let uses_y = prog.uses_y();

        let mut moves = Vec::new();
        if prog.kind != "fill" {
            moves.push((RvOp::Reg(T3), self.operand(inst.b)?));
        }
        if uses_c || uses_y {
            moves.push((RvOp::Reg(T4), self.operand(inst.c)?));
        }
        if red.is_none() {
            moves.push((RvOp::Reg(T5), self.operand(inst.a)?));
        }
        moves.push((RvOp::Reg(T6), self.operand(inst.d)?));
        if inst.args.len() > RVV_ARGS.len() {
            return Err(EncodeError::enc("RVV vector exceeds 2 invariants"));
        }
        for (i, &a) in inst.args.iter().enumerate() {
            moves.push((RvOp::Fp(i as u32), self.operand(a)?));
        }
        self.parallel_move(moves)?;

        if uses_c || !inst.args.is_empty() {
            self.emit_word(rvv_setvl(T0, ZERO, RVV_E64M4));
        }
        if uses_c {
            self.emit_word(rvv_arith(0x17, RVV_OPIVX, RVV_C, 0, T4));
        }
        for (i, &arg_vreg) in RVV_ARGS.iter().enumerate().take(inst.args.len()) {
            self.emit_word(rvv_arith(0x17, RVV_OPFVF, arg_vreg, 0, i as u32));
        }
        if red.is_some() || fd.is_some() {
            let init = if fd.is_some() {
                T5
            } else if let Some(ref r) = red
                && reduce_identity(r) != 0
            {
                self.load_imm(T1, reduce_identity(r));
                T1
            } else {
                ZERO
            };
            self.emit_word(rvv_setivl(T0, 1, RVV_E64M4));
            self.emit_word(rvv_arith(0x10, RVV_OPMVX, RVV_ACC, 0, init));
        }
        let skip = self.code.len();
        self.emit_word(b_type(0, ZERO, T6, F3_BEQ, OP_BRANCH));
        let lp = self.code.len();
        self.emit_word(rvv_setvl(T0, T6, RVV_E64M4));
        if prog.kind != "fill" {
            self.emit_word(rvv_unit_stride(false, RVV_X, T3));
        }
        if uses_y {
            self.emit_word(rvv_unit_stride(false, RVV_Y, T4));
        }
        let mut result = if prog.kind == "fill" {
            RVV_C
        } else {
            self.rvv_steps(&prog.steps)?
        };
        if let Some(ref r) = red {
            let (f6, f3) = match r.as_str() {
                "add" => (0x00, RVV_OPMVV),
                "and" => (0x01, RVV_OPMVV),
                "or" => (0x02, RVV_OPMVV),
                "xor" => (0x03, RVV_OPMVV),
                other => return Err(EncodeError::enc(format!("no RVV reduction {other:?}"))),
            };
            self.emit_word(rvv_arith(f6, f3, RVV_ACC, result, RVV_ACC));
        } else if let Some(ref f) = fd {
            if f == "fsub" {
                let neg = if result == RVV_X {
                    RVV_T
                } else {
                    RVV_T + 24 - result
                };
                self.emit_word(rvv_arith(0x09, RVV_OPFVV, neg, result, result));
                result = neg;
            } else if f != "fadd" {
                return Err(EncodeError::enc(format!("no RVV fold {f:?}")));
            }
            self.emit_word(rvv_arith(0x03, RVV_OPFVV, RVV_ACC, result, RVV_ACC));
        } else {
            self.emit_word(rvv_unit_stride(true, result, T5));
        }
        self.emit_word(i_type(3, T0, F3_SLL, T1, OP_OP_IMM));
        if prog.kind != "fill" {
            self.emit_word(r_type(0, T1, T3, F3_ADD, T3, OP_OP));
        }
        if uses_y {
            self.emit_word(r_type(0, T1, T4, F3_ADD, T4, OP_OP));
        }
        if red.is_none() && fd.is_none() {
            self.emit_word(r_type(0, T1, T5, F3_ADD, T5, OP_OP));
        }
        self.emit_word(r_type(F7_SUB, T0, T6, F3_ADD, T6, OP_OP));
        let back = self.code.len();
        self.emit_word(b_type(0, ZERO, T6, F3_BNE, OP_BRANCH));
        self.patch_local_branch(back, lp);
        let done = self.code.len();
        self.patch_local_branch(skip, done);
        if red.is_some() || fd.is_some() {
            self.emit_word(rvv_arith(0x10, RVV_OPMVV, T0, RVV_ACC, 0));
            let dst = self.operand(inst.dst)?;
            self.store(dst, T0, T1)?;
        }
        Ok(())
    }

    // --- Terminators ---

    fn terminator(&mut self, term: &Term) -> Result<(), EncodeError> {
        match term.kind {
            TermKind::Branch => self.jump_unless_next(&term.then_label),
            TermKind::If => self.branch(term),
            TermKind::Return => {
                if !term.value.is_none() {
                    let op = self.operand(term.value)?;
                    let rc = self.rf.result_color(&self.func.signature());
                    if rc >= 0 {
                        let res = self.operand(Value::VReg(rc as u32))?;
                        self.mov(res, op)?;
                    }
                }
                self.emit_epilogue()
            }
            TermKind::Exit => {
                let op = self.operand(term.value)?;
                self.load_into_reg(op, A0)?;
                if self.env.freestanding {
                    self.call_symbol(RT_HALT);
                } else {
                    self.load_imm(A7, GENERIC_EXIT_GROUP);
                    self.emit_word(RV_ECALL);
                    self.emit_word(RV_EBREAK);
                }
                Ok(())
            }
        }
    }

    fn jump_unless_next(&mut self, target: &str) -> Result<(), EncodeError> {
        if target == self.next_label {
            return Ok(());
        }
        self.jump(target)
    }

    fn jump(&mut self, target: &str) -> Result<(), EncodeError> {
        let at = self.code.len();
        let pidx = self.patches.len();
        if self.jump_bytes.get(&pidx).copied() == Some(8) {
            self.emit_word(u_type(0, T0, OP_AUIPC));
            self.emit_word(i_type(0, T0, 0, ZERO, OP_JALR));
            self.patches.push(RvPatch {
                kind: RvPatchKind::FarJump,
                at,
                target: target.to_owned(),
            });
            return Ok(());
        }
        self.emit_word(j_type(0, ZERO, OP_JAL));
        self.patches.push(RvPatch {
            kind: RvPatchKind::Jump,
            at,
            target: target.to_owned(),
        });
        Ok(())
    }

    fn branch(&mut self, term: &Term) -> Result<(), EncodeError> {
        let a = self.operand(term.a)?;
        let (mut cond, b) = if term.cmp == Cond::NZ {
            (Cond::Ne, RvOp::Imm(0))
        } else {
            (term.cmp, self.operand(term.b)?)
        };
        if let (RvOp::Imm(av), RvOp::Imm(bv)) = (a, b) {
            let target = if cond.holds(av, bv) {
                &term.then_label
            } else {
                &term.else_label
            };
            return self.jump_unless_next(target);
        }
        let (target, next) = if term.then_label == self.next_label {
            cond = cond
                .inverse()
                .ok_or_else(|| EncodeError::enc("predicate has no inverse"))?;
            (&term.else_label, &term.then_label)
        } else {
            (&term.then_label, &term.else_label)
        };
        self.branch_if(cond, a, b, target)?;
        self.jump_unless_next(next)
    }

    fn branch_if(&mut self, cond: Cond, a: RvOp, b: RvOp, target: &str) -> Result<(), EncodeError> {
        let mut left = self.operand_reg(a, T0)?;
        let mut right = self.operand_reg(b, T1)?;
        let f3 = match cond {
            Cond::Eq => F3_BEQ,
            Cond::Ne => F3_BNE,
            Cond::Lt => F3_BLT,
            Cond::Ge => F3_BGE,
            Cond::Gt => {
                std::mem::swap(&mut left, &mut right);
                F3_BLT
            }
            Cond::Le => {
                std::mem::swap(&mut left, &mut right);
                F3_BGE
            }
            Cond::TestZ | Cond::TestNZ => {
                self.emit_word(r_type(0, right, left, F3_AND, T0, OP_OP));
                left = T0;
                right = ZERO;
                if cond == Cond::TestZ { F3_BEQ } else { F3_BNE }
            }
            Cond::NZ => {
                right = ZERO;
                F3_BNE
            }
        };
        let pidx = self.patches.len();
        if let Some(&size) = self.jump_bytes.get(&pidx) {
            self.emit_word(b_type(4 + size as i64, right, left, f3 ^ 1, OP_BRANCH));
            return self.jump(target);
        }
        let at = self.code.len();
        self.emit_word(b_type(0, right, left, f3, OP_BRANCH));
        self.patches.push(RvPatch {
            kind: RvPatchKind::Branch,
            at,
            target: target.to_owned(),
        });
        Ok(())
    }
}

fn resolve_rvv_reg(map: &HashMap<String, u32>, name: &str) -> Result<u32, EncodeError> {
    if let Some(&r) = map.get(name) {
        return Ok(r);
    }
    if let Some(idx) = vector_arg_index(name)
        && let Some(&r) = map.get(&format!("c{}", idx + 1))
    {
        return Ok(r);
    }
    Err(EncodeError::enc(format!("unknown RVV operand {name:?}")))
}
