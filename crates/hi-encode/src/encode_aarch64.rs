//! State-of-the-art, Rayon-parallelized AArch64 (ARM64) native encoder.
//!
//! Features:
//! - Full AAPCS64 / HILANG calling convention, callee-pops stack args, `stp`/`ldp` frame save/restore
//! - Tail-call optimization (`b` / indirect `br x17`) with stack-argument shuffling
//! - Optimal ARM64 immediate encoding (`arm_bitmask` logical immediates, `arm_add_sub_imm`, `movz`/`movn`/`movk`)
//! - Checked arithmetic (`adds`/`subs` + `b.vs`, `smulh` + `cmp asr #63` + `b.ne` -> shared exit 74)
//! - Hardware bitops (`clz`/`rbit`/`bic`, FEAT_CSSC `ctz`/`cnt`, NEON `cnt`/`addv` fallback)
//! - Scalar IEEE-754 binary64 FP (`fadd`/`fsub`/`fmul`/`fdiv`/`fsqrt`/`fcmp`/`scvtf`/`fcvtzs`)
//! - NEON 2-lane vector loops (`OpVector` fill/copy/map/reduce/fold + 64-bit `neon_mul64`)
//! - `adrp` + `add :lo12:` relocs (`A64AdrPage`, `A64AddLo12`) and `bl` (`A64Call26`)
//! - Linux `svc #0`, LSE (`ldaddal`/`casal`) + LL/SC (`ldaxr`/`stlxr`) atomics, `clone`/`futex`, MMIO, C ABI

use std::collections::HashMap;

use hi_mir::{
    Cond, DebugParam, Features, FuncDebug, FuncMap, FuncMapExt, Function, Inst, LineEntry, Module,
    OVERFLOW_EXIT_CODE, Opcode, RegFile, Reloc, RelocKind, STACK_OVERFLOW_EXIT_CODE, Signature,
    Target, Term, TermKind, Value, is_commutative, reg_file_of,
};
use rayon::prelude::*;

use crate::common::{
    ALLOC_TRAP_CODE, ALT_STACK_BYTES, ARENA_MINIMUM, ARENA_RESERVE, CLONE_FLAGS, EncodeError,
    FUTEX_WAIT, GENERIC_CLONE, GENERIC_EXIT, GENERIC_EXIT_GROUP, GENERIC_FUTEX, GENERIC_MMAP,
    GENERIC_RT_SIGACTION, GENERIC_SIGALTSTACK, MMAP_ANON_FLAGS, MMAP_FLAGS, MMAP_PROT, ModuleEnv,
    RT_ARENA_END, RT_ARENA_START, RT_FLUSH, RT_HALT, RT_WRITE, SA_ONSTACK, SIG_BUS, SIG_SEGV,
    THREAD_STACK_BYTES, VARIANT1_ARENA_RECORD, VecStep, align16, c_arena_colors, call_sig,
    function_layout_order, is_runtime_function, is_tail_jump, linux_syscall, outgoing_bytes,
    overwrites_link, param_head, parse_indirect_sig, parse_vector_program, saved_callee,
    spill_bytes, vector_arg_index,
};

pub const X0: u32 = 0;
pub const X1: u32 = 1;
pub const X2: u32 = 2;
pub const X8: u32 = 8;
pub const X9: u32 = 9;
pub const X10: u32 = 10;
pub const X16: u32 = 16;
pub const X17: u32 = 17;
pub const X26: u32 = 26;
pub const X27: u32 = 27;
pub const X28: u32 = 28;
pub const X30: u32 = 30;
pub const XZR: u32 = 31;
pub const SP: u32 = 31;
pub const V0_COLOR: u32 = 32;
const D16: u32 = 16;
const D17: u32 = 17;
const VECTOR_ARG_VREG: u32 = 18;

const MAX_FRAME: usize = 16 * 4095;
const MAX_SLOT_OFFSET: usize = 8 * 4095;

pub const ARM_NOP: u32 = 0xd503_201f;
pub const ARM_RET: u32 = 0xd65f_03c0;
pub const ARM_BR: u32 = 0xd61f_0000;
pub const ARM_BLR: u32 = 0xd63f_0000;
pub const ARM_SVC: u32 = 0xd400_0001;
pub const ARM_BRK: u32 = 0xd420_0000;
pub const ARM_DMB_ISH: u32 = 0xd503_3bbf;
pub const ARM_DMB_SY: u32 = 0xd503_3fbf;
const ARM_PRFM_IMM: u32 = 0xf980_0000;
const ARM_PRFUM: u32 = 0xf880_0000;
const ARM_PRFM_REG: u32 = 0xf8a0_7800;
const COND_NE: u32 = 1;
const COND_VS: u32 = 6;

// --- Bitmask & Immediate Helpers (Arm ARM C6.2) ---

fn is_shifted_mask(v: u64) -> bool {
    if v == 0 {
        return false;
    }
    let m = (v - 1) | v;
    (m.wrapping_add(1) & m) == 0
}

/// Encodes `v` as an AArch64 64-bit logical immediate (`N:immr:imms` packed as
/// `N<<12 | immr<<6 | imms`).
pub fn arm_bitmask(mut v: u64) -> Option<u32> {
    if v == 0 || v == u64::MAX {
        return None;
    }
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (v & mask) != ((v >> half) & mask) {
            break;
        }
        size = half;
    }
    let mask = u64::MAX >> (64 - size);
    v &= mask;
    let (rot, ones) = if is_shifted_mask(v) {
        let rot = v.trailing_zeros();
        let ones = (!(v >> rot)).trailing_zeros();
        (rot, ones)
    } else {
        v |= !mask;
        if !is_shifted_mask(!v) {
            return None;
        }
        let lead = (!v).leading_zeros();
        let rot = 64 - lead;
        let ones = lead + (!v).trailing_zeros() - (64 - size);
        (rot, ones)
    };
    let immr = (size - rot) & (size - 1);
    let nimms = (!(size - 1) << 1) | (ones - 1);
    let n = ((nimms >> 6) & 1) ^ 1;
    Some((n << 12) | (immr << 6) | (nimms & 0x3f))
}

/// Decodes AArch64 64-bit logical immediate `(n, immr, imms)`.
pub fn arm_decode_bitmask(n: u32, immr: u32, imms: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let length = 31 - combined.leading_zeros();
    if length < 1 {
        return None;
    }
    let size = 1u32 << length;
    let levels = size - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let mask = u64::MAX >> (64 - size);
    let mut elem = (1u64 << (s + 1)) - 1;
    if r != 0 {
        elem = ((elem >> r) | (elem << (size - r))) & mask;
    }
    let mut out = 0u64;
    let mut i = 0u32;
    while i < 64 {
        out |= elem << i;
        i += size;
    }
    Some(out)
}

/// Encodes `v` as AArch64 `ADD`/`SUB` immediate (`sh<<22 | imm12<<10`).
pub const fn arm_add_sub_imm(v: u64) -> Option<u32> {
    if v < (1 << 12) {
        Some((v as u32) << 10)
    } else if v < (1 << 24) && (v & 0xfff) == 0 {
        Some((1 << 22) | (((v >> 12) as u32) << 10))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmOp {
    None,
    Reg(u32),
    Imm(u64),
    Slot(usize),
    Stack(usize),
    Fp(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchKind {
    Branch26,
    Cond19,
    DataPage,
    DataLo12,
    FuncPage,
    FuncLo12,
    Indirect,
    Device,
}

#[derive(Debug, Clone)]
struct ArmPatch {
    at: usize, // word index
    target: String,
    kind: PatchKind,
}

struct ArmFuncCode {
    name: String,
    code: Vec<u32>,
    labels: HashMap<String, usize>,
    patches: Vec<ArmPatch>,
    debug: FuncDebug,
    lines: Vec<LineEntry>,
}

pub struct ArmEncoded {
    pub text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub funcs_ext: Vec<FuncMapExt>,
    pub relocs: Vec<Reloc>,
    pub debug_funcs: Vec<FuncDebug>,
    pub lines: Vec<LineEntry>,
}

/// Encodes the exact canonical AArch64 entry startup runtime prefix
/// (`install_stack_guard` + optional `map_arena` + profile reservation)
/// with local branches resolved, for bit-exact L2 lifting verification.
pub(crate) fn entry_runtime_prefix(m: &Module) -> Option<Vec<u8>> {
    if m.freestanding {
        return None;
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = ArmEncoder {
        func: &dummy,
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
        next_label: String::new(),
        local_count: 0,
        overflow: None,
        lines: Vec::new(),
    };
    e.install_stack_guard();
    if env.heap {
        e.map_arena();
        if env.profile_bytes > 0 {
            e.emit_mov_reg(X26, X28);
            e.emit_mov_imm(X16, env.profile_bytes as u64);
            e.emit_add_reg(X28, X28, X16);
        }
    }
    for p in &e.patches {
        let &target = e.labels.get(&p.target)?;
        let disp = target as i32 - p.at as i32;
        match p.kind {
            PatchKind::Branch26 => {
                e.code[p.at] = (e.code[p.at] & 0xfc00_0000) | ((disp as u32) & 0x03ff_ffff);
            }
            PatchKind::Cond19 => {
                e.code[p.at] =
                    (e.code[p.at] & 0xff00_001f) | (((disp as u32) & 0x7_ffff) << 5);
            }
            _ => return None,
        }
    }
    let mut bytes = Vec::with_capacity(e.code.len() * 4);
    for w in e.code {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Some(bytes)
}

/// Encodes a single `Opcode::Vector`, `Opcode::Spawn`, or `Opcode::Join` instruction
/// with `slot_base` into AArch64 words (with local branches resolved), plus optional
/// external `bl` word index for `Spawn`, for bit-exact L2 lifting verification.
pub(crate) fn encode_macro_inst(
    m: &Module,
    slot_base: usize,
    inst: &Inst,
) -> Option<(Vec<u32>, Option<usize>)> {
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let dummy = Function::default();
    let mut e = ArmEncoder {
        func: &dummy,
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
        next_label: String::new(),
        local_count: 0,
        overflow: None,
        lines: Vec::new(),
    };
    match inst.op {
        Opcode::Vector => e.vector(inst).ok()?,
        Opcode::Spawn => e.spawn(inst).ok()?,
        Opcode::Join => {
            let dst = if inst.dst.is_none() {
                ArmOp::None
            } else {
                e.operand(inst.dst).ok()?
            };
            e.join(inst, dst).ok()?;
        }
        _ => return None,
    }
    let mut call_word = None;
    for p in &e.patches {
        if let Some(&target) = e.labels.get(&p.target) {
            let disp = target as i32 - p.at as i32;
            match p.kind {
                PatchKind::Branch26 => {
                    e.code[p.at] = (e.code[p.at] & 0xfc00_0000) | ((disp as u32) & 0x03ff_ffff);
                }
                PatchKind::Cond19 => {
                    e.code[p.at] =
                        (e.code[p.at] & 0xff00_001f) | (((disp as u32) & 0x7_ffff) << 5);
                }
                _ => return None,
            }
        } else if p.kind == PatchKind::Branch26 && p.target == inst.target {
            call_word = Some(p.at);
        } else {
            return None;
        }
    }
    Some((e.code, call_word))
}

/// Rayon-parallel AArch64 module encoder.
pub fn encode_module(m: &Module) -> Result<ArmEncoded, EncodeError> {
    if m.functions.is_empty() {
        return Err(EncodeError::enc("module has no functions"));
    }
    let env = ModuleEnv::from_module(m);
    let rf = reg_file_of(m);
    let order = function_layout_order(m);

    let encoded_res: Vec<Result<ArmFuncCode, EncodeError>> = order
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

    let mut out = Vec::with_capacity(encoded.iter().map(|f| f.code.len() * 4 + 16).sum());
    let mut starts: HashMap<&str, usize> = HashMap::with_capacity(encoded.len());
    let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(encoded.len());
    let mut funcs = Vec::with_capacity(encoded.len());
    let mut funcs_ext = Vec::with_capacity(encoded.len());
    let mut debug_funcs = Vec::with_capacity(encoded.len());
    let mut lines = Vec::new();

    for (idx, ef) in encoded.iter().enumerate() {
        while !out.len().is_multiple_of(16) {
            out.extend_from_slice(&ARM_NOP.to_le_bytes());
        }
        let start = out.len();
        starts.insert(ef.name.as_str(), start);
        by_name.insert(ef.name.as_str(), idx);
        let fm = FuncMap {
            name: ef.name.clone(),
            offset: start,
            size: ef.code.len() * 4,
        };
        funcs.push(fm.clone());
        let mut ext = FuncMapExt {
            base: fm,
            ..FuncMapExt::default()
        };
        for p in &ef.patches {
            match p.kind {
                PatchKind::Indirect => {
                    ext.indirect.insert(p.at * 4, p.target.clone());
                }
                PatchKind::Device => {
                    ext.device.insert(p.at * 4);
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
        for &w in &ef.code {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }

    let mut relocs = Vec::new();
    for ef in &encoded {
        let base = starts[ef.name.as_str()];
        for p in &ef.patches {
            let at = base + p.at * 4;
            match p.kind {
                PatchKind::Indirect | PatchKind::Device => continue,
                PatchKind::DataPage | PatchKind::DataLo12 => {
                    if !env.has_link_data(&p.target) {
                        return Err(EncodeError::enc(format!(
                            "{}: unknown constant {:?}",
                            ef.name, p.target
                        )));
                    }
                    let kind = if p.kind == PatchKind::DataLo12 {
                        RelocKind::A64AddLo12
                    } else {
                        RelocKind::A64AdrPage
                    };
                    relocs.push(Reloc {
                        offset: at,
                        kind,
                        symbol: p.target.clone(),
                        addend: 0,
                    });
                    continue;
                }
                PatchKind::FuncPage | PatchKind::FuncLo12 => {
                    let sym = env
                        .extern_sig(&p.target)
                        .map_or(p.target.as_str(), |s| s.link_symbol(&p.target))
                        .to_owned();
                    let kind = if p.kind == PatchKind::FuncLo12 {
                        RelocKind::A64AddLo12
                    } else {
                        RelocKind::A64AdrPage
                    };
                    relocs.push(Reloc {
                        offset: at,
                        kind,
                        symbol: sym,
                        addend: 0,
                    });
                    continue;
                }
                PatchKind::Branch26 => {
                    if let Some(sig) = env.extern_sig(&p.target)
                        && !ef.labels.contains_key(&p.target)
                        && !starts.contains_key(p.target.as_str())
                    {
                        relocs.push(Reloc {
                            offset: at,
                            kind: RelocKind::A64Call26,
                            symbol: sig.link_symbol(&p.target).to_owned(),
                            addend: 0,
                        });
                        continue;
                    }
                }
                PatchKind::Cond19 => {}
            }
            let target = resolve_arm_target(&p.target, ef, &starts, &by_name, &encoded)?;
            patch_arm_word(&mut out, at, target, p.kind)
                .map_err(|err| EncodeError::enc(format!("{}: {err}", ef.name)))?;
        }
    }

    Ok(ArmEncoded {
        text: out,
        funcs,
        funcs_ext,
        relocs,
        debug_funcs,
        lines,
    })
}

fn resolve_arm_target(
    target: &str,
    ef: &ArmFuncCode,
    starts: &HashMap<&str, usize>,
    by_name: &HashMap<&str, usize>,
    encoded: &[ArmFuncCode],
) -> Result<usize, EncodeError> {
    if let Some(&off) = ef.labels.get(target) {
        return Ok(starts[ef.name.as_str()] + off * 4);
    }
    if let Some(&off) = starts.get(target) {
        return Ok(off);
    }
    if let Some((fn_name, lbl)) = target.rsplit_once(':')
        && let Some(&fidx) = by_name.get(fn_name)
        && let Some(&lo) = encoded[fidx].labels.get(lbl)
    {
        return Ok(starts[fn_name] + lo * 4);
    }
    Err(EncodeError::enc(format!("unresolved AArch64 label {target:?}")))
}

fn patch_arm_word(out: &mut [u8], at: usize, target: usize, kind: PatchKind) -> Result<(), EncodeError> {
    if at + 4 > out.len() {
        return Err(EncodeError::enc(format!("malformed relocation at {at}")));
    }
    let mut word = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
    let delta = target as i64 - at as i64;
    if delta % 4 != 0 {
        return Err(EncodeError::enc("unaligned AArch64 branch target"));
    }
    let off = delta / 4;
    match kind {
        PatchKind::Branch26 => {
            if !(-(1 << 25)..(1 << 25)).contains(&off) {
                return Err(EncodeError::enc(format!("branch out of range ({off})")));
            }
            word = (word & !0x03ff_ffff) | ((off as u32) & 0x03ff_ffff);
        }
        PatchKind::Cond19 => {
            if !(-(1 << 18)..(1 << 18)).contains(&off) {
                return Err(EncodeError::enc(format!(
                    "conditional branch out of range ({off})"
                )));
            }
            let mask = 0x7_ffffu32 << 5;
            word = (word & !mask) | (((off as u32) & 0x7_ffff) << 5);
        }
        _ => return Err(EncodeError::enc("unsupported AArch64 patch kind")),
    }
    out[at..at + 4].copy_from_slice(&word.to_le_bytes());
    Ok(())
}

struct ArmEncoder<'a> {
    func: &'a Function,
    env: &'a ModuleEnv,
    rf: &'a RegFile,
    frame: usize,
    pop_bytes: usize,
    out: usize,
    saved: Vec<u32>,
    slot_base: usize,
    argv_base: usize,
    flush: bool,
    code: Vec<u32>,
    labels: HashMap<String, usize>,
    patches: Vec<ArmPatch>,
    next_label: String,
    local_count: usize,
    overflow: Option<String>,
    lines: Vec<LineEntry>,
}

fn encode_function(
    func: &Function,
    is_entry: bool,
    env: &ModuleEnv,
    rf: &RegFile,
) -> Result<ArmFuncCode, EncodeError> {
    if func.blocks.is_empty() {
        return Err(EncodeError::enc(format!("{}: function has no blocks", func.name)));
    }
    let out = outgoing_bytes(func, rf, &env.sigs);
    let mut saved = Vec::new();
    if !is_entry {
        let sc = saved_callee(func, rf.callee_saved());
        let split = sc.iter().position(|&r| r >= V0_COLOR).unwrap_or(sc.len());
        saved.extend_from_slice(&sc[..split]);
        if func.c.is_some() {
            for r in c_arena_colors(Target::AArch64, env.heap, env.profile_bytes > 0) {
                if !saved.contains(&r) {
                    saved.push(r);
                }
            }
        }
        if overwrites_link(func, is_entry, env.freestanding, &env.sigs) {
            saved.push(X30);
        }
        saved.extend_from_slice(&sc[split..]);
    }
    let slot_base = out + 8 * saved.len();
    let frame = align16(slot_base + spill_bytes(func));
    if frame > MAX_FRAME || slot_base > 8 * 255 {
        return Err(EncodeError::enc(format!(
            "{}: AArch64 frame {frame} too large",
            func.name
        )));
    }
    let pop_bytes = if is_entry {
        0
    } else {
        8 * rf.popped(&func.signature())
    };

    let mut e = ArmEncoder {
        func,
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
        next_label: String::new(),
        local_count: 0,
        overflow: None,
        lines: Vec::new(),
    };

    if is_entry && !env.freestanding {
        e.install_stack_guard();
    }
    if is_entry && env.heap {
        e.map_arena();
        if env.profile_bytes > 0 {
            e.emit_mov_reg(X26, X28);
            e.emit_mov_imm(X16, env.profile_bytes as u64);
            e.emit_add_reg(X28, X28, X16);
        }
    }
    if func.src.span != 0 {
        e.lines.push(LineEntry {
            offset: 0,
            span: func.src.span,
            scope: 0,
        });
    }
    e.prologue()?;

    for bi in 0..func.blocks.len() {
        let blk = &func.blocks[bi];
        e.labels.insert(blk.label.clone(), e.code.len());
        e.next_label = if bi + 1 < func.blocks.len() {
            func.blocks[bi + 1].label.clone()
        } else {
            String::new()
        };
        let first = if bi == 0 { param_head(blk) } else { 0 };
        let tail = is_tail_jump(func, is_entry, &env.sigs, blk);
        for ii in first..blk.insts.len() {
            let inst = &blk.insts[ii];
            if inst.pos != 0 && e.lines.last().is_none_or(|l| l.span != inst.pos) {
                e.lines.push(LineEntry {
                    offset: e.code.len() * 4,
                    span: inst.pos,
                    scope: inst.scope,
                });
            }
            if tail && ii + 1 == blk.insts.len() {
                e.tail_call(inst)
                    .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?;
            } else {
                e.instruction(inst)
                    .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?;
            }
        }
        if tail {
            continue;
        }
        match blk.term.kind {
            TermKind::Branch => e.jump_unless_next(&blk.term.then_label),
            TermKind::If => e
                .branch(&blk.term)
                .map_err(|err| EncodeError::enc(format!("{}/{}: {err}", func.name, blk.label)))?,
            TermKind::Return => {
                let op = e.operand(blk.term.value)?;
                e.ret(op)?;
            }
            TermKind::Exit => {
                let op = e.operand(blk.term.value)?;
                e.exit(op)?;
            }
        }
    }

    if let Some(ovf) = e.overflow.clone() {
        e.labels.insert(ovf, e.code.len());
        if e.flush {
            e.emit_bl(RT_FLUSH);
        }
        e.exit(ArmOp::Imm(OVERFLOW_EXIT_CODE))?;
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

    Ok(ArmFuncCode {
        name: func.name.clone(),
        code: e.code,
        labels: e.labels,
        patches: e.patches,
        debug,
        lines: e.lines,
    })
}

impl ArmEncoder<'_> {
    fn operand(&self, v: Value) -> Result<ArmOp, EncodeError> {
        match v {
            Value::None => Ok(ArmOp::None),
            Value::VReg(id) => {
                if id >= 64 {
                    return Err(EncodeError::enc(format!("invalid AArch64 color {id}")));
                }
                if id >= V0_COLOR {
                    Ok(ArmOp::Fp(id - V0_COLOR))
                } else {
                    Ok(ArmOp::Reg(id))
                }
            }
            Value::Imm(imm) => Ok(ArmOp::Imm(imm)),
            Value::StackSlot(off) => Ok(ArmOp::Slot(off as usize)),
        }
    }

    #[inline]
    fn emit_word(&mut self, w: u32) {
        self.code.push(w);
    }

    fn add_patch(&mut self, at: usize, target: impl Into<String>, kind: PatchKind) {
        self.patches.push(ArmPatch {
            at,
            target: target.into(),
            kind,
        });
    }

    fn new_local_label(&mut self) -> String {
        self.local_count += 1;
        format!(".Larm64-{}-{}", self.func.name, self.local_count)
    }

    fn overflow_label(&mut self) -> String {
        if let Some(l) = &self.overflow {
            return l.clone();
        }
        let l = self.new_local_label();
        self.overflow = Some(l.clone());
        l
    }

    fn emit_mov_reg(&mut self, rd: u32, rs: u32) {
        if rd != rs {
            self.emit_word(0xaa00_0000 | (rs << 16) | (XZR << 5) | rd);
        }
    }

    fn emit_mov_imm(&mut self, rd: u32, value: u64) {
        let mut zeros = 0;
        let mut ones = 0;
        for hw in 0..4 {
            match ((value >> (16 * hw)) & 0xffff) as u16 {
                0 => zeros += 1,
                0xffff => ones += 1,
                _ => {}
            }
        }
        if zeros < 3
            && ones < 3
            && let Some(f) = arm_bitmask(value)
        {
            self.emit_word(0xb200_0000 | (f << 10) | (XZR << 5) | rd);
            return;
        }
        let inverted = ones > zeros;
        let fill: u16 = if inverted { 0xffff } else { 0 };
        if (fill as u64).wrapping_mul(0x0001_0001_0001_0001) == value {
            if inverted {
                self.emit_word(0x9280_0000 | rd);
            } else {
                self.emit_word(0xd280_0000 | rd);
            }
            return;
        }
        let mut first = true;
        for hw in 0..4u32 {
            let chunk = ((value >> (16 * hw)) & 0xffff) as u16;
            if chunk == fill {
                continue;
            }
            if first && inverted {
                self.emit_word(0x9280_0000 | (hw << 21) | (((!chunk) as u32) << 5) | rd);
            } else if first {
                self.emit_word(0xd280_0000 | (hw << 21) | ((chunk as u32) << 5) | rd);
            } else {
                self.emit_word(0xf280_0000 | (hw << 21) | ((chunk as u32) << 5) | rd);
            }
            first = false;
        }
    }

    fn emit_add_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit_word(0x8b00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn emit_add_shift(&mut self, rd: u32, rn: u32, rm: u32, amount: u32) {
        self.emit_word(0x8b00_0000 | (rm << 16) | (amount << 10) | (rn << 5) | rd);
    }

    fn emit_sub_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit_word(0xcb00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    fn emit_mul(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit_word(0x9b00_7c00 | (rm << 16) | (rn << 5) | rd);
    }

    fn emit_sdiv(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit_word(0x9ac0_0c00 | (rm << 16) | (rn << 5) | rd);
    }

    fn emit_msub(&mut self, rd: u32, rn: u32, rm: u32, ra: u32) {
        self.emit_word(0x9b00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd);
    }

    fn emit_shift_var(&mut self, arith_right: bool, rd: u32, rn: u32, rm: u32) {
        let base = if arith_right { 0x9ac0_2800 } else { 0x9ac0_2000 };
        self.emit_word(base | (rm << 16) | (rn << 5) | rd);
    }

    fn emit_cmp(&mut self, rn: u32, rm: u32) {
        self.emit_word(0xeb00_0000 | (rm << 16) | (rn << 5) | XZR);
    }

    fn emit_cset(&mut self, rd: u32, cond: u32) {
        self.emit_word(0x1a9f_07e0 | ((cond ^ 1) << 12) | rd);
    }

    fn emit_b(&mut self, target: &str) {
        let at = self.code.len();
        self.emit_word(0x1400_0000);
        self.add_patch(at, target, PatchKind::Branch26);
    }

    fn emit_b_cond(&mut self, cond: u32, target: &str) {
        let at = self.code.len();
        self.emit_word(0x5400_0000 | cond);
        self.add_patch(at, target, PatchKind::Cond19);
    }

    fn jump_unless_next(&mut self, target: &str) {
        if target != self.next_label {
            self.emit_b(target);
        }
    }

    fn emit_bl(&mut self, target: &str) {
        let at = self.code.len();
        self.emit_word(0x9400_0000);
        self.add_patch(at, target, PatchKind::Branch26);
    }

    fn emit_cbz(&mut self, rt: u32, target: &str, is64: bool) {
        let base = if is64 { 0xb400_0000 } else { 0x3400_0000 };
        let at = self.code.len();
        self.emit_word(base | rt);
        self.add_patch(at, target, PatchKind::Cond19);
    }

    fn emit_cbnz(&mut self, rt: u32, target: &str, is64: bool) {
        let base = if is64 { 0xb500_0000 } else { 0x3500_0000 };
        let at = self.code.len();
        self.emit_word(base | rt);
        self.add_patch(at, target, PatchKind::Cond19);
    }

    fn emit_add_imm(&mut self, rd: u32, mut rn: u32, imm: usize) -> Result<(), EncodeError> {
        if imm >= (1 << 24) {
            return Err(EncodeError::enc(format!("immediate {imm} out of range")));
        }
        let hi = (imm >> 12) as u32;
        let lo = (imm & 0xfff) as u32;
        if hi != 0 {
            self.emit_word(0x9140_0000 | (hi << 10) | (rn << 5) | rd);
            rn = rd;
        }
        if lo != 0 || hi == 0 {
            self.emit_word(0x9100_0000 | (lo << 10) | (rn << 5) | rd);
        }
        Ok(())
    }

    fn emit_sub_sp(&mut self, imm: usize) -> Result<(), EncodeError> {
        if imm >= (1 << 24) || !imm.is_multiple_of(16) {
            return Err(EncodeError::enc(format!("frame {imm} out of range")));
        }
        let hi = (imm >> 12) as u32;
        let lo = (imm & 0xfff) as u32;
        if hi != 0 {
            self.emit_word(0xd140_0000 | (hi << 10) | (SP << 5) | SP);
        }
        if lo != 0 {
            self.emit_word(0xd100_0000 | (lo << 10) | (SP << 5) | SP);
        }
        Ok(())
    }

    fn emit_load_reg(&mut self, rt: u32, rn: u32, off: usize) -> Result<(), EncodeError> {
        if off > MAX_SLOT_OFFSET || !off.is_multiple_of(8) {
            return Err(EncodeError::enc(format!("load offset {off} out of range")));
        }
        self.emit_word(0xf940_0000 | (((off / 8) as u32) << 10) | (rn << 5) | rt);
        Ok(())
    }

    fn emit_store_reg(&mut self, rt: u32, rn: u32, off: usize) -> Result<(), EncodeError> {
        if off > MAX_SLOT_OFFSET || !off.is_multiple_of(8) {
            return Err(EncodeError::enc(format!("store offset {off} out of range")));
        }
        self.emit_word(0xf900_0000 | (((off / 8) as u32) << 10) | (rn << 5) | rt);
        Ok(())
    }

    fn emit_pair_class(
        &mut self,
        load: bool,
        fp: bool,
        rt: u32,
        rt2: u32,
        rn: u32,
        off: isize,
    ) -> Result<(), EncodeError> {
        if !(-256 * 8..=255 * 8).contains(&off) || off % 8 != 0 {
            return Err(EncodeError::enc(format!("pair offset {off} out of range")));
        }
        let mut base = if fp { 0x6d00_0000u32 } else { 0xa900_0000u32 };
        if load {
            base |= 0x0040_0000;
        }
        let imm7 = ((off / 8) as u32) & 0x7f;
        self.emit_word(base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt);
        Ok(())
    }

    fn slot_offset(&self, slot: usize) -> Result<usize, EncodeError> {
        if !slot.is_multiple_of(8) {
            return Err(EncodeError::enc(format!("invalid stack slot {slot}")));
        }
        let off = self.slot_base + slot;
        if off > MAX_SLOT_OFFSET || off + 8 > self.frame {
            return Err(EncodeError::enc(format!("stack slot {slot} outside frame")));
        }
        Ok(off)
    }

    fn load_slot(&mut self, rt: u32, slot: usize) -> Result<(), EncodeError> {
        let off = self.slot_offset(slot)?;
        self.emit_load_reg(rt, SP, off)
    }

    fn store_slot(&mut self, rt: u32, slot: usize) -> Result<(), EncodeError> {
        let off = self.slot_offset(slot)?;
        self.emit_store_reg(rt, SP, off)
    }

    fn load_into_reg(&mut self, op: ArmOp, scratch: u32) -> Result<u32, EncodeError> {
        match op {
            ArmOp::Reg(r) => Ok(r),
            ArmOp::Imm(v) => {
                self.emit_mov_imm(scratch, v);
                Ok(scratch)
            }
            ArmOp::Slot(s) => {
                self.load_slot(scratch, s)?;
                Ok(scratch)
            }
            ArmOp::Stack(off) => {
                self.emit_load_reg(scratch, SP, off)?;
                Ok(scratch)
            }
            ArmOp::Fp(d) => {
                self.emit_word(0x9e66_0000 | (d << 5) | scratch);
                Ok(scratch)
            }
            ArmOp::None => Err(EncodeError::enc("missing AArch64 operand")),
        }
    }

    fn fp_in(&mut self, op: ArmOp, d: u32) -> Result<u32, EncodeError> {
        match op {
            ArmOp::Fp(r) => Ok(r),
            ArmOp::Slot(s) => {
                let off = self.slot_offset(s)?;
                self.emit_word(0xfd40_0000 | (((off / 8) as u32) << 10) | (SP << 5) | d);
                Ok(d)
            }
            _ => {
                let r = self.load_into_reg(op, X16)?;
                self.emit_word(0x9e67_0000 | (r << 5) | d);
                Ok(d)
            }
        }
    }

    fn copy(&mut self, dst: ArmOp, src: ArmOp) -> Result<(), EncodeError> {
        if dst == ArmOp::None || dst == src {
            return Ok(());
        }
        if let ArmOp::Fp(dr) = dst {
            let d = self.fp_in(src, dr)?;
            if d != dr {
                self.emit_word(0x1e60_4000 | (d << 5) | dr);
            }
            return Ok(());
        }
        if let (ArmOp::Slot(s), ArmOp::Fp(sr)) = (dst, src) {
            let off = self.slot_offset(s)?;
            self.emit_word(0xfd00_0000 | (((off / 8) as u32) << 10) | (SP << 5) | sr);
            return Ok(());
        }
        if let ArmOp::Reg(dr) = dst {
            let r = self.load_into_reg(src, dr)?;
            if r != dr {
                self.emit_mov_reg(dr, r);
            }
            return Ok(());
        }
        let source = self.load_into_reg(src, X16)?;
        match dst {
            ArmOp::Slot(s) => self.store_slot(source, s),
            ArmOp::Stack(off) => self.emit_store_reg(source, SP, off),
            _ => Err(EncodeError::enc("invalid AArch64 copy destination")),
        }
    }

    fn parallel_move(&mut self, moves: Vec<(ArmOp, ArmOp)>) -> Result<(), EncodeError> {
        let mut pending: Vec<(ArmOp, ArmOp)> = moves
            .into_iter()
            .filter(|&(d, s)| d != ArmOp::None && d != s)
            .collect();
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
                self.copy(d, s)?;
                progress = true;
            }
            if !progress {
                let parked = pending[0].1;
                let r = self.load_into_reg(parked, X17)?;
                if r != X17 {
                    self.emit_mov_reg(X17, r);
                }
                for (_, s) in &mut pending {
                    if *s == parked {
                        *s = ArmOp::Reg(X17);
                    }
                }
            }
        }
        Ok(())
    }

    fn save_restore(&mut self, load: bool) -> Result<(), EncodeError> {
        let saved = self.saved.clone();
        let mut i = 0;
        while i < saved.len() {
            let off = self.out + 8 * i;
            let mut r = saved[i];
            let fp = r >= V0_COLOR;
            if i + 1 < saved.len() && (saved[i + 1] >= V0_COLOR) == fp {
                let mut r2 = saved[i + 1];
                if fp {
                    r -= V0_COLOR;
                    r2 -= V0_COLOR;
                }
                self.emit_pair_class(load, fp, r, r2, SP, off as isize)?;
                i += 2;
                continue;
            }
            if off > MAX_SLOT_OFFSET {
                return Err(EncodeError::enc(format!("save offset {off} out of range")));
            }
            let base = match (fp, load) {
                (true, true) => {
                    r -= V0_COLOR;
                    0xfd40_0000u32
                }
                (true, false) => {
                    r -= V0_COLOR;
                    0xfd00_0000u32
                }
                (false, true) => 0xf940_0000u32,
                (false, false) => 0xf900_0000u32,
            };
            self.emit_word(base | (((off / 8) as u32) << 10) | (SP << 5) | r);
            i += 1;
        }
        Ok(())
    }

    fn prologue(&mut self) -> Result<(), EncodeError> {
        if self.frame > 4096 {
            // §5.3 stack-probe loop: step sp down 4096 bytes per iteration and touch [sp].
            let pages = self.frame / 4096;
            let tail = self.frame % 4096;
            self.emit_mov_imm(X16, pages as u64);
            // .probe_loop:
            self.emit_word(0xd140_07ff); // sub sp, sp, #4096
            self.emit_word(0xf900_03ff); // str xzr, [sp]
            self.emit_word(0xd100_0400 | (X16 << 5) | X16); // sub x16, x16, #1
            self.emit_word(0xb500_0000 | (((-3i32 as u32) & 0x7_ffff) << 5) | X16); // cbnz x16, -12
            if tail > 0 {
                self.emit_sub_sp(tail)?;
                self.emit_word(0xf900_03ff); // str xzr, [sp]
            }
        } else if self.frame > 0 {
            self.emit_sub_sp(self.frame)?;
        }
        self.save_restore(false)?;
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
                ArmOp::Stack(self.frame + 8 * (-1 - loc) as usize)
            };
            moves.push((dst, src));
        }
        self.parallel_move(moves)
    }

    fn epilogue(&mut self) -> Result<(), EncodeError> {
        if self.func.c.is_some() {
            self.c_leave();
        }
        self.save_restore(true)?;
        let free = self.frame + self.pop_bytes;
        if free > 0 {
            self.emit_add_imm(SP, SP, free)?;
        }
        Ok(())
    }

    fn popped(&mut self, sig: &Signature) -> Result<(), EncodeError> {
        let pops = 8 * self.rf.popped(sig);
        if pops > 0 {
            self.emit_sub_sp(pops)?;
        }
        Ok(())
    }

    // --- C ABI Boundary ---

    fn record_address(&mut self) {
        self.emit_word(0xd53b_d040 | X16); // mrs x16, tpidr_el0
        self.emit_word(
            0xd100_0000 | (((-VARIANT1_ARENA_RECORD) as u32) << 10) | (X16 << 5) | X16,
        );
    }

    fn access_x16(&mut self, store: bool, mut r: u32, disp: usize) {
        let base = if r >= V0_COLOR {
            r -= V0_COLOR;
            if store { 0xfd00_0000 } else { 0xfd40_0000 }
        } else if store {
            0xf900_0000
        } else {
            0xf940_0000
        };
        self.emit_word(base | (((disp / 8) as u32) << 10) | (X16 << 5) | r);
    }

    fn c_enter(&mut self) {
        let regs = c_arena_colors(Target::AArch64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.record_address();
            for (i, r) in regs.into_iter().enumerate() {
                self.access_x16(false, r, 8 * i);
            }
        }
    }

    fn c_leave(&mut self) {
        if self.env.heap {
            self.record_address();
            self.access_x16(true, X28, 0);
        }
    }

    fn c_call_before(&mut self) {
        let regs = c_arena_colors(Target::AArch64, self.env.heap, self.env.profile_bytes > 0);
        if !regs.is_empty() {
            self.record_address();
            for (i, r) in regs.into_iter().enumerate() {
                self.access_x16(true, r, 8 * i);
            }
        }
    }

    fn c_call_after(&mut self, sig: &Signature) {
        if let Some(c) = &sig.c
            && c.ret_buf >= 0
        {
            let off = 8 * (-1 - c.locs[c.ret_buf as usize]) as usize;
            self.emit_word(0xf940_0000 | (((off / 8) as u32) << 10) | (SP << 5) | X16);
            for (i, &r) in c.results.iter().enumerate() {
                self.access_x16(true, r as u32, 8 * i);
            }
        }
        if self.env.heap {
            self.record_address();
            self.access_x16(false, X28, 0);
        }
    }

    // --- Runtime Setup ---

    fn emit_address(&mut self, rd: u32, sym: &str) {
        let at0 = self.code.len();
        self.add_patch(at0, sym, PatchKind::DataPage);
        self.emit_word(0x9000_0000 | rd);
        let at1 = self.code.len();
        self.add_patch(at1, sym, PatchKind::DataLo12);
        self.emit_word(0x9100_0000 | (rd << 5) | rd);
    }

    fn map_arena(&mut self) {
        if self.env.freestanding {
            self.emit_address(X28, RT_ARENA_START);
            self.emit_address(X27, RT_ARENA_END);
            return;
        }
        self.emit_mov_imm(X1, ARENA_RESERVE);
        let lp = self.new_local_label();
        self.labels.insert(lp.clone(), self.code.len());
        self.emit_mov_reg(X0, XZR);
        self.emit_mov_imm(X2, MMAP_PROT);
        self.emit_mov_imm(3, MMAP_FLAGS);
        self.emit_mov_imm(4, u64::MAX);
        self.emit_mov_reg(5, XZR);
        self.emit_mov_imm(X8, GENERIC_MMAP);
        self.emit_word(ARM_SVC);
        let ok = self.new_local_label();
        self.emit_word(0xb140_041f); // cmn x0, #4096
        self.emit_b_cond(0x3, &ok);
        self.emit_word(0xd341_fc21); // lsr x1, x1, #1
        self.emit_mov_imm(X9, ARENA_MINIMUM);
        self.emit_cmp(X1, X9);
        self.emit_b_cond(0x2, &lp);
        self.emit_mov_imm(X0, ALLOC_TRAP_CODE);
        self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
        self.emit_word(ARM_SVC);
        self.labels.insert(ok, self.code.len());
        self.emit_mov_reg(X28, X0);
        self.emit_add_reg(X27, X0, X1);
    }

    fn install_stack_guard(&mut self) {
        let past = self.new_local_label();
        self.emit_b(&past);
        let handler_word = self.code.len();
        self.emit_mov_imm(X0, STACK_OVERFLOW_EXIT_CODE);
        self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
        self.emit_word(ARM_SVC);
        self.labels.insert(past, self.code.len());

        // mmap alt stack
        self.emit_mov_reg(X0, XZR);
        self.emit_mov_imm(X1, ALT_STACK_BYTES);
        self.emit_mov_imm(X2, MMAP_PROT);
        self.emit_mov_imm(3, MMAP_ANON_FLAGS);
        self.emit_mov_imm(4, u64::MAX);
        self.emit_mov_reg(5, XZR);
        self.emit_mov_imm(X8, GENERIC_MMAP);
        self.emit_word(ARM_SVC);
        let mapped = self.new_local_label();
        self.emit_word(0xb140_041f); // cmn x0, #4096
        self.emit_b_cond(0x3, &mapped);
        self.emit_mov_imm(X0, ALLOC_TRAP_CODE);
        self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
        self.emit_word(ARM_SVC);
        self.labels.insert(mapped, self.code.len());

        // Reserve 64 bytes on stack for stack_t (24) + sigaction (32)
        self.emit_word(0xd101_03ff); // sub sp, sp, #64
        self.emit_word(0xf900_03e0); // str x0, [sp] (ss_sp)
        self.emit_word(0xf900_07ff); // str xzr, [sp, #8] (ss_flags)
        self.emit_mov_imm(X9, ALT_STACK_BYTES);
        self.emit_word(0xf900_0be9); // str x9, [sp, #16] (ss_size)
        self.emit_word(0x9100_03e0); // mov x0, sp
        self.emit_mov_reg(X1, XZR);
        self.emit_mov_imm(X8, GENERIC_SIGALTSTACK);
        self.emit_word(ARM_SVC);

        // adr x9, handler
        let adr_at = self.code.len();
        let rel = (handler_word as i32 - adr_at as i32) * 4;
        let immlo = (rel as u32) & 3;
        let immhi = ((rel as u32) >> 2) & 0x7_ffff;
        self.emit_word(0x1000_0000 | (immlo << 29) | (immhi << 5) | X9);
        self.emit_word(0xf900_03e9); // str x9, [sp] (sa_handler)
        self.emit_mov_imm(X10, SA_ONSTACK);
        self.emit_word(0xf900_07ea); // str x10, [sp, #8] (sa_flags)
        self.emit_word(0xf900_0bff); // str xzr, [sp, #16] (sa_restorer)
        self.emit_word(0xf900_0fff); // str xzr, [sp, #24] (sa_mask)
        for sig in [SIG_SEGV, SIG_BUS] {
            self.emit_mov_imm(X0, sig);
            self.emit_word(0x9100_03e1); // mov x1, sp
            self.emit_mov_reg(X2, XZR);
            self.emit_mov_imm(3, 8);
            self.emit_mov_imm(X8, GENERIC_RT_SIGACTION);
            self.emit_word(ARM_SVC);
        }
        self.emit_word(0x9101_03ff); // add sp, sp, #64
    }

    // --- Instructions ---

    fn destination(&self, dst: ArmOp) -> Result<u32, EncodeError> {
        match dst {
            ArmOp::Reg(r) => Ok(r),
            ArmOp::Slot(_) => Ok(X16),
            _ => Err(EncodeError::enc("invalid AArch64 destination")),
        }
    }

    fn finish(&mut self, dst: ArmOp, result: u32) -> Result<(), EncodeError> {
        if let ArmOp::Slot(s) = dst {
            self.store_slot(result, s)?;
        }
        Ok(())
    }

    fn imm_op(&mut self, word: u32, dst: ArmOp, a: ArmOp) -> Result<(), EncodeError> {
        let left = self.load_into_reg(a, X16)?;
        let result = self.destination(dst)?;
        self.emit_word(word | (left << 5) | result);
        self.finish(dst, result)
    }

    fn instruction(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let dst = self.operand(inst.dst)?;
        let a = self.operand(inst.a)?;
        let b = self.operand(inst.b)?;
        match inst.op {
            Opcode::Mov => self.copy(dst, a),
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
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::MulHi
            | Opcode::UMulHi
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor => self.alu(inst.op, dst, a, b),
            Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => {
                self.checked(inst.op, dst, a, b)
            }
            Opcode::Shl => self.shift(false, dst, a, b),
            Opcode::Sar => self.shift(true, dst, a, b),
            Opcode::Popcnt | Opcode::Clz | Opcode::Ctz => self.bit_count(inst.op, dst, a),
            Opcode::AndNot => self.and_not(dst, a, b),
            Opcode::Div => self.div_mod(true, dst, a, b),
            Opcode::Mod => self.div_mod(false, dst, a, b),
            Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe => {
                let cond = Cond::of_set_op(inst.op).unwrap();
                self.setcc(cond, dst, a, b)
            }
            Opcode::Select => {
                let c = self.operand(inst.c)?;
                let d = self.operand(inst.d)?;
                self.select_value(inst.cmp, dst, a, b, c, d)
            }
            Opcode::Call => self.call(inst),
            Opcode::Argv => {
                self.emit_add_imm(X16, SP, self.argv_base)?;
                self.copy(dst, ArmOp::Reg(X16))
            }
            Opcode::Alloc => self.alloc(dst, a),
            Opcode::Load => self.memory(false, a, b, dst),
            Opcode::Store => {
                let c = self.operand(inst.c)?;
                self.memory(true, a, b, c)
            }
            Opcode::StoreByte => {
                let c = self.operand(inst.c)?;
                let rn = self.load_into_reg(a, X16)?;
                let rm = self.load_into_reg(b, X17)?;
                let rt = self.load_into_reg(c, X8)?;
                self.emit_word(0x3820_6800 | (rm << 16) | (rn << 5) | rt);
                Ok(())
            }
            Opcode::LoadByte => {
                let rn = self.load_into_reg(a, X16)?;
                let rm = self.load_into_reg(b, X17)?;
                self.emit_word(0x3860_6800 | (rm << 16) | (rn << 5) | X16);
                self.copy(dst, ArmOp::Reg(X16))
            }
            Opcode::Sys => self.sys(inst, dst),
            Opcode::ProfileBase => self.copy(dst, ArmOp::Reg(X26)),
            Opcode::DataAddr => {
                let rd = self.destination(dst)?;
                self.emit_address(rd, &inst.target);
                self.finish(dst, rd)
            }
            Opcode::FuncAddr => {
                let rd = self.destination(dst)?;
                let at0 = self.code.len();
                self.add_patch(at0, &inst.target, PatchKind::FuncPage);
                self.emit_word(0x9000_0000 | rd);
                let at1 = self.code.len();
                self.add_patch(at1, &inst.target, PatchKind::FuncLo12);
                self.emit_word(0x9100_0000 | (rd << 5) | rd);
                self.finish(dst, rd)
            }
            Opcode::CallIndirect => self.call_indirect(inst, dst, a),
            Opcode::Atomic => self.atomic(inst, dst),
            Opcode::Spawn => self.spawn(inst),
            Opcode::Join => self.join(inst, dst),
            Opcode::Fence => {
                if inst.target == hi_mir::FENCE_IO {
                    let at = self.code.len();
                    self.add_patch(at, "", PatchKind::Device);
                    self.emit_word(ARM_DMB_SY);
                } else {
                    self.emit_word(ARM_DMB_ISH);
                }
                Ok(())
            }
            Opcode::MMIORead => self.mmio_read(inst, dst, a),
            Opcode::MMIOWrite => {
                let c = self.operand(inst.c)?;
                self.mmio_write(inst, a, c)
            }
            Opcode::Prefetch => self.prefetch(a, b),
            Opcode::Vector => self.vector(inst),
            Opcode::HeapMark => self.copy(dst, ArmOp::Reg(X28)),
            Opcode::HeapReset => {
                let r = self.load_into_reg(a, X16)?;
                self.emit_mov_reg(X28, r);
                Ok(())
            }
            Opcode::LoadParam => {
                Err(EncodeError::enc("parameter load outside entry block head"))
            }
            Opcode::Phi => Err(EncodeError::enc("phi reached AArch64 encoder")),
            other => Err(EncodeError::enc(format!(
                "unsupported AArch64 opcode {other}"
            ))),
        }
    }

    fn alu(&mut self, op: Opcode, dst: ArmOp, mut a: ArmOp, mut b: ArmOp) -> Result<(), EncodeError> {
        if matches!(a, ArmOp::Imm(_)) && !matches!(b, ArmOp::Imm(_)) && is_commutative(op) {
            std::mem::swap(&mut a, &mut b);
        }
        if let ArmOp::Imm(imm) = b
            && !matches!(a, ArmOp::Imm(_))
        {
            if matches!(op, Opcode::Add | Opcode::Sub) {
                let (b0, b1) = if op == Opcode::Add {
                    (0x9100_0000u32, 0xd100_0000u32)
                } else {
                    (0xd100_0000u32, 0x9100_0000u32)
                };
                if let Some(f) = arm_add_sub_imm(imm) {
                    return self.imm_op(b0 | f, dst, a);
                }
                if let Some(f) = arm_add_sub_imm(imm.wrapping_neg()) {
                    return self.imm_op(b1 | f, dst, a);
                }
            }
            if matches!(op, Opcode::And | Opcode::Or | Opcode::Xor)
                && let Some(f) = arm_bitmask(imm)
            {
                let base = match op {
                    Opcode::And => 0x9200_0000u32,
                    Opcode::Or => 0xb200_0000u32,
                    _ => 0xd200_0000u32,
                };
                return self.imm_op(base | (f << 10), dst, a);
            }
        }
        let left = self.load_into_reg(a, X16)?;
        let right = self.load_into_reg(b, X17)?;
        let base = match op {
            Opcode::Add => 0x8b00_0000u32,
            Opcode::Sub => 0xcb00_0000,
            Opcode::Mul => 0x9b00_7c00,
            Opcode::MulHi => 0x9b40_7c00,
            Opcode::UMulHi => 0x9bc0_7c00,
            Opcode::And => 0x8a00_0000,
            Opcode::Or => 0xaa00_0000,
            Opcode::Xor => 0xca00_0000,
            _ => return Err(EncodeError::enc(format!("unsupported ALU op {op}"))),
        };
        let result = self.destination(dst)?;
        self.emit_word(base | (right << 16) | (left << 5) | result);
        self.finish(dst, result)
    }

    fn shift(&mut self, right: bool, dst: ArmOp, value: ArmOp, count: ArmOp) -> Result<(), EncodeError> {
        if let ArmOp::Imm(imm) = count
            && !matches!(value, ArmOp::Imm(_))
        {
            let s = (imm & 63) as u32;
            if right {
                return self.imm_op(0x9340_fc00 | (s << 16), dst, value);
            }
            let immr = (64 - s) & 63;
            let imms = 63 - s;
            return self.imm_op(0xd340_0000 | (immr << 16) | (imms << 10), dst, value);
        }
        let vreg = self.load_into_reg(value, X16)?;
        let creg = self.load_into_reg(count, X17)?;
        let result = self.destination(dst)?;
        self.emit_shift_var(right, result, vreg, creg);
        self.finish(dst, result)
    }

    fn bit_count(&mut self, op: Opcode, dst: ArmOp, a: ArmOp) -> Result<(), EncodeError> {
        let rn = self.load_into_reg(a, X16)?;
        let cssc = self.env.cpu.contains(Features::CSSC);
        match op {
            Opcode::Clz => self.emit_word(0xdac0_1000 | (rn << 5) | X16),
            Opcode::Ctz if cssc => self.emit_word(0xdac0_1800 | (rn << 5) | X16),
            Opcode::Ctz => {
                self.emit_word(0xdac0_0000 | (rn << 5) | X16);
                self.emit_word(0xdac0_1000 | (X16 << 5) | X16);
            }
            Opcode::Popcnt if cssc => self.emit_word(0xdac0_1c00 | (rn << 5) | X16),
            _ => {
                self.emit_word(0x9e67_0000 | (rn << 5) | D16);
                self.emit_word(0x0e20_5800 | (D16 << 5) | D16);
                self.emit_word(0x0e31_b800 | (D16 << 5) | D16);
                self.emit_word(0x9e66_0000 | (D16 << 5) | X16);
            }
        }
        self.copy(dst, ArmOp::Reg(X16))
    }

    fn and_not(&mut self, dst: ArmOp, a: ArmOp, b: ArmOp) -> Result<(), EncodeError> {
        let x = self.load_into_reg(a, X16)?;
        let y = self.load_into_reg(b, X17)?;
        self.emit_word(0x8a20_0000 | (y << 16) | (x << 5) | X16);
        self.copy(dst, ArmOp::Reg(X16))
    }

    fn div_mod(&mut self, quotient: bool, dst: ArmOp, num: ArmOp, den: ArmOp) -> Result<(), EncodeError> {
        let n = self.load_into_reg(num, X16)?;
        let d = self.load_into_reg(den, X17)?;
        self.emit_sdiv(X8, n, d);
        let res = if quotient {
            X8
        } else {
            self.emit_msub(X16, X8, d, n);
            X16
        };
        self.copy(dst, ArmOp::Reg(res))
    }

    fn checked(&mut self, op: Opcode, dst: ArmOp, mut a: ArmOp, mut b: ArmOp) -> Result<(), EncodeError> {
        if op != Opcode::SubChecked && matches!(a, ArmOp::Imm(_)) && !matches!(b, ArmOp::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        if op != Opcode::MulChecked
            && let ArmOp::Imm(imm) = b
            && !matches!(a, ArmOp::Imm(_))
        {
            let (b0, b1) = if op == Opcode::AddChecked {
                (0xb100_0000u32, 0xf100_0000u32)
            } else {
                (0xf100_0000u32, 0xb100_0000u32)
            };
            let chosen = arm_add_sub_imm(imm)
                .map(|f| b0 | f)
                .or_else(|| arm_add_sub_imm(imm.wrapping_neg()).map(|f| b1 | f));
            if let Some(word) = chosen {
                self.imm_op(word, dst, a)?;
                let ovf = self.overflow_label();
                self.emit_b_cond(COND_VS, &ovf);
                return Ok(());
            }
        }
        let left = self.load_into_reg(a, X16)?;
        let right = self.load_into_reg(b, X17)?;
        let result = self.destination(dst)?;
        let ovf = self.overflow_label();
        match op {
            Opcode::AddChecked => {
                self.emit_word(0xab00_0000 | (right << 16) | (left << 5) | result);
                self.emit_b_cond(COND_VS, &ovf);
            }
            Opcode::SubChecked => {
                self.emit_word(0xeb00_0000 | (right << 16) | (left << 5) | result);
                self.emit_b_cond(COND_VS, &ovf);
            }
            _ => {
                self.emit_word(0x9b40_7c00 | (right << 16) | (left << 5) | X8);
                self.emit_mul(result, left, right);
                self.emit_word(0xeb80_fc1f | (result << 16) | (X8 << 5));
                self.emit_b_cond(COND_NE, &ovf);
            }
        }
        self.finish(dst, result)
    }

    fn test_bits(&mut self, mut a: ArmOp, mut b: ArmOp) -> Result<(), EncodeError> {
        if matches!(a, ArmOp::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
        }
        let left = self.load_into_reg(a, X16)?;
        if let ArmOp::Imm(imm) = b
            && let Some(f) = arm_bitmask(imm)
        {
            self.emit_word(0xf200_001f | (f << 10) | (left << 5));
            return Ok(());
        }
        let right = self.load_into_reg(b, X17)?;
        self.emit_word(0xea00_001f | (right << 16) | (left << 5));
        Ok(())
    }

    fn compare(&mut self, a: ArmOp, b: ArmOp) -> Result<(), EncodeError> {
        if let ArmOp::Imm(imm) = b
            && !matches!(a, ArmOp::Imm(_))
        {
            let left = self.load_into_reg(a, X16)?;
            if let Some(f) = arm_add_sub_imm(imm) {
                self.emit_word(0xf100_001f | f | (left << 5));
                return Ok(());
            }
            if let Some(f) = arm_add_sub_imm(imm.wrapping_neg()) {
                self.emit_word(0xb100_001f | f | (left << 5));
                return Ok(());
            }
            let right = self.load_into_reg(b, X17)?;
            self.emit_cmp(left, right);
            return Ok(());
        }
        let left = self.load_into_reg(a, X16)?;
        let right = self.load_into_reg(b, X17)?;
        self.emit_cmp(left, right);
        Ok(())
    }

    fn setcc(&mut self, cond: Cond, dst: ArmOp, a: ArmOp, b: ArmOp) -> Result<(), EncodeError> {
        let code = arm_cond_code(cond)?;
        self.compare(a, b)?;
        let rd = self.destination(dst)?;
        self.emit_cset(rd, code);
        self.finish(dst, rd)
    }

    fn select_value(
        &mut self,
        cond: Cond,
        dst: ArmOp,
        a: ArmOp,
        b: ArmOp,
        c: ArmOp,
        d: ArmOp,
    ) -> Result<(), EncodeError> {
        let code = if cond == Cond::NZ {
            let left = self.load_into_reg(a, X16)?;
            self.emit_word(0xf100_001f | (left << 5));
            1
        } else {
            let code = arm_cond_code(cond)?;
            if matches!(cond, Cond::TestZ | Cond::TestNZ) {
                self.test_bits(a, b)?;
            } else {
                self.compare(a, b)?;
            }
            code
        };
        let on_true = self.load_into_reg(c, X16)?;
        let on_false = self.load_into_reg(d, X17)?;
        let rd = self.destination(dst)?;
        self.emit_word(0x9a80_0000 | (on_false << 16) | (code << 12) | (on_true << 5) | rd);
        self.finish(dst, rd)
    }

    // --- Scalar Floating Point ---

    fn float_op(&mut self, op: Opcode, dst: ArmOp, a: ArmOp, b: ArmOp) -> Result<(), EncodeError> {
        let fp_out = |d: ArmOp| match d {
            ArmOp::Fp(r) => r,
            _ => D16,
        };
        match op {
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
                let base = match op {
                    Opcode::FAdd => 0x1e60_2800u32,
                    Opcode::FSub => 0x1e60_3800,
                    Opcode::FMul => 0x1e60_0800,
                    _ => 0x1e60_1800,
                };
                let da = self.fp_in(a, D16)?;
                let db = self.fp_in(b, D17)?;
                let out = fp_out(dst);
                self.emit_word(base | (db << 16) | (da << 5) | out);
                self.copy(dst, ArmOp::Fp(out))
            }
            Opcode::FSqrt => {
                let da = self.fp_in(a, D16)?;
                let out = fp_out(dst);
                self.emit_word(0x1e61_c000 | (da << 5) | out);
                self.copy(dst, ArmOp::Fp(out))
            }
            Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => {
                let cond = match op {
                    Opcode::FEq => 0x0u32,
                    Opcode::FNe => 0x1,
                    Opcode::FLt => 0x4,
                    _ => 0x9,
                };
                let da = self.fp_in(a, D16)?;
                let db = self.fp_in(b, D17)?;
                self.emit_word(0x1e60_2000 | (db << 16) | (da << 5));
                let rd = self.destination(dst)?;
                self.emit_cset(rd, cond);
                self.finish(dst, rd)
            }
            Opcode::IntToFloat => {
                let r = self.load_into_reg(a, X16)?;
                let out = fp_out(dst);
                self.emit_word(0x9e62_0000 | (r << 5) | out);
                self.copy(dst, ArmOp::Fp(out))
            }
            Opcode::FloatToInt => {
                let da = self.fp_in(a, D16)?;
                let rd = self.destination(dst)?;
                self.emit_word(0x9e78_0000 | (da << 5) | rd);
                self.finish(dst, rd)
            }
            _ => Ok(()),
        }
    }

    // --- Memory, Arena, Prefetch, MMIO ---

    fn memory(&mut self, store: bool, base: ArmOp, index: ArmOp, v: ArmOp) -> Result<(), EncodeError> {
        let rn = self.load_into_reg(base, X16)?;
        let (fp, rt) = match v {
            ArmOp::Fp(r) => (1u32 << 26, r),
            _ if store => (0, self.load_into_reg(v, X8)?),
            ArmOp::Reg(r) => (0, r),
            _ => (0, X8),
        };
        if let ArmOp::Imm(imm) = index {
            let off = (imm as i64).wrapping_mul(8);
            if off >= 0 && off <= MAX_SLOT_OFFSET as i64 {
                let op = if store { 0xf900_0000u32 } else { 0xf940_0000u32 };
                self.emit_word(op | fp | (((off / 8) as u32) << 10) | (rn << 5) | rt);
            } else if (-256..0).contains(&off) {
                let op = if store { 0xf800_0000u32 } else { 0xf840_0000u32 };
                self.emit_word(op | fp | (((off as u32) & 0x1ff) << 12) | (rn << 5) | rt);
            } else {
                self.emit_mov_imm(X17, imm);
                self.register_indexed(store, fp, rt, rn, X17);
            }
        } else {
            let rm = self.load_into_reg(index, X17)?;
            self.register_indexed(store, fp, rt, rn, rm);
        }
        if !store && !matches!(v, ArmOp::Reg(_) | ArmOp::Fp(_)) {
            self.copy(v, ArmOp::Reg(rt))?;
        }
        Ok(())
    }

    fn register_indexed(&mut self, store: bool, fp: u32, rt: u32, rn: u32, rm: u32) {
        let op = if store { 0xf820_7800u32 } else { 0xf860_7800u32 };
        self.emit_word(op | fp | (rm << 16) | (rn << 5) | rt);
    }

    fn prefetch(&mut self, base: ArmOp, index: ArmOp) -> Result<(), EncodeError> {
        let rn = self.load_into_reg(base, X16)?;
        if let ArmOp::Imm(imm) = index {
            let off = (imm as i64).wrapping_mul(8);
            if off >= 0 && off <= MAX_SLOT_OFFSET as i64 {
                self.emit_word(ARM_PRFM_IMM | (((off / 8) as u32) << 10) | (rn << 5));
                return Ok(());
            } else if (-256..0).contains(&off) {
                self.emit_word(ARM_PRFUM | (((off as u32) & 0x1ff) << 12) | (rn << 5));
                return Ok(());
            }
            self.emit_mov_imm(X17, imm);
            self.emit_word(ARM_PRFM_REG | (X17 << 16) | (rn << 5));
            return Ok(());
        }
        let rm = self.load_into_reg(index, X17)?;
        self.emit_word(ARM_PRFM_REG | (rm << 16) | (rn << 5));
        Ok(())
    }

    fn alloc(&mut self, dst: ArmOp, words: ArmOp) -> Result<(), EncodeError> {
        let w = self.load_into_reg(words, X17)?;
        self.emit_sub_reg(X16, X27, X28);
        self.emit_word(0xd343_fc00 | (X16 << 5) | X16); // lsr x16, x16, #3
        self.emit_cmp(X16, w);
        let hs = self.code.len();
        self.emit_word(0);
        if self.flush {
            self.emit_bl(RT_FLUSH);
        }
        self.emit_mov_imm(X0, ALLOC_TRAP_CODE);
        if self.env.freestanding {
            self.emit_bl(RT_HALT);
        } else {
            self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
            self.emit_word(ARM_SVC);
        }
        let delta = (self.code.len() - hs) as u32;
        self.code[hs] = 0x5400_0000 | (delta << 5) | 2;
        self.emit_add_shift(X16, X28, w, 3);
        self.copy(dst, ArmOp::Reg(X28))?;
        self.emit_mov_reg(X28, X16);
        Ok(())
    }

    fn mmio_read(&mut self, inst: &Inst, dst: ArmOp, a: ArmOp) -> Result<(), EncodeError> {
        let rn = self.load_into_reg(a, X16)?;
        let rt = self.destination(dst)?;
        let at = self.code.len();
        self.add_patch(at, "", PatchKind::Device);
        let base = match inst.b.as_imm().unwrap_or(8) {
            1 => 0x3940_0000u32,
            2 => 0x7940_0000,
            4 => 0xb940_0000,
            _ => 0xf940_0000,
        };
        self.emit_word(base | (rn << 5) | rt);
        self.finish(dst, rt)
    }

    fn mmio_write(&mut self, inst: &Inst, a: ArmOp, c: ArmOp) -> Result<(), EncodeError> {
        let rn = self.load_into_reg(a, X16)?;
        let rt = self.load_into_reg(c, X17)?;
        let at = self.code.len();
        self.add_patch(at, "", PatchKind::Device);
        let base = match inst.b.as_imm().unwrap_or(8) {
            1 => 0x3900_0000u32,
            2 => 0x7900_0000,
            4 => 0xb900_0000,
            _ => 0xf900_0000,
        };
        self.emit_word(base | (rn << 5) | rt);
        Ok(())
    }

    // --- Calls, Tail Calls, Syscall, Atomics, Spawn/Join ---

    fn place_arguments(&mut self, inst: &Inst, sig: &Signature) -> Result<(), EncodeError> {
        let locs = self.rf.arg_locs(sig);
        let mut moves = Vec::with_capacity(inst.args.len());
        for (i, &arg) in inst.args.iter().enumerate() {
            let op = self.operand(arg)?;
            let loc = locs[i];
            if loc < 0 {
                self.copy(ArmOp::Stack(8 * (-1 - loc) as usize), op)?;
            } else {
                let dst = self.operand(Value::VReg(loc as u32))?;
                moves.push((dst, op));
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
        self.emit_bl(&inst.target);
        if sig.c.is_some() {
            self.c_call_after(&sig);
        }
        self.popped(&sig)?;
        let dst = self.operand(inst.dst)?;
        if dst != ArmOp::None {
            let rc = self.rf.result_color(&sig);
            if rc >= 0 {
                let res = self.operand(Value::VReg(rc as u32))?;
                self.copy(dst, res)?;
            }
        }
        Ok(())
    }

    fn call_indirect(&mut self, inst: &Inst, dst: ArmOp, code: ArmOp) -> Result<(), EncodeError> {
        let sig = parse_indirect_sig(&inst.target)?;
        if !matches!(code, ArmOp::Reg(_) | ArmOp::Slot(_)) {
            return Err(EncodeError::enc(format!("indirect call through {}", inst.a)));
        }
        self.place_arguments(inst, &sig)?;
        let r = self.load_into_reg(code, X16)?;
        let at = self.code.len();
        self.add_patch(at, &inst.target, PatchKind::Indirect);
        self.emit_word(ARM_BLR | (r << 5));
        self.popped(&sig)?;
        if dst != ArmOp::None {
            let rc = self.rf.result_color(&sig);
            if rc >= 0 {
                let res = self.operand(Value::VReg(rc as u32))?;
                self.copy(dst, res)?;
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
            self.copy(ArmOp::Reg(X17), c)?;
        }
        let pops = 8 * self.rf.popped(&sig);
        let shift = self.frame + self.pop_bytes - pops;
        self.save_restore(true)?;
        let words = if shift > 0 { self.rf.stack_args(&sig) } else { 0 };
        if words > 0 {
            self.emit_add_imm(X8, SP, shift)?;
            for j in (0..words).rev() {
                self.emit_load_reg(X16, SP, 8 * j)?;
                self.emit_store_reg(X16, X8, 8 * j)?;
            }
        }
        if shift > 0 {
            self.emit_add_imm(SP, SP, shift)?;
        }
        if inst.op == Opcode::CallIndirect {
            let at = self.code.len();
            self.add_patch(at, &inst.target, PatchKind::Indirect);
            self.emit_word(ARM_BR | (X17 << 5));
        } else {
            self.emit_b(&inst.target);
        }
        Ok(())
    }

    fn sys(&mut self, inst: &Inst, dst: ArmOp) -> Result<(), EncodeError> {
        if self.env.freestanding {
            match inst.target.as_str() {
                "write" => {
                    let mut moves = Vec::with_capacity(inst.args.len());
                    for (i, &arg) in inst.args.iter().enumerate() {
                        let src = self.operand(arg)?;
                        moves.push((ArmOp::Reg(X0 + i as u32), src));
                    }
                    self.parallel_move(moves)?;
                    self.emit_bl(RT_WRITE);
                    return self.copy(dst, ArmOp::Reg(X0));
                }
                "futex_wait" | "futex_wake" | "mbind" => {
                    return self.copy(dst, ArmOp::Imm(0));
                }
                other => {
                    return Err(EncodeError::enc(format!(
                        "freestanding target does not support syscall {other}"
                    )));
                }
            }
        }
        let call = linux_syscall(&inst.target, Target::AArch64)?;
        let mut moves = Vec::with_capacity(call.args.len());
        for (i, arg) in call.args.iter().enumerate() {
            let src = if arg.operand >= 0 {
                self.operand(inst.args[arg.operand as usize])?
            } else {
                ArmOp::Imm(arg.value)
            };
            moves.push((ArmOp::Reg(i as u32), src));
        }
        self.parallel_move(moves)?;
        self.emit_mov_imm(X8, call.number);
        self.emit_word(ARM_SVC);
        self.copy(dst, ArmOp::Reg(X0))
    }

    fn atomic(&mut self, inst: &Inst, dst: ArmOp) -> Result<(), EncodeError> {
        let base = self.operand(inst.args[0])?;
        let idx = self.operand(inst.args[1])?;
        let rb = self.load_into_reg(base, X16)?;
        let ri = self.load_into_reg(idx, X17)?;
        self.emit_add_shift(X8, rb, ri, 3);
        const LDAXR: u32 = 0xc85f_fc00;
        const STLXR: u32 = 0xc800_fc00;
        let lse = self.env.cpu.contains(Features::LSE);
        match inst.target.as_str() {
            hi_mir::ATOMIC_GET => {
                self.emit_word(0xc8df_fc00 | (X8 << 5) | X16);
            }
            hi_mir::ATOMIC_SET => {
                let op = self.operand(inst.args[2])?;
                let v = self.load_into_reg(op, X17)?;
                self.emit_word(0xc89f_fc00 | (X8 << 5) | v);
                return Ok(());
            }
            hi_mir::ATOMIC_ADD => {
                let op = self.operand(inst.args[2])?;
                let mut v = self.load_into_reg(op, X17)?;
                if lse {
                    self.emit_word(0xf8e0_0000 | (v << 16) | (X8 << 5) | X16);
                } else {
                    if v != X17 {
                        self.emit_mov_reg(X17, v);
                        v = X17;
                    }
                    let lp = self.new_local_label();
                    self.labels.insert(lp.clone(), self.code.len());
                    self.emit_word(LDAXR | (X8 << 5) | X16);
                    self.emit_add_reg(X10, X16, v);
                    self.emit_word(STLXR | (X9 << 16) | (X8 << 5) | X10);
                    self.emit_cbnz(X9, &lp, false);
                }
            }
            hi_mir::ATOMIC_CAS => {
                if lse {
                    let eop = self.operand(inst.args[2])?;
                    let exp = self.load_into_reg(eop, X16)?;
                    if exp != X16 {
                        self.emit_mov_reg(X16, exp);
                    }
                    let vop = self.operand(inst.args[3])?;
                    let v = self.load_into_reg(vop, X17)?;
                    self.emit_word(0xc8e0_fc00 | (X16 << 16) | (X8 << 5) | v);
                } else {
                    let eop = self.operand(inst.args[2])?;
                    let vop = self.operand(inst.args[3])?;
                    self.parallel_move(vec![(ArmOp::Reg(X10), eop), (ArmOp::Reg(X17), vop)])?;
                    let lp = self.new_local_label();
                    let done = self.new_local_label();
                    self.labels.insert(lp.clone(), self.code.len());
                    self.emit_word(LDAXR | (X8 << 5) | X16);
                    self.emit_cmp(X16, X10);
                    self.emit_b_cond(COND_NE, &done);
                    self.emit_word(STLXR | (X9 << 16) | (X8 << 5) | X17);
                    self.emit_cbnz(X9, &lp, false);
                    self.labels.insert(done, self.code.len());
                    self.emit_word(0xd503_3f5f); // clrex
                }
            }
            other => return Err(EncodeError::enc(format!("unknown atomic {other:?}"))),
        }
        self.copy(dst, ArmOp::Reg(X16))
    }

    fn spawn(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.copy(ArmOp::Reg(X9), task)?;
        self.emit_mov_reg(X0, XZR);
        self.emit_mov_imm(X1, THREAD_STACK_BYTES);
        self.emit_mov_imm(X2, MMAP_PROT);
        self.emit_mov_imm(3, MMAP_FLAGS);
        self.emit_mov_imm(4, u64::MAX);
        self.emit_mov_reg(5, XZR);
        self.emit_mov_imm(X8, GENERIC_MMAP);
        self.emit_word(ARM_SVC);
        let fail = self.new_local_label();
        self.emit_word(0xb140_041f); // cmn x0, #4096
        self.emit_b_cond(0x2, &fail); // b.cs fail
        self.emit_mov_imm(X16, THREAD_STACK_BYTES);
        self.emit_add_reg(X1, X0, X16);
        self.emit_word(0xd100_4021); // sub x1, x1, #16
        self.emit_word(0xf900_0029); // str x9, [x1]
        self.emit_mov_imm(X0, CLONE_FLAGS);
        self.emit_mov_reg(X2, X9);
        self.emit_mov_reg(3, XZR);
        self.emit_mov_reg(4, X9);
        self.emit_mov_imm(X8, GENERIC_CLONE);
        self.emit_word(ARM_SVC);
        self.emit_cmp(X0, XZR);
        self.emit_b_cond(11, &fail); // b.lt fail
        let parent = self.new_local_label();
        self.emit_cbnz(X0, &parent, true);
        // Child
        self.map_arena();
        self.emit_word(0xf940_03f3); // ldr x19, [sp]
        self.emit_word(0xf940_0a60); // ldr x0, [x19, #16]
        self.emit_word(0xf940_0e61); // ldr x1, [x19, #24]
        self.emit_bl(&inst.target);
        self.emit_word(0xf900_0660); // str x0, [x19, #8]
        self.emit_mov_reg(X0, XZR);
        self.emit_mov_imm(X8, GENERIC_EXIT);
        self.emit_word(ARM_SVC);
        self.labels.insert(fail, self.code.len());
        self.emit_mov_imm(X0, ALLOC_TRAP_CODE);
        self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
        self.emit_word(ARM_SVC);
        self.labels.insert(parent, self.code.len());
        Ok(())
    }

    fn join(&mut self, inst: &Inst, dst: ArmOp) -> Result<(), EncodeError> {
        if self.env.freestanding {
            return Err(EncodeError::enc(
                "freestanding target does not support threads",
            ));
        }
        let task = self.operand(inst.args[0])?;
        self.copy(ArmOp::Reg(X9), task)?;
        let lp = self.new_local_label();
        let done = self.new_local_label();
        self.labels.insert(lp.clone(), self.code.len());
        self.emit_word(0xb940_0122); // ldr w2, [x9]
        self.emit_cbz(X2, &done, false);
        self.emit_mov_reg(X0, X9);
        self.emit_mov_imm(X1, FUTEX_WAIT);
        self.emit_mov_reg(3, XZR);
        self.emit_mov_imm(X8, GENERIC_FUTEX);
        self.emit_word(ARM_SVC);
        self.emit_b(&lp);
        self.labels.insert(done, self.code.len());
        self.emit_word(0xf940_0520); // ldr x0, [x9, #8]
        self.copy(dst, ArmOp::Reg(X0))
    }

    // --- NEON Vector Loops ---

    fn vector(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let prog = parse_vector_program(&inst.target)?;
        let dst_op = self.operand(inst.a)?;
        let count_op = self.operand(inst.d)?;
        let red = prog.reduction().map(str::to_owned);
        let fd = prog.fold().map(str::to_owned);
        let uses_c = prog.uses_c();
        let uses_y = prog.uses_y();

        let mut moves = Vec::new();
        if red.is_none() {
            moves.push((ArmOp::Reg(10), dst_op));
        }
        if prog.kind != "fill" {
            moves.push((ArmOp::Reg(11), self.operand(inst.b)?));
        }
        if uses_c || uses_y {
            moves.push((ArmOp::Reg(12), self.operand(inst.c)?));
        }
        moves.push((ArmOp::Reg(X9), count_op));
        for (i, &arg) in inst.args.iter().enumerate() {
            moves.push((ArmOp::Fp(VECTOR_ARG_VREG + i as u32), self.operand(arg)?));
        }
        self.parallel_move(moves)?;
        self.emit_word(0xd340_0000 | (61 << 16) | (60 << 10) | (9 << 5) | 9); // lsl x9, x9, #3
        for i in 0..inst.args.len() {
            let r = VECTOR_ARG_VREG + i as u32;
            self.emit_word(0x4e08_0400 | (r << 5) | r); // dup v_r.2d, v_r.d[0]
        }

        if let Some(ref fkind) = fd {
            return self.neon_fold(inst, fkind, &prog.steps, uses_c, uses_y);
        }
        if let Some(ref rkind) = red {
            if rkind == "and" {
                self.emit_word(0x6f07_e7e5); // movi v5.2d, #-1
            } else {
                self.emit_word(0x6f00_e405); // movi v5.2d, #0
            }
        }
        let done = self.new_local_label();
        let lp = self.new_local_label();
        self.emit_cbz(X9, &done, true);
        if uses_c {
            self.emit_word(0x4e08_0c00 | (12 << 5) | 2); // dup v2.2d, x12
        }
        self.labels.insert(lp.clone(), self.code.len());
        self.emit_word(0xd100_0000 | (16 << 10) | (9 << 5) | 9); // sub x9, x9, #16
        if prog.kind != "fill" {
            self.emit_word(0x3ce0_6800 | (9 << 16) | (11 << 5)); // ldr q0, [x11, x9]
        }
        if uses_y {
            self.emit_word(0x3ce0_6800 | (9 << 16) | (12 << 5) | 1); // ldr q1, [x12, x9]
        }
        let result = match prog.kind.as_str() {
            "fill" => 2u32,
            "copy" => 0u32,
            _ => self.neon_steps(&prog.steps)?,
        };
        if let Some(ref rkind) = red {
            let op = neon_lane_op(rkind)?;
            self.emit_word(op | (result << 16) | (5 << 5) | 5);
        } else {
            self.emit_word(0x3ca0_6800 | (9 << 16) | (10 << 5) | result); // str q, [x10, x9]
        }
        self.emit_cbnz(X9, &lp, true);
        self.labels.insert(done, self.code.len());
        if let Some(ref rkind) = red {
            let op = neon_lane_op(rkind)?;
            self.emit_word(0x6e05_40a6); // ext v6.16b, v5.16b, v5.16b, #8
            self.emit_word(op | (6 << 16) | (5 << 5) | 5);
            self.emit_word(0x9e66_00b0); // fmov x16, d5
            let dst = self.operand(inst.dst)?;
            self.copy(dst, ArmOp::Reg(X16))?;
        }
        Ok(())
    }

    fn neon_steps(&mut self, steps: &[VecStep]) -> Result<u32, EncodeError> {
        let mut vreg: HashMap<String, u32> = HashMap::new();
        vreg.insert("x".to_owned(), 0);
        vreg.insert("y".to_owned(), 1);
        vreg.insert("c".to_owned(), 2);
        for i in 0..8u32 {
            vreg.insert(format!("c{}", i + 1), VECTOR_ARG_VREG + i);
        }
        let mut result = 0u32;
        let mut out = 3u32;
        for (idx, st) in steps.iter().enumerate() {
            let a = resolve_vreg(&vreg, &st.a)?;
            match st.op.as_str() {
                "shl" => {
                    self.emit_word(0x4f00_5400 | (((64 + st.shift) as u32) << 16) | (a << 5) | out);
                }
                "sar" => {
                    let s = st.shift.clamp(1, 63) as u32;
                    self.emit_word(0x4f00_0400 | ((128 - s) << 16) | (a << 5) | out);
                }
                "fsqrt" => self.emit_word(0x6ee1_f800 | (a << 5) | out),
                "mul" => {
                    let b = resolve_vreg(&vreg, &st.b)?;
                    for w in neon_mul64(a, b, out) {
                        self.emit_word(w);
                    }
                }
                op => {
                    let b = resolve_vreg(&vreg, &st.b)?;
                    let w = neon_lane_op(op)?;
                    self.emit_word(w | (b << 16) | (a << 5) | out);
                }
            }
            vreg.insert("t0".to_owned(), out);
            vreg.insert(format!("t{idx}"), out);
            result = out;
            out = 7 - out;
        }
        Ok(result)
    }

    fn neon_fold(
        &mut self,
        inst: &Inst,
        name: &str,
        steps: &[VecStep],
        uses_c: bool,
        uses_y: bool,
    ) -> Result<(), EncodeError> {
        let scalar = match name {
            "fadd" => 0x1e60_2800u32,
            "fsub" => 0x1e60_3800,
            "fmul" => 0x1e60_0800,
            _ => return Err(EncodeError::enc(format!("no NEON fold {name:?}"))),
        };
        self.emit_word(0x9e67_0000 | (10 << 5) | 5);
        self.emit_word(0xaa09_03f0);
        let done = self.new_local_label();
        let lp = self.new_local_label();
        self.emit_cbz(X9, &done, true);
        if uses_c {
            self.emit_word(0x4e08_0c00 | (12 << 5) | 2);
        }
        self.labels.insert(lp.clone(), self.code.len());
        self.emit_word(0xcb00_0000 | (9 << 16) | (16 << 5) | 17);
        self.emit_word(0x3ce0_6800 | (17 << 16) | (11 << 5));
        if uses_y {
            self.emit_word(0x3ce0_6800 | (17 << 16) | (12 << 5) | 1);
        }
        let r = self.neon_steps(steps)?;
        self.emit_word(scalar | (r << 16) | (5 << 5) | 5);
        self.emit_word(0x5e18_0400 | (r << 5) | 6);
        self.emit_word(scalar | (6 << 16) | (5 << 5) | 5);
        self.emit_word(0xd100_0000 | (16 << 10) | (9 << 5) | 9);
        self.emit_cbnz(X9, &lp, true);
        self.labels.insert(done, self.code.len());
        self.emit_word(0x9e66_00b0);
        let dst = self.operand(inst.dst)?;
        self.copy(dst, ArmOp::Reg(X16))
    }

    // --- Terminators ---

    fn branch(&mut self, term: &Term) -> Result<(), EncodeError> {
        let mut a = self.operand(term.a)?;
        let mut b = self.operand(term.b)?;
        let cmp = term.cmp;
        if cmp != Cond::NZ
            && let (ArmOp::Imm(av), ArmOp::Imm(bv)) = (a, b)
        {
            let target = if cmp.holds(av, bv) {
                &term.then_label
            } else {
                &term.else_label
            };
            self.jump_unless_next(target);
            return Ok(());
        }
        if matches!(cmp, Cond::Eq | Cond::Ne) && a == ArmOp::Imm(0) {
            std::mem::swap(&mut a, &mut b);
        }
        if matches!(cmp, Cond::Eq | Cond::Ne) && b == ArmOp::Imm(0) {
            return self.zero_branch(cmp == Cond::Eq, a, term);
        }
        if cmp == Cond::NZ {
            return self.zero_branch(false, a, term);
        }
        let code = arm_cond_code(cmp)?;
        if matches!(cmp, Cond::TestZ | Cond::TestNZ) {
            self.test_bits(a, b)?;
        } else {
            self.compare(a, b)?;
        }
        if self.next_label == term.then_label {
            self.emit_b_cond(code ^ 1, &term.else_label);
            return Ok(());
        }
        self.emit_b_cond(code, &term.then_label);
        self.jump_unless_next(&term.else_label);
        Ok(())
    }

    fn zero_branch(&mut self, if_zero: bool, value: ArmOp, term: &Term) -> Result<(), EncodeError> {
        if let ArmOp::Imm(v) = value {
            let target = if (v == 0) == if_zero {
                &term.then_label
            } else {
                &term.else_label
            };
            self.jump_unless_next(target);
            return Ok(());
        }
        let reg = self.load_into_reg(value, X16)?;
        if self.next_label == term.then_label {
            if if_zero {
                self.emit_cbnz(reg, &term.else_label, true);
            } else {
                self.emit_cbz(reg, &term.else_label, true);
            }
            return Ok(());
        }
        if if_zero {
            self.emit_cbz(reg, &term.then_label, true);
        } else {
            self.emit_cbnz(reg, &term.then_label, true);
        }
        self.jump_unless_next(&term.else_label);
        Ok(())
    }

    fn ret(&mut self, mut value: ArmOp) -> Result<(), EncodeError> {
        if value == ArmOp::None {
            value = ArmOp::Imm(0);
        }
        let rc = self.rf.result_color(&self.func.signature());
        if rc >= 0 {
            let res = self.operand(Value::VReg(rc as u32))?;
            self.copy(res, value)?;
        }
        self.epilogue()?;
        self.emit_word(ARM_RET);
        Ok(())
    }

    fn exit(&mut self, mut value: ArmOp) -> Result<(), EncodeError> {
        if value == ArmOp::None {
            value = ArmOp::Imm(0);
        }
        if let ArmOp::Imm(v) = value {
            self.emit_mov_imm(X0, v);
        } else {
            let src = self.load_into_reg(value, X16)?;
            self.emit_mov_reg(X0, src);
        }
        if self.env.freestanding {
            self.emit_bl(RT_HALT);
        } else {
            self.emit_mov_imm(X8, GENERIC_EXIT_GROUP);
            self.emit_word(ARM_SVC);
            self.emit_word(ARM_BRK);
        }
        Ok(())
    }
}

fn arm_cond_code(c: Cond) -> Result<u32, EncodeError> {
    Ok(match c {
        Cond::Eq | Cond::TestZ => 0,
        Cond::Ne | Cond::TestNZ => 1,
        Cond::Lt => 11,
        Cond::Le => 13,
        Cond::Gt => 12,
        Cond::Ge => 10,
        Cond::NZ => return Err(EncodeError::enc("Cond::NZ has no direct AArch64 cond code")),
    })
}

fn neon_lane_op(op: &str) -> Result<u32, EncodeError> {
    Ok(match op {
        "add" => 0x4ee0_8400,
        "sub" => 0x6ee0_8400,
        "and" => 0x4e20_1c00,
        "or" => 0x4ea0_1c00,
        "xor" => 0x6e20_1c00,
        "fadd" => 0x4e60_d400,
        "fsub" => 0x4ee0_d400,
        "fmul" => 0x6e60_dc00,
        "fdiv" => 0x6e60_fc00,
        other => return Err(EncodeError::enc(format!("no NEON lane op {other:?}"))),
    })
}

fn neon_mul64(a: u32, b: u32, out: u32) -> [u32; 8] {
    [
        0x0ea1_2800 | (a << 5) | 17,
        0x0ea1_2800 | (b << 5) | 7,
        0x4ea0_0800 | (b << 5) | 16,
        0x4ea0_9c00 | (a << 16) | (16 << 5) | 16,
        0x6ea0_2800 | (16 << 5) | 16,
        0x4f00_5400 | (96 << 16) | (16 << 5) | 16,
        0x2ea0_8000 | (7 << 16) | (17 << 5) | 16,
        0x4ea0_1c00 | (16 << 16) | (16 << 5) | out,
    ]
}

fn resolve_vreg(map: &HashMap<String, u32>, name: &str) -> Result<u32, EncodeError> {
    if let Some(&r) = map.get(name) {
        return Ok(r);
    }
    if let Some(idx) = vector_arg_index(name)
        && let Some(&r) = map.get(&format!("c{}", idx + 1))
    {
        return Ok(r);
    }
    Err(EncodeError::enc(format!("unknown NEON operand {name:?}")))
}
