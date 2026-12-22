//! State-of-the-art, Rayon-parallelized RFC 9669 eBPF (`bpfel-unknown-none`) encoder.
//!
//! Features:
//! - RFC 9669 little-endian 64-bit instructions (`r0..r9`, `r10` read-only FP)
//! - Signed `SDIV`/`SMOD` (offset = 1, eBPF ISA v4)
//! - 512-byte stack frame layout: frame blocks (`OpFrameLoad`/`OpFrameStore`/`OpFrameAddr`/
//!   `OpBlockLoad`/`OpBlockStore`), spill slots, helper scratch words, and trap propagation word
//! - `std::bpf` helper expansions (map lookup/update/delete/atomic-add, ringbuf, ktime/cpu/pid/prandom,
//!   redirect, trace_printk, ctx_load, packet_load)
//! - Map `LDDW` relocations (`RelocKind::Bpf64`) and bpf-to-bpf subprogram calls (`BPF_PSEUDO_CALL`)
//! - Rayon-parallel per-function encoding with deterministic concatenation and call/branch patching

use std::collections::{HashMap, HashSet};

use hi_mir::{
    BPFProgram, Cond, DebugParam, FuncDebug, FuncMap, Function, Inst, LineEntry, Module, Opcode,
    Reloc, RelocKind, TRAP_EXIT_CODE, Term, TermKind, Value, for_each_term_use, for_each_use,
    is_float_op, reg_file_of,
};
use rayon::prelude::*;

use crate::common::{EncodeError, function_layout_order, param_head};

// RFC 9669 eBPF opcodes
pub const BPF_X: u8 = 0x08;
pub const BPF_K: u8 = 0x00;
pub const BPF_MOV: u8 = 0xb7;
pub const BPF_ADD: u8 = 0x07;
pub const BPF_SUB: u8 = 0x17;
pub const BPF_MUL: u8 = 0x27;
pub const BPF_DIV: u8 = 0x37;
pub const BPF_OR: u8 = 0x47;
pub const BPF_AND: u8 = 0x57;
pub const BPF_LSH: u8 = 0x67;
pub const BPF_MOD: u8 = 0x97;
pub const BPF_XOR: u8 = 0xa7;
pub const BPF_ARSH: u8 = 0xc7;
pub const BPF_JA: u8 = 0x05;
pub const BPF_JEQ: u8 = 0x15;
pub const BPF_JGT: u8 = 0x25;
pub const BPF_JNE: u8 = 0x55;
pub const BPF_JSGT: u8 = 0x65;
pub const BPF_JSGE: u8 = 0x75;
pub const BPF_JSLT: u8 = 0xc5;
pub const BPF_JSLE: u8 = 0xd5;
pub const BPF_CALL: u8 = 0x85;
pub const BPF_EXIT: u8 = 0x95;
pub const BPF_LDDW: u8 = 0x18;
pub const BPF_LDXW: u8 = 0x61;
pub const BPF_LDXH: u8 = 0x69;
pub const BPF_LDXB: u8 = 0x71;
pub const BPF_LDXDW: u8 = 0x79;
pub const BPF_STB: u8 = 0x72;
pub const BPF_STXB: u8 = 0x73;
pub const BPF_STDW: u8 = 0x7a;
pub const BPF_STXDW: u8 = 0x7b;
pub const BPF_ATOMIC_ADD_DW: u8 = 0xdb;
pub const BPF_TO_BE: u8 = 0xdc;

pub const BPF_PSEUDO_CALL: u8 = 1;
pub const BPF_PSEUDO_MAP_FD: u8 = 1;

pub const R0: u8 = 0;
pub const R1: u8 = 1;
pub const R2: u8 = 2;
pub const R3: u8 = 3;
pub const R4: u8 = 4;
pub const R5: u8 = 5;
pub const R10: u8 = 10;

const BPF_ARG_REGS: usize = 5;
const BPF_MAX_SLOT: usize = 512 - 8;
const BPF_FRAME_WORDS: u64 = 64;

const BPF_RUNTIME_PREFIX: &str = "bpf%";
const BPF_RUNTIME_MAP: &str = "bpf%map$";
const BPF_RUNTIME_LOOKUP: &str = "bpf%lookup";
const BPF_RUNTIME_UPDATE: &str = "bpf%update";
const BPF_RUNTIME_DELETE: &str = "bpf%delete";
const BPF_RUNTIME_ADD: &str = "bpf%add";
const BPF_RUNTIME_RINGBUF: &str = "bpf%ringbuf";
const BPF_RUNTIME_KTIME: &str = "bpf%ktime";
const BPF_RUNTIME_CPU: &str = "bpf%cpu";
const BPF_RUNTIME_PID_TGID: &str = "bpf%pidTgid";
const BPF_RUNTIME_PRANDOM: &str = "bpf%prandom";
const BPF_RUNTIME_REDIRECT: &str = "bpf%redirect";
const BPF_RUNTIME_TRACE_PRINT: &str = "bpf%tracePrintk$";
const BPF_RUNTIME_CTX_LOAD: &str = "bpf%ctxLoad$";
const BPF_RUNTIME_PACKET: &str = "bpf%packetLoad$";

// Standard Linux BPF helper IDs
const HELPER_MAP_LOOKUP: i32 = 1;
const HELPER_MAP_UPDATE: i32 = 2;
const HELPER_MAP_DELETE: i32 = 3;
const HELPER_KTIME_GET_NS: i32 = 5;
const HELPER_TRACE_PRINTK: i32 = 6;
const HELPER_PRANDOM_U32: i32 = 7;
const HELPER_SMP_PROCESSOR: i32 = 8;
const HELPER_PID_TGID: i32 = 14;
const HELPER_REDIRECT: i32 = 23;
const HELPER_SKB_LOAD_BYTES: i32 = 26;
const HELPER_RINGBUF_OUTPUT: i32 = 130;

/// eBPF program context kind derived from ELF section name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpfContext {
    None,
    Xdp,
    Socket,
    Kprobe,
    Tracepoint,
}

/// Derives the eBPF program context type from an ELF section name.
pub fn bpf_context_of(section: &str) -> BpfContext {
    if section == "xdp" || section.starts_with("xdp/") || section == "xdp.frags" {
        BpfContext::Xdp
    } else if section == "socket" || section.starts_with("socket/") {
        BpfContext::Socket
    } else if section.starts_with("kprobe/") || section.starts_with("kretprobe/") {
        BpfContext::Kprobe
    } else if section.starts_with("tracepoint/") || section.starts_with("tp/") {
        BpfContext::Tracepoint
    } else {
        BpfContext::None
    }
}

/// Converts a HILANG map declaration name into its C-identifier ELF/BTF symbol.
pub fn bpf_symbol(name: &str) -> String {
    name.bytes()
        .enumerate()
        .map(|(i, c)| {
            if c == b'_'
                || c.is_ascii_lowercase()
                || c.is_ascii_uppercase()
                || (i > 0 && c.is_ascii_digit())
            {
                c as char
            } else {
                '_'
            }
        })
        .collect()
}

/// Validates a context field load `(off, size)` against the program's context type.
pub fn check_ctx_access(ctx: BpfContext, off: u64, size: u64) -> Result<(), EncodeError> {
    if !matches!(size, 1 | 2 | 4 | 8) || !off.is_multiple_of(size) || off >= (1 << 16) {
        return Err(EncodeError::enc(format!(
            "Bpf.ctxLoad reads an aligned field of 1, 2, 4 or 8 bytes, not {size} bytes at {off}"
        )));
    }
    match ctx {
        BpfContext::Xdp => {
            if !(size == 4 && matches!(off, 12 | 16 | 20)) {
                return Err(EncodeError::enc(format!(
                    "Bpf.ctxLoad: an XDP program's context has no {size}-byte field at {off}"
                )));
            }
        }
        BpfContext::Socket => {
            if !(size == 4 && off <= 68 && off.is_multiple_of(4)) {
                return Err(EncodeError::enc(format!(
                    "Bpf.ctxLoad: a socket filter's context has no {size}-byte field at {off}"
                )));
            }
        }
        BpfContext::Kprobe => {
            if !(size == 8 && off + size <= 168) {
                return Err(EncodeError::enc(format!(
                    "Bpf.ctxLoad: a kprobe's context (pt_regs) has no {size}-byte field at {off}"
                )));
            }
        }
        BpfContext::Tracepoint | BpfContext::None => {}
    }
    Ok(())
}

#[inline]
const fn fits_imm32(v: u64) -> bool {
    (v as i64) == (v as i32 as i64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BpfOp {
    Reg(u8),
    Imm(u64),
    Slot(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BpfPatchKind {
    Jump,
    Call,
}

#[derive(Debug, Clone)]
struct BpfPatch {
    at: usize, // instruction index (8-byte units)
    target: String,
    kind: BpfPatchKind,
}

struct BpfFuncCode {
    code: Vec<u8>,
    labels: HashMap<String, usize>,
    patches: Vec<BpfPatch>,
    maps: Vec<BpfPatch>,
    lines: Vec<LineEntry>,
}

pub struct BpfEncoded {
    pub text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub relocs: Vec<Reloc>,
    pub debug_funcs: Vec<FuncDebug>,
    pub lines: Vec<LineEntry>,
}

/// Trap-propagation summary across all functions of an eBPF module.
struct BpfTraps {
    entry: String,
    raising: HashSet<String>,
}

impl BpfTraps {
    fn compute(funcs: &[Function], entry: &str) -> Self {
        let mut raising = HashSet::new();
        for f in funcs {
            if f.name == entry {
                continue;
            }
            let exits = f.blocks.iter().any(|b| {
                b.term.kind == TermKind::Exit
                    || b.insts.iter().any(|i| {
                        matches!(
                            i.op,
                            Opcode::FrameLoad
                                | Opcode::FrameStore
                                | Opcode::BlockLoad
                                | Opcode::BlockStore
                        ) && !i.a.is_imm()
                    })
            });
            if exits {
                raising.insert(f.name.clone());
            }
        }
        loop {
            let mut changed = false;
            for f in funcs {
                if f.name == entry || raising.contains(&f.name) {
                    continue;
                }
                let calls_raising = f.blocks.iter().any(|b| {
                    b.insts
                        .iter()
                        .any(|i| i.op == Opcode::Call && raising.contains(&i.target))
                });
                if calls_raising {
                    raising.insert(f.name.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self {
            entry: entry.to_owned(),
            raising,
        }
    }

    fn needs_trap_word(&self, func: &Function) -> bool {
        if self.raising.contains(&func.name) {
            return true;
        }
        func.name == self.entry
            && func.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| i.op == Opcode::Call && self.raising.contains(&i.target))
            })
    }

    fn frame_bytes(&self, func: &Function) -> usize {
        bpf_spill_bytes(func) + if self.needs_trap_word(func) { 8 } else { 0 }
    }
}

/// Rayon-parallel RFC 9669 eBPF module encoder.
pub fn encode_module(m: &Module) -> Result<BpfEncoded, EncodeError> {
    if m.functions.is_empty() {
        return Err(EncodeError::enc("bpf: empty module"));
    }
    let rf = reg_file_of(m);
    let order = function_layout_order(m);
    let ordered: Vec<&Function> = order.iter().map(|&i| &m.functions[i]).collect();
    let traps = BpfTraps::compute(&m.functions, &m.entry);

    let encoded_res: Vec<Result<BpfFuncCode, EncodeError>> = ordered
        .par_iter()
        .map(|func| encode_function(func, m.bpf.as_ref(), &traps, rf))
        .collect();

    let mut encoded = Vec::with_capacity(encoded_res.len());
    for r in encoded_res {
        encoded.push(r?);
    }

    let mut indices: HashMap<&str, usize> = HashMap::with_capacity(ordered.len());
    for (i, f) in ordered.iter().enumerate() {
        indices.insert(f.name.as_str(), i);
    }

    let mut out = Vec::new();
    let mut relocs = Vec::new();
    let mut lines = Vec::new();
    let mut debug_funcs = Vec::with_capacity(ordered.len());
    let mut starts = Vec::with_capacity(ordered.len());
    let mut funcs = Vec::with_capacity(ordered.len());

    for (i, ef) in encoded.iter().enumerate() {
        let f = ordered[i];
        let start_bytes = out.len();
        starts.push(start_bytes / 8);
        funcs.push(FuncMap {
            name: f.name.clone(),
            offset: start_bytes,
            size: ef.code.len(),
        });
        debug_funcs.push(FuncDebug {
            name: f.name.clone(),
            source_name: f.src.name.clone(),
            span: f.src.span,
            params: f
                .src
                .params
                .iter()
                .enumerate()
                .map(|(pi, pname)| DebugParam {
                    name: pname.clone(),
                    location: Value::None,
                    class: f.param_class(pi as u64),
                })
                .collect(),
            inlines: f.inlines.clone(),
        });
        for row in &ef.lines {
            lines.push(LineEntry {
                offset: row.offset + start_bytes,
                span: row.span,
                scope: row.scope,
            });
        }
        for p in &ef.maps {
            relocs.push(Reloc {
                offset: start_bytes + 8 * p.at,
                kind: RelocKind::Bpf64,
                symbol: p.target.clone(),
                addend: 0,
            });
        }
        out.extend_from_slice(&ef.code);
    }

    // Patch intra-module calls (BPF_PSEUDO_CALL) and local jumps.
    for (fi, ef) in encoded.iter().enumerate() {
        for p in &ef.patches {
            let at = (starts[fi] + p.at) * 8;
            if p.kind == BpfPatchKind::Call {
                let Some(&target_idx) = indices.get(p.target.as_str()) else {
                    return Err(EncodeError::enc(format!(
                        "bpf: unresolved call {:?}",
                        p.target
                    )));
                };
                let rel = starts[target_idx] as i64 - (starts[fi] + p.at) as i64 - 1;
                out[at + 4..at + 8].copy_from_slice(&(rel as i32).to_le_bytes());
                continue;
            }
            let Some(&local) = ef.labels.get(&p.target) else {
                return Err(EncodeError::enc(format!(
                    "bpf: {}: unresolved branch {:?}",
                    ordered[fi].name, p.target
                )));
            };
            let off = local as i64 - p.at as i64 - 1;
            if !(-32768..=32767).contains(&off) {
                return Err(EncodeError::enc("bpf: branch out of range"));
            }
            out[at + 2..at + 4].copy_from_slice(&(off as i16).to_le_bytes());
        }
    }

    Ok(BpfEncoded {
        text: out,
        funcs,
        relocs,
        debug_funcs,
        lines,
    })
}

fn bpf_helper_scratch(target: &str) -> usize {
    if target == BPF_RUNTIME_LOOKUP || target == BPF_RUNTIME_UPDATE {
        2
    } else if target == BPF_RUNTIME_ADD {
        3
    } else if target == BPF_RUNTIME_DELETE
        || target == BPF_RUNTIME_RINGBUF
        || target.starts_with(BPF_RUNTIME_PACKET)
    {
        1
    } else if let Some(rest) = target.strip_prefix(BPF_RUNTIME_TRACE_PRINT) {
        rest.len() / 2 / 8 + 1
    } else {
        0
    }
}

fn bpf_frame_bytes(func: &Function) -> usize {
    let mut bytes = 0usize;
    for b in &func.blocks {
        for inst in &b.insts {
            if matches!(inst.op, Opcode::FrameLoad | Opcode::FrameStore)
                && let Some(off) = inst.b.as_imm()
            {
                bytes = bytes.max((off as usize).min(512));
            }
        }
    }
    bytes
}

fn bpf_slot_bytes(func: &Function) -> usize {
    let mut top: i64 = -8;
    let mut visit = |v: Value| {
        if let Value::StackSlot(off) = v {
            top = top.max(off as i64);
        }
    };
    for b in &func.blocks {
        for_each_term_use(&b.term, &mut visit);
        for inst in &b.insts {
            visit(inst.dst);
            for_each_use(inst, &mut visit);
        }
    }
    (top + 8) as usize
}

fn bpf_scratch_words(func: &Function) -> usize {
    let mut words = 0usize;
    for b in &func.blocks {
        for inst in &b.insts {
            if inst.op == Opcode::Call {
                words = words.max(bpf_helper_scratch(&inst.target));
            }
        }
    }
    words
}

fn bpf_spill_bytes(func: &Function) -> usize {
    bpf_frame_bytes(func) + bpf_slot_bytes(func) + 8 * bpf_scratch_words(func)
}

struct BpfEncoder<'a> {
    rf: &'a hi_mir::RegFile,
    prog: Option<&'a BPFProgram>,
    traps: &'a BpfTraps,
    entry: bool,
    frame: usize,
    scratch: usize,
    trap: usize,
    code: Vec<u8>,
    labels: HashMap<String, usize>,
    patches: Vec<BpfPatch>,
    maps: Vec<BpfPatch>,
    next_label: String,
    traps_jumps: Vec<usize>,
    raises: Vec<usize>,
}

fn encode_function(
    func: &Function,
    prog: Option<&BPFProgram>,
    traps: &BpfTraps,
    rf: &hi_mir::RegFile,
) -> Result<BpfFuncCode, EncodeError> {
    if func.blocks.is_empty() {
        return Err(EncodeError::enc(format!("bpf: {}: no blocks", func.name)));
    }
    if func.params.len() > BPF_ARG_REGS
        || (traps.raising.contains(&func.name) && func.params.len() == BPF_ARG_REGS)
    {
        return Err(EncodeError::enc(format!(
            "bpf: {}: exceeds max {BPF_ARG_REGS} arguments",
            func.name
        )));
    }
    let fsize = traps.frame_bytes(func);
    if fsize > 512 {
        return Err(EncodeError::enc(format!(
            "bpf: {}: frame of {fsize} bytes exceeds 512-byte eBPF stack",
            func.name
        )));
    }

    let frame = bpf_frame_bytes(func);
    let scratch = frame + bpf_slot_bytes(func);
    let trap = if traps.needs_trap_word(func) {
        bpf_spill_bytes(func) + 8
    } else {
        0
    };
    let mut e = BpfEncoder {
        rf,
        prog,
        traps,
        entry: func.name == traps.entry,
        frame,
        scratch,
        trap,
        code: Vec::new(),
        labels: HashMap::new(),
        patches: Vec::new(),
        maps: Vec::new(),
        next_label: String::new(),
        traps_jumps: Vec::new(),
        raises: Vec::new(),
    };

    if e.trap != 0 {
        if e.entry {
            e.emit(BPF_STDW, R10, 0, -(e.trap as i16), 0);
        } else {
            e.emit(BPF_STXDW, R10, R1 + func.params.len() as u8, -(e.trap as i16), 0);
        }
    }

    let head = param_head(&func.blocks[0]);
    let mut params = Vec::with_capacity(head);
    for inst in &func.blocks[0].insts[..head] {
        let dst = e.value(inst.dst)?;
        let idx = inst.b.as_imm().unwrap_or(0) as usize;
        if idx >= BPF_ARG_REGS {
            return Err(EncodeError::enc(format!("bpf: param index {idx} out of range")));
        }
        params.push((dst, BpfOp::Reg(R1 + idx as u8)));
    }
    e.parallel_move(params, R4)?;

    let mut lines = Vec::new();
    for bi in 0..func.blocks.len() {
        let blk = &func.blocks[bi];
        e.labels.insert(blk.label.clone(), e.pos());
        e.next_label = if bi + 1 < func.blocks.len() {
            func.blocks[bi + 1].label.clone()
        } else {
            String::new()
        };
        let start = if bi == 0 { head } else { 0 };
        for inst in &blk.insts[start..] {
            if inst.pos != 0 && lines.last().is_none_or(|l: &LineEntry| l.span != inst.pos) {
                lines.push(LineEntry {
                    offset: 8 * e.pos(),
                    span: inst.pos,
                    scope: inst.scope,
                });
            }
            e.instruction(inst)
                .map_err(|err| EncodeError::enc(format!("bpf: {}/{}: {err}", func.name, blk.label)))?;
        }
        e.terminator(&blk.term)
            .map_err(|err| EncodeError::enc(format!("bpf: {}/{}: {err}", func.name, blk.label)))?;
    }

    if !e.traps_jumps.is_empty() {
        let trap_list = std::mem::take(&mut e.traps_jumps);
        for at in trap_list {
            e.patch_jump(at);
        }
        e.mov_imm(R0, TRAP_EXIT_CODE);
        e.end_program()?;
    }
    if !e.raises.is_empty() {
        let raise_list = std::mem::take(&mut e.raises);
        for at in raise_list {
            e.patch_jump(at);
        }
        e.emit(BPF_EXIT, 0, 0, 0, 0);
    }

    Ok(BpfFuncCode {
        code: e.code,
        labels: e.labels,
        patches: e.patches,
        maps: e.maps,
        lines,
    })
}

impl BpfEncoder<'_> {
    #[inline]
    fn pos(&self) -> usize {
        self.code.len() / 8
    }

    fn emit(&mut self, op: u8, dst: u8, src: u8, off: i16, imm: i32) {
        let mut insn = [0u8; 8];
        insn[0] = op;
        insn[1] = ((src & 0xf) << 4) | (dst & 0xf);
        insn[2..4].copy_from_slice(&off.to_le_bytes());
        insn[4..8].copy_from_slice(&imm.to_le_bytes());
        self.code.extend_from_slice(&insn);
    }

    fn value(&self, v: Value) -> Result<BpfOp, EncodeError> {
        match v {
            Value::VReg(id) => {
                if id >= 64 || (self.rf.avail & (1u64 << id)) == 0 {
                    return Err(EncodeError::enc(format!("r{id} not allocatable in eBPF")));
                }
                Ok(BpfOp::Reg(id as u8))
            }
            Value::Imm(imm) => Ok(BpfOp::Imm(imm)),
            Value::StackSlot(off) => {
                let s = off as usize;
                if !s.is_multiple_of(8) || s > BPF_MAX_SLOT {
                    return Err(EncodeError::enc(format!("invalid eBPF stack slot {s}")));
                }
                Ok(BpfOp::Slot(s))
            }
            Value::None => Err(EncodeError::enc("missing eBPF operand")),
        }
    }

    fn mov(&mut self, dst: u8, src: u8) {
        if dst != src {
            self.emit(BPF_MOV | BPF_X, dst, src, 0, 0);
        }
    }

    fn mov_imm(&mut self, dst: u8, value: u64) {
        if fits_imm32(value) {
            self.emit(BPF_MOV | BPF_K, dst, 0, 0, value as i32);
            return;
        }
        self.emit(BPF_LDDW, dst, 0, 0, (value as u32) as i32);
        self.emit(0, 0, 0, 0, ((value >> 32) as u32) as i32);
    }

    fn load_slot(&mut self, dst: u8, slot: usize) {
        self.emit(BPF_LDXDW, dst, R10, -8 - self.frame as i16 - slot as i16, 0);
    }

    fn store_slot(&mut self, src: u8, slot: usize) {
        self.emit(BPF_STXDW, R10, src, -8 - self.frame as i16 - slot as i16, 0);
    }

    fn load_into_reg(&mut self, op: BpfOp, scratch: u8) -> u8 {
        match op {
            BpfOp::Reg(r) => r,
            BpfOp::Imm(v) => {
                self.mov_imm(scratch, v);
                scratch
            }
            BpfOp::Slot(s) => {
                self.load_slot(scratch, s);
                scratch
            }
        }
    }

    fn copy(&mut self, dst: BpfOp, src: BpfOp) -> Result<(), EncodeError> {
        match dst {
            BpfOp::Reg(dr) => {
                match src {
                    BpfOp::Imm(v) => self.mov_imm(dr, v),
                    BpfOp::Slot(s) => self.load_slot(dr, s),
                    BpfOp::Reg(sr) => self.mov(dr, sr),
                }
                Ok(())
            }
            BpfOp::Slot(ds) => {
                if src == BpfOp::Slot(ds) {
                    return Ok(());
                }
                let r = self.load_into_reg(src, R4);
                self.store_slot(r, ds);
                Ok(())
            }
            BpfOp::Imm(_) => Err(EncodeError::enc("invalid eBPF copy destination")),
        }
    }

    fn parallel_move(&mut self, moves: Vec<(BpfOp, BpfOp)>, temp: u8) -> Result<(), EncodeError> {
        let mut pending: Vec<(BpfOp, BpfOp)> = moves.into_iter().filter(|&(d, s)| d != s).collect();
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
                let d = pending[0].0;
                if let BpfOp::Reg(dr) = d {
                    self.mov(temp, dr);
                    for (_, s) in &mut pending {
                        if *s == d {
                            *s = BpfOp::Reg(temp);
                        }
                    }
                } else {
                    return Err(EncodeError::enc("non-register parallel move cycle in eBPF"));
                }
            }
        }
        Ok(())
    }

    fn patch_jump(&mut self, at: usize) {
        let off = (self.pos() - at - 1) as i16;
        self.code[at * 8 + 2..at * 8 + 4].copy_from_slice(&off.to_le_bytes());
    }

    fn forward(&mut self, op: u8, dst: u8, src: u8, imm: i32) -> usize {
        let at = self.pos();
        self.emit(op, dst, src, 0, imm);
        at
    }

    fn end_program(&mut self) -> Result<(), EncodeError> {
        if self.entry {
            self.emit(BPF_EXIT, 0, 0, 0, 0);
            return Ok(());
        }
        if self.trap == 0 {
            return Err(EncodeError::enc("subprogram exits without trap word"));
        }
        self.emit(BPF_LDXDW, R5, R10, -(self.trap as i16), 0);
        self.emit(BPF_STDW, R5, 0, 0, 1);
        self.emit(BPF_EXIT, 0, 0, 0, 0);
        Ok(())
    }

    fn alu(&mut self, op: Opcode, dst: BpfOp, a: BpfOp, b: BpfOp) -> Result<(), EncodeError> {
        let base = match op {
            Opcode::Add => BPF_ADD,
            Opcode::Sub => BPF_SUB,
            Opcode::Mul => BPF_MUL,
            Opcode::Div => BPF_DIV,
            Opcode::Mod => BPF_MOD,
            Opcode::Or => BPF_OR,
            Opcode::And => BPF_AND,
            Opcode::Shl => BPF_LSH,
            Opcode::Sar => BPF_ARSH,
            Opcode::Xor => BPF_XOR,
            other => return Err(EncodeError::enc(format!("unsupported eBPF ALU op {other}"))),
        };
        let off: i16 = if matches!(op, Opcode::Div | Opcode::Mod) {
            1
        } else {
            0
        };
        let work = if let BpfOp::Reg(dr) = dst {
            let b_aliases = b == BpfOp::Reg(dr);
            let a_is_dst = a == BpfOp::Reg(dr);
            if !b_aliases || a_is_dst { dr } else { R5 }
        } else {
            R5
        };
        self.copy(BpfOp::Reg(work), a)?;
        match b {
            BpfOp::Imm(v) if matches!(op, Opcode::Shl | Opcode::Sar) => {
                self.emit(base | BPF_K, work, 0, off, (v & 63) as i32);
            }
            BpfOp::Imm(v) if fits_imm32(v) => {
                self.emit(base | BPF_K, work, 0, off, v as i32);
            }
            _ => {
                let r = self.load_into_reg(b, R4);
                self.emit(base | BPF_X, work, r, off, 0);
            }
        }
        if work == R5 {
            self.copy(dst, BpfOp::Reg(R5))?;
        }
        Ok(())
    }

    fn cmp_jump(&mut self, mut c: Cond, mut a: BpfOp, mut b: BpfOp, off: i16) -> Result<usize, EncodeError> {
        if matches!(c, Cond::TestZ | Cond::TestNZ) {
            let left = self.load_into_reg(a, R4);
            self.mov(R4, left);
            match b {
                BpfOp::Imm(v) if fits_imm32(v) => {
                    self.emit(BPF_AND | BPF_K, R4, 0, 0, v as i32);
                }
                _ => {
                    let right = self.load_into_reg(b, R5);
                    self.emit(BPF_AND | BPF_X, R4, right, 0, 0);
                }
            }
            let op = if c == Cond::TestZ { BPF_JEQ } else { BPF_JNE };
            let at = self.pos();
            self.emit(op | BPF_K, R4, 0, off, 0);
            return Ok(at);
        }
        if matches!(a, BpfOp::Imm(_)) {
            std::mem::swap(&mut a, &mut b);
            c = c.swapped();
        }
        let op = match c {
            Cond::Eq => BPF_JEQ,
            Cond::Ne => BPF_JNE,
            Cond::Lt => BPF_JSLT,
            Cond::Le => BPF_JSLE,
            Cond::Gt => BPF_JSGT,
            Cond::Ge => BPF_JSGE,
            other => return Err(EncodeError::enc(format!("unsupported eBPF cond {other}"))),
        };
        let left = self.load_into_reg(a, R4);
        if let BpfOp::Imm(v) = b
            && fits_imm32(v)
        {
            let at = self.pos();
            self.emit(op | BPF_K, left, 0, off, v as i32);
            return Ok(at);
        }
        let right = self.load_into_reg(b, R5);
        let at = self.pos();
        self.emit(op | BPF_X, left, right, off, 0);
        Ok(at)
    }

    fn setcc(&mut self, c: Cond, dst: BpfOp, a: BpfOp, b: BpfOp) -> Result<(), EncodeError> {
        if let (BpfOp::Imm(av), BpfOp::Imm(bv)) = (a, b) {
            return self.copy(dst, BpfOp::Imm(u64::from(c.holds(av, bv))));
        }
        self.cmp_jump(c, a, b, 2)?;
        let out = match dst {
            BpfOp::Reg(r) => r,
            _ => R4,
        };
        self.mov_imm(out, 0);
        self.emit(BPF_JA, 0, 0, 1, 0);
        self.mov_imm(out, 1);
        self.copy(dst, BpfOp::Reg(out))
    }

    fn select_value(
        &mut self,
        mut c: Cond,
        dst: BpfOp,
        a: BpfOp,
        b: BpfOp,
        mut on_true: BpfOp,
        mut on_false: BpfOp,
    ) -> Result<(), EncodeError> {
        if let (BpfOp::Imm(av), BpfOp::Imm(bv)) = (a, b) {
            return self.copy(dst, if c.holds(av, bv) { on_true } else { on_false });
        }
        let out = match dst {
            BpfOp::Reg(_) => dst,
            _ => BpfOp::Reg(R4),
        };
        if on_false == out && on_true != out {
            c = c
                .inverse()
                .ok_or_else(|| EncodeError::enc("condition has no inverse"))?;
            std::mem::swap(&mut on_true, &mut on_false);
        }
        let mut taken = self.cmp_jump(c, a, b, 0)?;
        self.copy(out, on_false)?;
        if on_true != out {
            let skip = self.pos();
            self.emit(BPF_JA, 0, 0, 0, 0);
            self.patch_jump(taken);
            self.copy(out, on_true)?;
            taken = skip;
        }
        self.patch_jump(taken);
        self.copy(dst, out)
    }

    fn instruction(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        match inst.op {
            Opcode::Call => return self.call(inst),
            Opcode::Phi => return Err(EncodeError::enc("phi reached eBPF encoder")),
            Opcode::Prefetch => return Ok(()),
            Opcode::FrameLoad | Opcode::FrameStore | Opcode::BlockLoad | Opcode::BlockStore => {
                return self.frame_access(inst);
            }
            Opcode::FrameAddr => return self.frame_addr(inst),
            Opcode::Load | Opcode::Store | Opcode::LoadByte | Opcode::StoreByte => {
                return self.word_access(inst);
            }
            Opcode::Argv => {
                let dst = self.value(inst.dst)?;
                return self.copy(dst, BpfOp::Reg(R1));
            }
            Opcode::LoadParam => {
                let dst = self.value(inst.dst)?;
                let idx = inst.b.as_imm().unwrap_or(0) as usize;
                if idx >= BPF_ARG_REGS {
                    return Err(EncodeError::enc(format!("bpf: param index {idx} out of range")));
                }
                return self.copy(dst, BpfOp::Reg(R1 + idx as u8));
            }
            Opcode::Fence => return Ok(()),
            Opcode::DataAddr => {
                return Err(EncodeError::enc("eBPF has no constant pool (.rodata)"));
            }
            Opcode::FuncAddr => {
                return Err(EncodeError::enc("eBPF has no function pointers"));
            }
            Opcode::Alloc | Opcode::RegionEnter | Opcode::RegionExit => {
                return Err(EncodeError::enc("eBPF has no heap allocation"));
            }
            Opcode::Spawn | Opcode::Join => {
                return Err(EncodeError::enc("eBPF has no threads"));
            }
            Opcode::Atomic => {
                return Err(EncodeError::enc("eBPF has no shared-memory atomics"));
            }
            Opcode::Sys => {
                return Err(EncodeError::enc("eBPF has no OS syscalls"));
            }
            _ => {}
        }
        if is_float_op(inst.op) {
            return Err(EncodeError::enc("eBPF has no floating point"));
        }
        let dst = self.value(inst.dst).map_err(|e| {
            EncodeError::enc(format!("{e} (op={} dst={:?} a={:?} b={:?})", inst.op, inst.dst, inst.a, inst.b))
        })?;
        let a = self.value(inst.a).map_err(|e| {
            EncodeError::enc(format!("{e} (op={} dst={:?} a={:?} b={:?})", inst.op, inst.dst, inst.a, inst.b))
        })?;
        if inst.op == Opcode::Mov {
            return self.copy(dst, a);
        }
        if inst.op == Opcode::AndNot {
            let b = self.value(inst.b).map_err(|e| {
            EncodeError::enc(format!("{e} (op={} dst={:?} a={:?} b={:?})", inst.op, inst.dst, inst.a, inst.b))
        })?;
            let br = self.load_into_reg(b, R5);
            if br != R5 {
                self.mov(R5, br);
            }
            self.emit(BPF_XOR | BPF_K, R5, 0, 0, -1);
            return self.alu(Opcode::And, dst, a, BpfOp::Reg(R5));
        }
        if inst.op == Opcode::Select {
            let (c, b) = if inst.cmp == Cond::NZ {
                (Cond::Ne, BpfOp::Imm(0))
            } else {
                (inst.cmp, self.value(inst.b)?)
            };
            let on_true = self.value(inst.c)?;
            let on_false = self.value(inst.d)?;
            return self.select_value(c, dst, a, b, on_true, on_false);
        }
        let b = self.value(inst.b).map_err(|e| {
            EncodeError::enc(format!("{e} (op={} dst={:?} a={:?} b={:?})", inst.op, inst.dst, inst.a, inst.b))
        })?;
        if let Some(c) = Cond::of_set_op(inst.op) {
            return self.setcc(c, dst, a, b);
        }
        self.alu(inst.op, dst, a, b)
    }

    fn frame_access(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let store = matches!(inst.op, Opcode::FrameStore | Opcode::BlockStore);
        let frame = matches!(inst.op, Opcode::FrameLoad | Opcode::FrameStore);
        let words_v = if store { inst.d } else { inst.c };
        let Some(words) = words_v.as_imm() else {
            return Err(EncodeError::enc("frame access without constant size"));
        };
        if words == 0 || words > BPF_FRAME_WORDS {
            return Err(EncodeError::enc("frame block size out of range"));
        }
        let (base, mut disp) = if frame {
            let off = inst.b.as_imm().unwrap_or(0);
            (BpfOp::Reg(R10), -(off as i32))
        } else {
            (self.value(inst.b)?, 0)
        };
        let index = self.value(inst.a)?;
        let mut value = if store {
            Some(self.value(inst.c)?)
        } else {
            None
        };
        let reg = if frame
            && let BpfOp::Imm(idx) = index
        {
            disp += 8 * idx as i32;
            if let Some(v) = value
                && (matches!(v, BpfOp::Slot(_)) || matches!(v, BpfOp::Imm(i) if !fits_imm32(i)))
            {
                let r = self.load_into_reg(v, R5);
                value = Some(BpfOp::Reg(r));
            }
            R10
        } else {
            let idx_r = self.load_into_reg(index, R4);
            self.mov(R4, idx_r);
            self.traps_jumps.push(self.pos());
            self.emit(BPF_JGT | BPF_K, R4, 0, 0, (words - 1) as i32);
            self.emit(BPF_LSH | BPF_K, R4, 0, 0, 3);
            let br = self.load_into_reg(base, R5);
            self.emit(BPF_ADD | BPF_X, R4, br, 0, 0);
            if let Some(v) = value
                && (matches!(v, BpfOp::Slot(_)) || matches!(v, BpfOp::Imm(i) if !fits_imm32(i)))
            {
                let r = self.load_into_reg(v, R5);
                value = Some(BpfOp::Reg(r));
            }
            R4
        };
        self.access(inst, reg, disp, value)
    }

    fn access(
        &mut self,
        inst: &Inst,
        reg: u8,
        disp: i32,
        value: Option<BpfOp>,
    ) -> Result<(), EncodeError> {
        if disp != (disp as i16) as i32 {
            return Err(EncodeError::enc(format!("eBPF offset {disp} out of range")));
        }
        if matches!(
            inst.op,
            Opcode::Store | Opcode::FrameStore | Opcode::BlockStore
        ) {
            match value.unwrap() {
                BpfOp::Imm(v) => self.emit(BPF_STDW, reg, 0, disp as i16, v as i32),
                BpfOp::Reg(r) => self.emit(BPF_STXDW, reg, r, disp as i16, 0),
                BpfOp::Slot(_) => unreachable!(),
            }
            return Ok(());
        }
        let dst = self.value(inst.dst)?;
        let to = match dst {
            BpfOp::Reg(r) => r,
            _ => R5,
        };
        self.emit(BPF_LDXDW, to, reg, disp as i16, 0);
        self.copy(dst, BpfOp::Reg(to))
    }

    fn word_access(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let is_byte = matches!(inst.op, Opcode::LoadByte | Opcode::StoreByte);
        let is_store = matches!(inst.op, Opcode::Store | Opcode::StoreByte);
        let base = self.value(inst.a)?;
        let value = if is_store {
            let mut v = self.value(inst.c)?;
            if matches!(v, BpfOp::Slot(_)) || matches!(v, BpfOp::Imm(i) if !fits_imm32(i)) {
                let r = self.load_into_reg(v, R5);
                v = BpfOp::Reg(r);
            }
            Some(v)
        } else {
            None
        };
        if let Some(idx) = inst.b.as_imm() {
            let disp = if is_byte {
                idx as i64 as i32
            } else {
                (8 * (idx as i64)) as i32
            };
            let br = self.load_into_reg(base, R4);
            if is_byte {
                return self.byte_access(is_store, inst.dst, br, disp, value);
            }
            return self.access(inst, br, disp, value);
        }
        let idx = self.value(inst.b)?;
        let ir = self.load_into_reg(idx, R4);
        self.mov(R4, ir);
        if !is_byte {
            self.emit(BPF_LSH | BPF_K, R4, 0, 0, 3);
        }
        let br = self.load_into_reg(base, R5);
        self.emit(BPF_ADD | BPF_X, R4, br, 0, 0);
        if is_store {
            let v = self.value(inst.c)?;
            let vr = match v {
                BpfOp::Imm(i) if fits_imm32(i) => BpfOp::Imm(i),
                other => BpfOp::Reg(self.load_into_reg(other, R5)),
            };
            if is_byte {
                return self.byte_access(true, inst.dst, R4, 0, Some(vr));
            }
            return self.access(inst, R4, 0, Some(vr));
        }
        if is_byte {
            self.byte_access(false, inst.dst, R4, 0, None)
        } else {
            self.access(inst, R4, 0, None)
        }
    }

    fn byte_access(
        &mut self,
        is_store: bool,
        dst_val: Value,
        reg: u8,
        disp: i32,
        value: Option<BpfOp>,
    ) -> Result<(), EncodeError> {
        if disp != (disp as i16) as i32 {
            return Err(EncodeError::enc(format!("eBPF byte offset {disp} out of range")));
        }
        if is_store {
            match value.unwrap() {
                BpfOp::Imm(v) => self.emit(BPF_STB, reg, 0, disp as i16, v as i32),
                BpfOp::Reg(r) => self.emit(BPF_STXB, reg, r, disp as i16, 0),
                BpfOp::Slot(_) => unreachable!(),
            }
            return Ok(());
        }
        let dst = self.value(dst_val)?;
        let to = match dst {
            BpfOp::Reg(r) => r,
            _ => R5,
        };
        self.emit(BPF_LDXB, to, reg, disp as i16, 0);
        self.copy(dst, BpfOp::Reg(to))
    }

    fn frame_addr(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let off = inst.b.as_imm().unwrap_or(0);
        let dst = self.value(inst.dst)?;
        let reg = match dst {
            BpfOp::Reg(r) => r,
            _ => R4,
        };
        self.emit(BPF_MOV | BPF_X, reg, R10, 0, 0);
        self.emit(BPF_ADD | BPF_K, reg, 0, 0, -(off as i32));
        self.copy(dst, BpfOp::Reg(reg))
    }

    fn call(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        if inst.target.starts_with(BPF_RUNTIME_PREFIX) {
            return self.helper(inst);
        }
        let raising = self.traps.raising.contains(&inst.target);
        if inst.args.len() > BPF_ARG_REGS || (raising && inst.args.len() == BPF_ARG_REGS) {
            return Err(EncodeError::enc("eBPF call exceeds 5 argument registers"));
        }
        let mut moves = Vec::with_capacity(inst.args.len());
        for (i, &arg) in inst.args.iter().enumerate() {
            moves.push((BpfOp::Reg(R1 + i as u8), self.value(arg)?));
        }
        self.parallel_move(moves, R0)?;
        if raising {
            let reg = R1 + inst.args.len() as u8;
            if self.entry {
                self.emit(BPF_MOV | BPF_X, reg, R10, 0, 0);
                self.emit(BPF_ADD | BPF_K, reg, 0, 0, -(self.trap as i32));
            } else {
                self.emit(BPF_LDXDW, reg, R10, -(self.trap as i16), 0);
            }
        }
        self.patches.push(BpfPatch {
            at: self.pos(),
            target: inst.target.clone(),
            kind: BpfPatchKind::Call,
        });
        self.emit(BPF_CALL, 0, BPF_PSEUDO_CALL, 0, 0);
        if raising {
            self.emit(BPF_LDXDW, R5, R10, -(self.trap as i16), 0);
            if !self.entry {
                self.emit(BPF_LDXDW, R5, R5, 0, 0);
            }
            self.raises.push(self.pos());
            self.emit(BPF_JNE | BPF_K, R5, 0, 0, 0);
        }
        if !inst.dst.is_none() {
            let dst = self.value(inst.dst)?;
            self.copy(dst, BpfOp::Reg(R0))?;
        }
        Ok(())
    }

    // --- eBPF Helpers ---

    fn scratch_off(&self, i: usize) -> i16 {
        -8 - self.scratch as i16 - (8 * i) as i16
    }

    fn stage(&mut self, op: BpfOp, i: usize) {
        let r = self.load_into_reg(op, R5);
        self.emit(BPF_STXDW, R10, r, self.scratch_off(i), 0);
    }

    fn unstage(&mut self, reg: u8, i: usize) {
        self.emit(BPF_LDXDW, reg, R10, self.scratch_off(i), 0);
    }

    fn scratch_addr(&mut self, reg: u8, i: usize) {
        self.mov(reg, R10);
        self.emit(BPF_ADD, reg, 0, 0, self.scratch_off(i) as i32);
    }

    fn helper(&mut self, inst: &Inst) -> Result<(), EncodeError> {
        let ops: Vec<BpfOp> = inst
            .args
            .iter()
            .map(|&a| self.value(a))
            .collect::<Result<_, _>>()?;
        let t = inst.target.as_str();
        let arity = |n: usize| -> Result<(), EncodeError> {
            if ops.len() != n {
                return Err(EncodeError::enc(format!(
                    "{t} takes {n} arguments, not {}",
                    ops.len()
                )));
            }
            Ok(())
        };
        let result = if let Some(mname) = t.strip_prefix(BPF_RUNTIME_MAP) {
            arity(0)?;
            let sym = self
                .prog
                .and_then(|p| p.maps.iter().find(|m| m.name == mname))
                .map(|m| bpf_symbol(&m.name))
                .ok_or_else(|| EncodeError::enc(format!("{mname} is not a map of the program")))?;
            self.maps.push(BpfPatch {
                at: self.pos(),
                target: sym,
                kind: BpfPatchKind::Call,
            });
            self.emit(BPF_LDDW, R4, BPF_PSEUDO_MAP_FD, 0, 0);
            self.emit(0, 0, 0, 0, 0);
            R4
        } else if t == BPF_RUNTIME_LOOKUP {
            arity(3)?;
            self.stage(ops[2], 1);
            self.stage(ops[1], 0);
            self.copy(BpfOp::Reg(R1), ops[0])?;
            self.scratch_addr(R2, 0);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_MAP_LOOKUP);
            let miss = self.forward(BPF_JEQ, R0, 0, 0);
            self.emit(BPF_LDXDW, R0, R0, 0, 0);
            let done = self.forward(BPF_JA, 0, 0, 0);
            self.patch_jump(miss);
            self.unstage(R0, 1);
            self.patch_jump(done);
            R0
        } else if t == BPF_RUNTIME_UPDATE {
            arity(4)?;
            self.stage(ops[1], 0);
            self.stage(ops[2], 1);
            self.copy(BpfOp::Reg(R4), ops[3])?;
            self.copy(BpfOp::Reg(R1), ops[0])?;
            self.scratch_addr(R2, 0);
            self.scratch_addr(R3, 1);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_MAP_UPDATE);
            R0
        } else if t == BPF_RUNTIME_DELETE {
            arity(2)?;
            self.stage(ops[1], 0);
            self.copy(BpfOp::Reg(R1), ops[0])?;
            self.scratch_addr(R2, 0);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_MAP_DELETE);
            R0
        } else if t == BPF_RUNTIME_ADD {
            arity(3)?;
            self.map_add(&ops);
            R0
        } else if t == BPF_RUNTIME_RINGBUF {
            arity(3)?;
            self.stage(ops[1], 0);
            self.copy(BpfOp::Reg(R4), ops[2])?;
            self.copy(BpfOp::Reg(R1), ops[0])?;
            self.scratch_addr(R2, 0);
            self.mov_imm(R3, 8);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_RINGBUF_OUTPUT);
            R0
        } else if matches!(
            t,
            BPF_RUNTIME_KTIME | BPF_RUNTIME_CPU | BPF_RUNTIME_PID_TGID | BPF_RUNTIME_PRANDOM
        ) {
            arity(0)?;
            let id = match t {
                BPF_RUNTIME_KTIME => HELPER_KTIME_GET_NS,
                BPF_RUNTIME_CPU => HELPER_SMP_PROCESSOR,
                BPF_RUNTIME_PID_TGID => HELPER_PID_TGID,
                _ => HELPER_PRANDOM_U32,
            };
            self.emit(BPF_CALL, 0, 0, 0, id);
            R0
        } else if t == BPF_RUNTIME_REDIRECT {
            arity(2)?;
            self.parallel_move(
                vec![(BpfOp::Reg(R1), ops[0]), (BpfOp::Reg(R2), ops[1])],
                R0,
            )?;
            self.emit(BPF_CALL, 0, 0, 0, HELPER_REDIRECT);
            R0
        } else if let Some(hex_fmt) = t.strip_prefix(BPF_RUNTIME_TRACE_PRINT) {
            arity(3)?;
            let mut text = hex::decode(hex_fmt)
                .map_err(|_| EncodeError::enc(format!("bad trace_printk format {t:?}")))?;
            text.push(0);
            let words = text.len().div_ceil(8);
            text.resize(words * 8, 0);
            for j in 0..words {
                let w = u64::from_le_bytes(text[8 * j..8 * j + 8].try_into().unwrap());
                self.mov_imm(R5, w);
                self.emit(BPF_STXDW, R10, R5, self.scratch_off(words - 1 - j), 0);
            }
            self.parallel_move(
                vec![
                    (BpfOp::Reg(R3), ops[0]),
                    (BpfOp::Reg(R4), ops[1]),
                    (BpfOp::Reg(R5), ops[2]),
                ],
                R0,
            )?;
            self.scratch_addr(R1, words - 1);
            self.mov_imm(R2, (hex_fmt.len() / 2 + 1) as u64);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_TRACE_PRINTK);
            R0
        } else if let Some(spec) = t.strip_prefix(BPF_RUNTIME_CTX_LOAD) {
            arity(1)?;
            let (off_s, sz_s) = spec
                .split_once('$')
                .ok_or_else(|| EncodeError::enc(format!("bad ctxLoad {t:?}")))?;
            let off: u64 = off_s
                .parse()
                .map_err(|_| EncodeError::enc(format!("bad ctxLoad offset {t:?}")))?;
            let sz: u64 = sz_s
                .parse()
                .map_err(|_| EncodeError::enc(format!("bad ctxLoad size {t:?}")))?;
            let ctx_kind = self
                .prog
                .map(|p| bpf_context_of(&p.section))
                .unwrap_or(BpfContext::None);
            check_ctx_access(ctx_kind, off, sz)?;
            let op = match sz {
                1 => BPF_LDXB,
                2 => BPF_LDXH,
                4 => BPF_LDXW,
                8 => BPF_LDXDW,
                _ => return Err(EncodeError::enc(format!("bad ctxLoad size {sz}"))),
            };
            let base = self.load_into_reg(ops[0], R4);
            self.emit(op, R4, base, off as i16, 0);
            R4
        } else if let Some(sz_s) = t.strip_prefix(BPF_RUNTIME_PACKET) {
            arity(2)?;
            let sz: u64 = sz_s
                .parse()
                .map_err(|_| EncodeError::enc(format!("bad packetLoad {t:?}")))?;
            self.packet_load(ops[0], ops[1], sz)?;
            R4
        } else {
            return Err(EncodeError::enc(format!("unknown eBPF helper {t:?}")));
        };

        if !inst.dst.is_none() {
            let dst = self.value(inst.dst)?;
            self.copy(dst, BpfOp::Reg(result))?;
        }
        Ok(())
    }

    /// Atomically adds `ops[2]` to `map[ops[1]]`, inserting with `BPF_NOEXIST`
    /// when absent and retrying lookup+atomic_add on `-EEXIST` (`-17`), with
    /// `-ENOENT` (`-2`) fallback if deleted between update and retry.
    fn map_add(&mut self, ops: &[BpfOp]) {
        const ERR_EXIST: i32 = -17;
        self.stage(ops[1], 0);
        self.stage(ops[2], 1);
        self.stage(ops[0], 2);

        let lookup_and_add = |e: &mut Self| -> (usize, usize) {
            e.unstage(R1, 2);
            e.scratch_addr(R2, 0);
            e.emit(BPF_CALL, 0, 0, 0, HELPER_MAP_LOOKUP);
            let miss = e.forward(BPF_JEQ, R0, 0, 0);
            e.unstage(R1, 1);
            e.emit(BPF_ATOMIC_ADD_DW, R0, R1, 0, 0);
            e.mov_imm(R0, 0);
            let done = e.forward(BPF_JA, 0, 0, 0);
            (miss, done)
        };

        let (miss1, done1) = lookup_and_add(self);
        self.patch_jump(miss1);
        self.unstage(R1, 2);
        self.scratch_addr(R2, 0);
        self.scratch_addr(R3, 1);
        self.mov_imm(R4, 1); // BPF_NOEXIST
        self.emit(BPF_CALL, 0, 0, 0, HELPER_MAP_UPDATE);
        let done2 = self.forward(BPF_JNE, R0, 0, ERR_EXIST);

        let (miss2, done3) = lookup_and_add(self);
        self.patch_jump(miss2);
        self.mov_imm(R0, !1u64); // -ENOENT (-2)
        self.patch_jump(done1);
        self.patch_jump(done2);
        self.patch_jump(done3);
    }

    /// Loads `size` (1, 2, or 4) big-endian bytes at packet offset `off` from
    /// context `ctx` into `R4` (or `-1` if out of bounds / `off > 0xffff`).
    /// Dispatches by `prog.section` (`Xdp` direct `xdp_md` access vs `Socket`
    /// `bpf_skb_load_bytes` helper 26; rejects `Kprobe`/`Tracepoint`).
    fn packet_load(&mut self, ctx: BpfOp, off: BpfOp, size: u64) -> Result<(), EncodeError> {
        let load_op = match size {
            1 => BPF_LDXB,
            2 => BPF_LDXH,
            4 => BPF_LDXW,
            _ => return Err(EncodeError::enc(format!("bad packetLoad size {size}"))),
        };
        let ctx_kind = self
            .prog
            .map(|p| bpf_context_of(&p.section))
            .unwrap_or(BpfContext::None);
        if !matches!(ctx_kind, BpfContext::Xdp | BpfContext::Socket) {
            return Err(EncodeError::enc(
                "Bpf.packetLoad needs an XDP program or a socket filter",
            ));
        }
        const MAX_OFF: u64 = 0xffff;
        if let BpfOp::Imm(imm) = off
            && imm > MAX_OFF
        {
            self.mov_imm(R4, u64::MAX);
            return Ok(());
        }
        let mut misses = Vec::new();
        let mut off_r = R5;
        if !matches!(off, BpfOp::Imm(_)) {
            off_r = if off == BpfOp::Reg(R4) {
                self.mov(R5, R4);
                R5
            } else {
                self.load_into_reg(off, R5)
            };
            misses.push(self.forward(BPF_JGT, off_r, 0, MAX_OFF as i32));
        }
        if ctx_kind == BpfContext::Xdp {
            self.copy(BpfOp::Reg(R4), ctx)?;
            self.emit(BPF_LDXW, R4, R4, 0, 0);
            if let BpfOp::Imm(imm) = off {
                self.emit(BPF_ADD, R4, 0, 0, imm as i32);
            } else {
                self.emit(BPF_ADD | BPF_X, R4, off_r, 0, 0);
            }
            self.emit(BPF_ADD, R4, 0, 0, size as i32);
            self.copy(BpfOp::Reg(R5), ctx)?;
            self.emit(BPF_LDXW, R5, R5, 4, 0);
            misses.push(self.forward(BPF_JGT | BPF_X, R4, R5, 0));
            self.emit(load_op, R4, R4, -(size as i16), 0);
        } else {
            // Socket filter: bpf_skb_load_bytes(skb, off, scratch, size)
            self.parallel_move(vec![(BpfOp::Reg(R1), ctx), (BpfOp::Reg(R2), off)], R0)?;
            self.scratch_addr(R3, 0);
            self.mov_imm(R4, size);
            self.emit(BPF_CALL, 0, 0, 0, HELPER_SKB_LOAD_BYTES);
            misses.push(self.forward(BPF_JSLT, R0, 0, 0));
            self.emit(load_op, R4, R10, self.scratch_off(0), 0);
        }
        if size > 1 {
            self.emit(BPF_TO_BE, R4, 0, 0, (8 * size) as i32);
        }
        let done = self.forward(BPF_JA, 0, 0, 0);
        for at in misses {
            self.patch_jump(at);
        }
        self.mov_imm(R4, u64::MAX);
        self.patch_jump(done);
        Ok(())
    }

    // --- Terminators ---

    fn branch_to(&mut self, target: &str) {
        if target != self.next_label {
            self.patches.push(BpfPatch {
                at: self.pos(),
                target: target.to_owned(),
                kind: BpfPatchKind::Jump,
            });
            self.emit(BPF_JA, 0, 0, 0, 0);
        }
    }

    fn cond_branch(&mut self, c: Cond, a: BpfOp, b: BpfOp, target: &str) -> Result<(), EncodeError> {
        let at = self.cmp_jump(c, a, b, 0)?;
        self.patches.push(BpfPatch {
            at,
            target: target.to_owned(),
            kind: BpfPatchKind::Jump,
        });
        Ok(())
    }

    fn terminator(&mut self, term: &Term) -> Result<(), EncodeError> {
        match term.kind {
            TermKind::Branch => {
                self.branch_to(&term.then_label);
                Ok(())
            }
            TermKind::If => {
                let a = self.value(term.a)?;
                let (c, b) = if term.cmp == Cond::NZ {
                    (Cond::Ne, BpfOp::Imm(0))
                } else {
                    (term.cmp, self.value(term.b)?)
                };
                if let (BpfOp::Imm(av), BpfOp::Imm(bv)) = (a, b) {
                    let target = if c.holds(av, bv) {
                        &term.then_label
                    } else {
                        &term.else_label
                    };
                    self.branch_to(target);
                    return Ok(());
                }
                if term.then_label == term.else_label {
                    self.branch_to(&term.then_label);
                    return Ok(());
                }
                if self.next_label == term.then_label {
                    let inv = c
                        .inverse()
                        .ok_or_else(|| EncodeError::enc("condition has no inverse"))?;
                    return self.cond_branch(inv, a, b, &term.else_label);
                }
                if self.next_label == term.else_label {
                    return self.cond_branch(c, a, b, &term.then_label);
                }
                self.cond_branch(c, a, b, &term.then_label)?;
                self.patches.push(BpfPatch {
                    at: self.pos(),
                    target: term.else_label.clone(),
                    kind: BpfPatchKind::Jump,
                });
                self.emit(BPF_JA, 0, 0, 0, 0);
                Ok(())
            }
            TermKind::Return | TermKind::Exit => {
                let v = self.value(term.value)?;
                self.copy(BpfOp::Reg(R0), v)?;
                if term.kind == TermKind::Exit {
                    self.end_program()
                } else {
                    self.emit(BPF_EXIT, 0, 0, 0, 0);
                    Ok(())
                }
            }
        }
    }
}
