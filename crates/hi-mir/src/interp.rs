//! Fast precompiled MIR/LIR interpreter (`interpret`, `interpret_with_hook`).
//!
//! Features:
//! - Flat precompiled `ICode` with dense block/function/register indices (zero string lookups in hot loop)
//! - 4 KiB demand-paged memory with O(1) fast-path arena page table
//! - Rodata, `.bss`, argv block, bump-allocated arena, regions, eBPF frames, MMIO device model
//! - Canonical IEEE-754 quiet NaN, deterministic thread scheduler (`spawn`/`join`/atomics)
//! - Optional post-regalloc clobber violation checking (`interpret_lir`)

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hi_base::{DetHashMap, FastHashMap, det_map};
use smallvec::SmallVec;

use crate::loops::decode_strided_vector_program;
use crate::ops::{eval_float_canonical, eval_op, max_vreg};
use crate::regfile::{RegFile, clobber_mask, reg_file_of};
use crate::types::{
    ARENA_TRAP_EXIT_CODE, ATOMIC_ADD, ATOMIC_CAS, ATOMIC_GET, ATOMIC_SET, Cond,
    DIV_ZERO_EXIT_CODE, Function, MirError, Module, OVERFLOW_EXIT_CODE, Opcode, TRAP_EXIT_CODE,
    TermKind, Value, is_trap_exit_code,
};

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;

const HEAP_BASE: u64 = 0x1000_0000;
const ARENA_LIMIT: u64 = HEAP_BASE + (64 << 20);
const ARGV_BASE: u64 = 0x4000_0000;
const RODATA_BASE: u64 = 0x5000_0000;
const PROFILE_BASE: u64 = 0x6000_0000;
const FRAME_BASE: u64 = 0x7000_0000;
const THREAD_ARENA_BASE: u64 = 0x8000_0000;
const THREAD_ARENA_STRIDE: u64 = 0x0100_0000;

/// Outcome of executing a module's entry under the MIR/LIR interpreter.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Interpretation {
    /// Exit status returned by `TermKind::Exit` (or `TermKind::Return` of entry).
    pub exit: u64,
    /// True if execution stopped due to any C2 trap exit code (70..=79).
    pub trapped: bool,
    /// Bytes written to file descriptor 1 (`stdout`).
    pub stdout: Vec<u8>,
    /// Bytes written to file descriptor 2 (`stderr`).
    pub stderr: Vec<u8>,
    /// Number of basic blocks executed (dynamic block steps).
    pub steps: usize,
    /// Number of instructions executed (dynamic instruction count).
    pub inst_steps: usize,
    /// Number of tasks spawned via `Opcode::Spawn`.
    pub spawned: usize,
}

/// Compact operand inside precompiled `ICode`.
#[derive(Debug, Clone, Copy)]
enum IVal {
    None,
    Reg(u32),
    Imm(u64),
    Slot(u32), // word index (byte_offset / 8)
}

impl From<Value> for IVal {
    #[inline]
    fn from(v: Value) -> Self {
        match v {
            Value::None => Self::None,
            Value::VReg(id) => Self::Reg(id),
            Value::Imm(imm) => Self::Imm(imm),
            Value::StackSlot(off) => Self::Slot(off / 8),
        }
    }
}

#[derive(Debug, Clone)]
struct IInst {
    op: Opcode,
    cmp: Cond,
    dst: IVal,
    a: IVal,
    b: IVal,
    c: IVal,
    d: IVal,
    callee: usize, // usize::MAX if unresolved/non-call
    target: String,
    args: SmallVec<[IVal; 4]>,
    clobber: u64,
}

#[derive(Debug, Clone)]
struct ITerm {
    kind: TermKind,
    cmp: Cond,
    a: IVal,
    b: IVal,
    then_bi: usize,
    else_bi: usize,
    value: IVal,
}

#[derive(Debug, Clone)]
struct IBlock {
    /// Phi moves keyed by predecessor block index: `pred_bi -> [(dst_reg, src_val)]`.
    phi_by_pred: Vec<(usize, Vec<(u32, IVal)>)>,
    insts: Vec<IInst>,
    term: ITerm,
}

#[derive(Debug, Clone)]
struct ICode {
    name: String,
    num_regs: usize,
    num_slots: usize,
    blocks: Vec<IBlock>,
}

fn compile_function(
    func: &Function,
    fn_index: &DetHashMap<&str, usize>,
    rf: Option<&RegFile>,
) -> ICode {
    let mut blk_idx: DetHashMap<&str, usize> = det_map();
    for (i, b) in func.blocks.iter().enumerate() {
        blk_idx.insert(b.label.as_str(), i);
    }
    let num_regs = (max_vreg(func) as usize + 1).max(64);
    let mut max_slot_word = 0usize;
    let mut bump_slot = |v: Value| {
        if let Value::StackSlot(off) = v {
            max_slot_word = max_slot_word.max((off as usize / 8) + 1);
        }
    };

    let mut blocks = Vec::with_capacity(func.blocks.len());
    for b in &func.blocks {
        let mut phi_map: DetHashMap<usize, Vec<(u32, IVal)>> = det_map();
        let mut insts = Vec::with_capacity(b.insts.len());
        for inst in &b.insts {
            bump_slot(inst.dst);
            crate::ops::for_each_use(inst, &mut bump_slot);
            if inst.op == Opcode::Phi {
                if let Value::VReg(did) = inst.dst {
                    for arg in inst.phi_args() {
                        if let Some(&pi) = blk_idx.get(arg.pred.as_str()) {
                            phi_map
                                .entry(pi)
                                .or_default()
                                .push((did, IVal::from(arg.value)));
                        }
                    }
                }
                continue;
            }
            let callee = if matches!(inst.op, Opcode::Call | Opcode::Spawn | Opcode::FuncAddr) {
                fn_index.get(inst.target.as_str()).copied().unwrap_or(usize::MAX)
            } else {
                usize::MAX
            };
            let clobber = rf.map_or(0, |r| clobber_mask(r, inst));
            insts.push(IInst {
                op: inst.op,
                cmp: inst.cmp,
                dst: IVal::from(inst.dst),
                a: IVal::from(inst.a),
                b: IVal::from(inst.b),
                c: IVal::from(inst.c),
                d: IVal::from(inst.d),
                callee,
                target: inst.target.clone(),
                args: inst.args.iter().copied().map(IVal::from).collect(),
                clobber,
            });
        }
        crate::ops::for_each_term_use(&b.term, &mut bump_slot);
        let term = ITerm {
            kind: b.term.kind,
            cmp: b.term.cmp,
            a: IVal::from(b.term.a),
            b: IVal::from(b.term.b),
            then_bi: blk_idx.get(b.term.then_label.as_str()).copied().unwrap_or(0),
            else_bi: blk_idx.get(b.term.else_label.as_str()).copied().unwrap_or(0),
            value: IVal::from(b.term.value),
        };
        let mut phi_by_pred: Vec<(usize, Vec<(u32, IVal)>)> = phi_map.into_iter().collect();
        phi_by_pred.sort_by_key(|(pi, _)| *pi);
        blocks.push(IBlock {
            phi_by_pred,
            insts,
            term,
        });
    }

    ICode {
        name: func.name.clone(),
        num_regs,
        num_slots: max_slot_word.max(16),
        blocks,
    }
}

/// Demand-paged 4KiB memory with an O(1) direct page cache for the main arena.
struct PagedMem {
    /// Direct fast-path pages for `[HEAP_BASE, HEAP_BASE + arena_pages.len() * 4096)`.
    arena_pages: Vec<Option<Box<[u8; PAGE_SIZE]>>>,
    /// General sparse page table for argv, rodata, bss, frames, thread arenas.
    pages: FastHashMap<u64, Box<[u8; PAGE_SIZE]>>,
}

impl PagedMem {
    fn new() -> Self {
        Self {
            arena_pages: Vec::with_capacity(64),
            pages: FastHashMap::default(),
        }
    }

    #[inline]
    fn get_page(&self, page_id: u64) -> Option<&[u8; PAGE_SIZE]> {
        let heap_page0 = HEAP_BASE >> PAGE_SHIFT;
        if page_id >= heap_page0 {
            let rel = (page_id - heap_page0) as usize;
            if rel < self.arena_pages.len() {
                return self.arena_pages[rel].as_deref();
            }
        }
        self.pages.get(&page_id).map(Box::as_ref)
    }

    #[inline]
    fn get_page_mut(&mut self, page_id: u64) -> &mut [u8; PAGE_SIZE] {
        let heap_page0 = HEAP_BASE >> PAGE_SHIFT;
        if page_id >= heap_page0 {
            let rel = (page_id - heap_page0) as usize;
            if rel < 65536 {
                if rel >= self.arena_pages.len() {
                    self.arena_pages.resize_with(rel + 1, || None);
                }
                return self.arena_pages[rel]
                    .get_or_insert_with(|| Box::new([0u8; PAGE_SIZE]));
            }
        }
        self.pages
            .entry(page_id)
            .or_insert_with(|| Box::new([0u8; PAGE_SIZE]))
    }

    #[inline]
    fn load_u8(&self, addr: u64) -> u8 {
        let pid = addr >> PAGE_SHIFT;
        let off = (addr & PAGE_MASK) as usize;
        self.get_page(pid).map_or(0, |p| p[off])
    }

    #[inline]
    fn store_u8(&mut self, addr: u64, v: u8) {
        let pid = addr >> PAGE_SHIFT;
        let off = (addr & PAGE_MASK) as usize;
        self.get_page_mut(pid)[off] = v;
    }

    #[inline]
    fn load_u64(&self, addr: u64) -> u64 {
        let off = (addr & PAGE_MASK) as usize;
        if off + 8 <= PAGE_SIZE {
            let pid = addr >> PAGE_SHIFT;
            if let Some(p) = self.get_page(pid) {
                let bytes: [u8; 8] = p[off..off + 8].try_into().unwrap();
                return u64::from_le_bytes(bytes);
            }
            return 0;
        }
        let mut bytes = [0u8; 8];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = self.load_u8(addr.wrapping_add(i as u64));
        }
        u64::from_le_bytes(bytes)
    }

    #[inline]
    fn store_u64(&mut self, addr: u64, val: u64) {
        let off = (addr & PAGE_MASK) as usize;
        let bytes = val.to_le_bytes();
        if off + 8 <= PAGE_SIZE {
            let pid = addr >> PAGE_SHIFT;
            let p = self.get_page_mut(pid);
            p[off..off + 8].copy_from_slice(&bytes);
            return;
        }
        for (i, &b) in bytes.iter().enumerate() {
            self.store_u8(addr.wrapping_add(i as u64), b);
        }
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.store_u8(addr + i as u64, b);
        }
    }
}

struct Machine<'a> {
    m: &'a Module,
    codes: Vec<ICode>,
    mem: PagedMem,
    heap: u64,
    frame_sp: u64,
    /// Byte-addressed MMIO space supporting 1/2/4/8-byte little-endian accesses.
    mmio: FastHashMap<u64, u8>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    host_files: BTreeMap<u64, File>,
    dir_entries: BTreeMap<u64, Vec<String>>,
    start_instant: Instant,
    fuel: usize,
    steps: usize,
    inst_steps: usize,
    spawned: usize,
    tasks: FastHashMap<u64, u64>, // task_ptr -> result
    check_clobbers: bool,
}

enum ExecOutcome {
    Return(u64),
    Exit(u64),
}

struct ExecFrame {
    fn_idx: usize,
    bi: usize,
    ii: usize,
    prev_bi: usize,
    call_args: SmallVec<[u64; 4]>,
    regs: Vec<u64>,
    slots: Vec<u64>,
    valid_mask: u64,
    fp: u64,
    saved_fp: u64,
    /// Where to store the return value when a child frame returns.
    pending_dst: IVal,
    pending_clob: u64,
}

impl<'a> Machine<'a> {
    fn new(m: &'a Module, args: &[u64], fuel: usize, check_clobbers: bool) -> Self {
        let rf = if check_clobbers {
            Some(reg_file_of(m))
        } else {
            None
        };
        let mut fn_index: DetHashMap<&str, usize> = det_map();
        for (i, f) in m.functions.iter().enumerate() {
            fn_index.insert(f.name.as_str(), i);
        }
        let codes: Vec<ICode> = m
            .functions
            .iter()
            .map(|f| compile_function(f, &fn_index, rf))
            .collect();

        let mut mem = PagedMem::new();
        // Load rodata at RODATA_BASE.
        if !m.rodata.bytes.is_empty() {
            mem.write_bytes(RODATA_BASE, &m.rodata.bytes);
        }
        // Build argv block at ARGV_BASE:
        // word 0 = argc (1 + args.len())
        // word 1 = ptr to "hi\0"
        // word 2+i = ptr to decimal(args[i]) + "\0"
        let argc = (1 + args.len()) as u64;
        mem.store_u64(ARGV_BASE, argc);
        let mut str_cursor = ARGV_BASE + (2 + args.len() as u64) * 8;
        mem.store_u64(ARGV_BASE + 8, str_cursor);
        mem.write_bytes(str_cursor, b"hi\0");
        str_cursor += 8;
        for (i, &arg) in args.iter().enumerate() {
            let s = format!("{}\0", arg as i64);
            mem.store_u64(ARGV_BASE + ((2 + i) as u64) * 8, str_cursor);
            mem.write_bytes(str_cursor, s.as_bytes());
            str_cursor += ((s.len() as u64) + 7) & !7;
        }

        Self {
            m,
            codes,
            mem,
            heap: HEAP_BASE,
            frame_sp: FRAME_BASE + 0x10000,
            mmio: FastHashMap::default(),
            stdout: Vec::new(),
            stderr: Vec::new(),
            host_files: BTreeMap::new(),
            dir_entries: BTreeMap::new(),
            start_instant: Instant::now(),
            fuel,
            steps: 0,
            inst_steps: 0,
            spawned: 0,
            tasks: FastHashMap::default(),
            check_clobbers,
        }
    }

    fn exec_fn<H>(
        &mut self,
        root_fn: usize,
        root_args: SmallVec<[u64; 4]>,
        base_depth: usize,
        hook: &mut Option<H>,
    ) -> Result<ExecOutcome, MirError>
    where
        H: FnMut(&str, usize, &mut [u64]) -> Result<(), MirError>,
    {
        let mut frames: Vec<ExecFrame> = Vec::with_capacity(64);
        let mut pool: Vec<(Vec<u64>, Vec<u64>)> = Vec::with_capacity(64);
        let mut phi_scratch: Vec<(u32, u64)> = Vec::new();

        let alloc_frame = |codes: &[ICode],
                           pool: &mut Vec<(Vec<u64>, Vec<u64>)>,
                           frame_sp: &mut u64,
                           fn_idx: usize,
                           call_args: SmallVec<[u64; 4]>|
         -> ExecFrame {
            let num_regs = codes[fn_idx].num_regs;
            let num_slots = codes[fn_idx].num_slots;
            let (mut regs, mut slots) = pool
                .pop()
                .unwrap_or_else(|| (Vec::with_capacity(num_regs), Vec::with_capacity(num_slots)));
            regs.clear();
            regs.resize(num_regs, 0);
            slots.clear();
            slots.resize(num_slots, 0);
            let saved_fp = *frame_sp;
            *frame_sp = frame_sp.wrapping_sub(512);
            ExecFrame {
                fn_idx,
                bi: 0,
                ii: 0,
                prev_bi: usize::MAX,
                call_args,
                regs,
                slots,
                valid_mask: 0,
                fp: saved_fp,
                saved_fp,
                pending_dst: IVal::None,
                pending_clob: 0,
            }
        };

        let mut init_args = root_args;
        if let Some(h) = hook.as_mut() {
            let name = self.codes[root_fn].name.clone();
            h(&name, base_depth, &mut init_args)?;
        }
        frames.push(alloc_frame(
            &self.codes,
            &mut pool,
            &mut self.frame_sp,
            root_fn,
            init_args,
        ));

        loop {
            let cur_depth = base_depth + frames.len();
            let frame = frames.last_mut().expect("non-empty frame stack");
            let fn_idx = frame.fn_idx;
            let bi = frame.bi;

            // Beginning of a basic block: charge fuel and apply phi moves.
            if frame.ii == 0 {
                if self.fuel == 0 {
                    return Err(MirError::FuelExhausted);
                }
                self.fuel -= 1;
                self.steps += 1;

                if frame.prev_bi != usize::MAX {
                    let phis = &self.codes[fn_idx].blocks[bi].phi_by_pred;
                    if let Ok(pos) = phis.binary_search_by_key(&frame.prev_bi, |(p, _)| *p) {
                        phi_scratch.clear();
                        for &(dst_reg, src_val) in &phis[pos].1 {
                            let v = match src_val {
                                IVal::Reg(id) => frame.regs[id as usize],
                                IVal::Imm(c) => c,
                                IVal::Slot(w) => frame.slots[w as usize],
                                IVal::None => 0,
                            };
                            phi_scratch.push((dst_reg, v));
                        }
                        for &(dst_reg, v) in &phi_scratch {
                            frame.regs[dst_reg as usize] = v;
                        }
                    }
                }
            }

            let n_insts = self.codes[fn_idx].blocks[bi].insts.len();
            let mut pushed_call: Option<(usize, SmallVec<[u64; 4]>, IVal, u64)> = None;

            while frame.ii < n_insts {
                let ii = frame.ii;
                frame.ii += 1;
                self.inst_steps += 1;
                let inst = &self.codes[fn_idx].blocks[bi].insts[ii];

                let read = |v: IVal,
                            regs: &[u64],
                            slots: &[u64],
                            valid: u64,
                            check: bool|
                 -> Result<u64, MirError> {
                    match v {
                        IVal::Imm(c) => Ok(c),
                        IVal::Reg(id) => {
                            if check && id < 64 && (valid & (1u64 << id)) == 0 {
                                return Err(MirError::msg(format!(
                                    "interpreter: clobbered/unwritten register r{id} read"
                                )));
                            }
                            Ok(regs[id as usize])
                        }
                        IVal::Slot(w) => Ok(slots[w as usize]),
                        IVal::None => Ok(0),
                    }
                };

                let dst = inst.dst;
                let op = inst.op;
                let clob = inst.clobber;
                let fp = frame.fp;

                let res: Option<u64> = match op {
                    Opcode::Mov => Some(read(
                        inst.a,
                        &frame.regs,
                        &frame.slots,
                        frame.valid_mask,
                        self.check_clobbers,
                    )?),
                    Opcode::Add => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a.wrapping_add(b))
                    }
                    Opcode::Sub => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a.wrapping_sub(b))
                    }
                    Opcode::Mul => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a.wrapping_mul(b))
                    }
                    Opcode::And => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a & b)
                    }
                    Opcode::Or => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a | b)
                    }
                    Opcode::Xor => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a ^ b)
                    }
                    Opcode::Shl => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a << (b & 63))
                    }
                    Opcode::Sar => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(((a as i64) >> (b & 63)) as u64)
                    }
                    Opcode::AndNot => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(a & !b)
                    }
                    Opcode::AddChecked => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let (r, ov) = (a as i64).overflowing_add(b as i64);
                        if ov {
                            return Ok(ExecOutcome::Exit(OVERFLOW_EXIT_CODE));
                        }
                        Some(r as u64)
                    }
                    Opcode::SubChecked => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let (r, ov) = (a as i64).overflowing_sub(b as i64);
                        if ov {
                            return Ok(ExecOutcome::Exit(OVERFLOW_EXIT_CODE));
                        }
                        Some(r as u64)
                    }
                    Opcode::MulChecked => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let (r, ov) = (a as i64).overflowing_mul(b as i64);
                        if ov {
                            return Ok(ExecOutcome::Exit(OVERFLOW_EXIT_CODE));
                        }
                        Some(r as u64)
                    }
                    Opcode::Div | Opcode::Mod => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        if b == 0 {
                            return Ok(ExecOutcome::Exit(DIV_ZERO_EXIT_CODE));
                        }
                        if a as i64 == i64::MIN && b as i64 == -1 {
                            return Ok(ExecOutcome::Exit(OVERFLOW_EXIT_CODE));
                        }
                        match eval_op(op, a, b) {
                            Some(v) => Some(v),
                            None => return Ok(ExecOutcome::Exit(DIV_ZERO_EXIT_CODE)),
                        }
                    }
                    Opcode::MulHi
                    | Opcode::UMulHi
                    | Opcode::SetEq
                    | Opcode::SetNe
                    | Opcode::SetLt
                    | Opcode::SetLe
                    | Opcode::SetGt
                    | Opcode::SetGe
                    | Opcode::Popcnt
                    | Opcode::Clz
                    | Opcode::Ctz => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        match eval_op(op, a, b) {
                            Some(v) => Some(v),
                            None => return Ok(ExecOutcome::Exit(DIV_ZERO_EXIT_CODE)),
                        }
                    }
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
                    | Opcode::FloatToInt => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        eval_float_canonical(op, a, b)
                    }
                    Opcode::Select => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let c = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let d = read(inst.d, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(if inst.cmp.holds(a, b) { c } else { d })
                    }
                    Opcode::LoadParam => {
                        let idx = match inst.b {
                            IVal::Imm(i) => i as usize,
                            _ => 0,
                        };
                        Some(frame.call_args.get(idx).copied().unwrap_or(0))
                    }
                    Opcode::Argv => Some(ARGV_BASE),
                    Opcode::ProfileBase => Some(PROFILE_BASE),
                    Opcode::HeapMark | Opcode::RegionEnter => Some(self.heap),
                    Opcode::HeapReset | Opcode::RegionExit => {
                        let mark = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        self.heap = mark;
                        None
                    }
                    Opcode::FreeTop | Opcode::Prefetch | Opcode::Fence => None,
                    Opcode::Alloc => {
                        let words = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let Some(bytes) = words.checked_mul(8) else {
                            return Ok(ExecOutcome::Exit(ARENA_TRAP_EXIT_CODE));
                        };
                        let Some(next) = self.heap.checked_add(bytes) else {
                            return Ok(ExecOutcome::Exit(ARENA_TRAP_EXIT_CODE));
                        };
                        if self.heap >= HEAP_BASE && self.heap < ARGV_BASE && next > ARENA_LIMIT {
                            return Ok(ExecOutcome::Exit(ARENA_TRAP_EXIT_CODE));
                        }
                        let ptr = self.heap;
                        self.heap = next;
                        Some(ptr)
                    }
                    Opcode::Load => {
                        let base = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let idx = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(self.mem.load_u64(base.wrapping_add(idx.wrapping_mul(8))))
                    }
                    Opcode::Store => {
                        let base = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let idx = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let val = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        self.mem.store_u64(base.wrapping_add(idx.wrapping_mul(8)), val);
                        None
                    }
                    Opcode::LoadByte => {
                        let base = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let idx = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(self.mem.load_u8(base.wrapping_add(idx)) as u64)
                    }
                    Opcode::StoreByte => {
                        let base = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let idx = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let val = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        self.mem.store_u8(base.wrapping_add(idx), val as u8);
                        None
                    }
                    Opcode::DataAddr => {
                        let sym = self.m.rodata.symbol(&inst.target).ok_or_else(|| {
                            MirError::msg(format!("interpreter: unknown data symbol {:?}", inst.target))
                        })?;
                        Some(RODATA_BASE + sym.offset as u64)
                    }
                    Opcode::FuncAddr => Some(inst.callee as u64),
                    Opcode::FrameAddr => {
                        let off = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(fp.wrapping_sub(off))
                    }
                    Opcode::FrameLoad => {
                        let idx = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let off = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let words = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        if idx >= words {
                            return Ok(ExecOutcome::Exit(TRAP_EXIT_CODE));
                        }
                        Some(self.mem.load_u64(fp.wrapping_sub(off).wrapping_add(idx.wrapping_mul(8))))
                    }
                    Opcode::FrameStore => {
                        let idx = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let off = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let val = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let words = read(inst.d, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        if idx >= words {
                            return Ok(ExecOutcome::Exit(TRAP_EXIT_CODE));
                        }
                        self.mem
                            .store_u64(fp.wrapping_sub(off).wrapping_add(idx.wrapping_mul(8)), val);
                        None
                    }
                    Opcode::BlockLoad => {
                        let idx = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let base = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let words = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        if idx >= words {
                            return Ok(ExecOutcome::Exit(TRAP_EXIT_CODE));
                        }
                        Some(self.mem.load_u64(base.wrapping_add(idx.wrapping_mul(8))))
                    }
                    Opcode::BlockStore => {
                        let idx = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let base = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let val = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let words = read(inst.d, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        if idx >= words {
                            return Ok(ExecOutcome::Exit(TRAP_EXIT_CODE));
                        }
                        self.mem.store_u64(base.wrapping_add(idx.wrapping_mul(8)), val);
                        None
                    }
                    Opcode::MMIORead => {
                        let addr = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let width = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let nbytes = match width {
                            1 => 1usize,
                            2 => 2,
                            4 => 4,
                            _ => 8,
                        };
                        let mut val = 0u64;
                        for i in 0..nbytes {
                            let byte = self.mmio.get(&addr.wrapping_add(i as u64)).copied().unwrap_or(0);
                            val |= (byte as u64) << (i * 8);
                        }
                        Some(val)
                    }
                    Opcode::MMIOWrite => {
                        let addr = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let width = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let val = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let nbytes = match width {
                            1 => 1usize,
                            2 => 2,
                            4 => 4,
                            _ => 8,
                        };
                        for i in 0..nbytes {
                            let byte = ((val >> (i * 8)) & 0xff) as u8;
                            self.mmio.insert(addr.wrapping_add(i as u64), byte);
                        }
                        None
                    }
                    Opcode::Atomic => {
                        let base = read(inst.args[0], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let idx = read(inst.args[1], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let addr = base.wrapping_add(idx.wrapping_mul(8));
                        let old = self.mem.load_u64(addr);
                        match inst.target.as_str() {
                            ATOMIC_GET => Some(old),
                            ATOMIC_SET => {
                                let nv = read(inst.args[2], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                                self.mem.store_u64(addr, nv);
                                Some(old)
                            }
                            ATOMIC_ADD => {
                                let delta = read(inst.args[2], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                                self.mem.store_u64(addr, old.wrapping_add(delta));
                                Some(old)
                            }
                            ATOMIC_CAS => {
                                let exp = read(inst.args[2], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                                let nv = read(inst.args[3], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                                if old == exp {
                                    self.mem.store_u64(addr, nv);
                                }
                                Some(old)
                            }
                            other => {
                                return Err(MirError::msg(format!("interpreter: unknown atomic {other:?}")));
                            }
                        }
                    }
                    Opcode::Vector => {
                        let a = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let b = read(inst.b, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let c = read(inst.c, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let d = read(inst.d, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let mut vargs = SmallVec::<[u64; 8]>::with_capacity(inst.args.len());
                        for &av in &inst.args {
                            vargs.push(read(av, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?);
                        }
                        let prog = inst.target.clone();
                        self.exec_vector(&prog, a, b, c, d, &vargs)?
                    }
                    Opcode::Call => {
                        let callee = inst.callee;
                        if callee == usize::MAX {
                            return Err(MirError::msg(format!(
                                "interpreter: unresolved call {:?}",
                                inst.target
                            )));
                        }
                        let mut cargs = SmallVec::<[u64; 4]>::with_capacity(inst.args.len());
                        for &av in &inst.args {
                            cargs.push(read(av, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?);
                        }
                        pushed_call = Some((callee, cargs, dst, clob));
                        break;
                    }
                    Opcode::CallIndirect => {
                        let target_idx = read(inst.a, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)? as usize;
                        if target_idx >= self.codes.len() {
                            return Err(MirError::msg(format!(
                                "interpreter: invalid indirect call target {target_idx}"
                            )));
                        }
                        let mut cargs = SmallVec::<[u64; 4]>::with_capacity(inst.args.len());
                        for &av in &inst.args {
                            cargs.push(read(av, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?);
                        }
                        pushed_call = Some((target_idx, cargs, dst, clob));
                        break;
                    }
                    Opcode::Spawn => {
                        let task_ptr = read(inst.args[0], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        let callee = inst.callee;
                        let closure = self.mem.load_u64(task_ptr + 16);
                        let arg = self.mem.load_u64(task_ptr + 24);
                        let tid = self.spawned;
                        self.spawned += 1;
                        let saved_heap = self.heap;
                        self.heap = THREAD_ARENA_BASE + (tid as u64) * THREAD_ARENA_STRIDE;
                        let res = if callee != usize::MAX {
                            match self.exec_fn(
                                callee,
                                SmallVec::from_slice(&[closure, arg]),
                                cur_depth,
                                hook,
                            )? {
                                ExecOutcome::Return(v) => v,
                                ExecOutcome::Exit(code) => {
                                    self.heap = saved_heap;
                                    return Ok(ExecOutcome::Exit(code));
                                }
                            }
                        } else {
                            0
                        };
                        self.heap = saved_heap;
                        self.tasks.insert(task_ptr, res);
                        None
                    }
                    Opcode::Join => {
                        let task_ptr = read(inst.args[0], &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?;
                        Some(self.tasks.remove(&task_ptr).unwrap_or(0))
                    }
                    Opcode::Sys => {
                        let name = inst.target.clone();
                        let mut sargs = SmallVec::<[u64; 6]>::new();
                        for &av in &inst.args {
                            sargs.push(read(av, &frame.regs, &frame.slots, frame.valid_mask, self.check_clobbers)?);
                        }
                        match self.exec_syscall(&name, &sargs)? {
                            Some(ret) => Some(ret),
                            None => return Ok(ExecOutcome::Exit(sargs.first().copied().unwrap_or(0))),
                        }
                    }
                    Opcode::Phi => unreachable!("phis compiled out"),
                };

                if self.check_clobbers {
                    frame.valid_mask &= !clob;
                }
                if let Some(val) = res {
                    match dst {
                        IVal::Reg(id) => {
                            frame.regs[id as usize] = val;
                            if self.check_clobbers && id < 64 {
                                frame.valid_mask |= 1u64 << id;
                            }
                        }
                        IVal::Slot(w) => frame.slots[w as usize] = val,
                        IVal::None | IVal::Imm(_) => {}
                    }
                }
            }

            if let Some((callee, mut cargs, dst, clob)) = pushed_call {
                frame.pending_dst = dst;
                frame.pending_clob = clob;
                let depth = base_depth + frames.len();
                if let Some(h) = hook.as_mut() {
                    let name = self.codes[callee].name.clone();
                    h(&name, depth, &mut cargs)?;
                }
                frames.push(alloc_frame(
                    &self.codes,
                    &mut pool,
                    &mut self.frame_sp,
                    callee,
                    cargs,
                ));
                continue;
            }

            // Execute terminator of `frame`.
            let term = &self.codes[fn_idx].blocks[bi].term;
            let read_t = |v: IVal| -> Result<u64, MirError> {
                match v {
                    IVal::Imm(c) => Ok(c),
                    IVal::Reg(id) => {
                        if self.check_clobbers && id < 64 && (frame.valid_mask & (1u64 << id)) == 0 {
                            return Err(MirError::msg(format!(
                                "interpreter: clobbered/unwritten register r{id} read in terminator"
                            )));
                        }
                        Ok(frame.regs[id as usize])
                    }
                    IVal::Slot(w) => Ok(frame.slots[w as usize]),
                    IVal::None => Ok(0),
                }
            };
            match term.kind {
                TermKind::Return => {
                    let ret_val = read_t(term.value)?;
                    let popped = frames.pop().unwrap();
                    self.frame_sp = popped.saved_fp;
                    pool.push((popped.regs, popped.slots));
                    if let Some(caller) = frames.last_mut() {
                        if self.check_clobbers {
                            caller.valid_mask &= !caller.pending_clob;
                        }
                        match caller.pending_dst {
                            IVal::Reg(id) => {
                                caller.regs[id as usize] = ret_val;
                                if self.check_clobbers && id < 64 {
                                    caller.valid_mask |= 1u64 << id;
                                }
                            }
                            IVal::Slot(w) => caller.slots[w as usize] = ret_val,
                            IVal::None | IVal::Imm(_) => {}
                        }
                    } else {
                        return Ok(ExecOutcome::Return(ret_val));
                    }
                }
                TermKind::Exit => {
                    let v = read_t(term.value)?;
                    return Ok(ExecOutcome::Exit(v));
                }
                TermKind::Branch => {
                    frame.prev_bi = bi;
                    frame.bi = term.then_bi;
                    frame.ii = 0;
                }
                TermKind::If => {
                    let a = read_t(term.a)?;
                    let b = read_t(term.b)?;
                    let take = term.cmp.holds(a, b);
                    frame.prev_bi = bi;
                    frame.bi = if take { term.then_bi } else { term.else_bi };
                    frame.ii = 0;
                }
            }
        }
    }

    fn read_path(&self, ptr: u64, max_len: u64) -> String {
        let cap = (max_len as usize).min(4096);
        let mut bytes = Vec::with_capacity(cap);
        for i in 0..cap {
            let b = self.mem.load_u8(ptr.wrapping_add(i as u64));
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn alloc_host_fd(&mut self, file: File) -> u64 {
        let mut fd = 3u64;
        while self.host_files.contains_key(&fd) || self.dir_entries.contains_key(&fd) {
            fd += 1;
        }
        self.host_files.insert(fd, file);
        fd
    }

    fn io_err_to_errno(err: &std::io::Error) -> u64 {
        let code = err.raw_os_error().unwrap_or(5); // EIO fallback
        (-(code as i64)) as u64
    }

    /// Executes a host/virtual syscall. Returns `Ok(None)` to terminate via `exit`.
    fn exec_syscall(&mut self, name: &str, sargs: &[u64]) -> Result<Option<u64>, MirError> {
        match name {
            "exit" | "exit_group" => Ok(None),
            "write" => {
                if sargs.len() < 3 {
                    return Ok(Some((-22i64) as u64)); // EINVAL
                }
                let fd = sargs[0];
                let ptr = sargs[1];
                let len = sargs[2] as usize;
                let mut buf = Vec::with_capacity(len);
                for i in 0..len {
                    buf.push(self.mem.load_u8(ptr.wrapping_add(i as u64)));
                }
                match fd {
                    1 => {
                        self.stdout.extend_from_slice(&buf);
                        Ok(Some(len as u64))
                    }
                    2 => {
                        self.stderr.extend_from_slice(&buf);
                        Ok(Some(len as u64))
                    }
                    _ => {
                        if let Some(f) = self.host_files.get_mut(&fd) {
                            match f.write(&buf) {
                                Ok(n) => Ok(Some(n as u64)),
                                Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                            }
                        } else {
                            Ok(Some((-9i64) as u64)) // EBADF
                        }
                    }
                }
            }
            "read" => {
                if sargs.len() < 3 {
                    return Ok(Some((-22i64) as u64));
                }
                let fd = sargs[0];
                let ptr = sargs[1];
                let len = (sargs[2] as usize).min(1 << 20);
                if let Some(f) = self.host_files.get_mut(&fd) {
                    let mut buf = vec![0u8; len];
                    match f.read(&mut buf) {
                        Ok(n) => {
                            self.mem.write_bytes(ptr, &buf[..n]);
                            Ok(Some(n as u64))
                        }
                        Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                    }
                } else {
                    Ok(Some(0)) // EOF on stdin / unopened fd
                }
            }
            "open" | "create" | "append" => {
                if sargs.len() < 2 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                let res = match name {
                    "open" => File::open(&path),
                    "create" => OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(&path),
                    _ => OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path),
                };
                match res {
                    Ok(f) => Ok(Some(self.alloc_host_fd(f))),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "opendir" => {
                if sargs.len() < 2 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                match std::fs::read_dir(&path) {
                    Ok(rd) => {
                        let mut names = Vec::new();
                        for ent in rd.flatten() {
                            if let Some(s) = ent.file_name().to_str() {
                                names.push(s.to_owned());
                            }
                        }
                        names.sort();
                        let mut fd = 3u64;
                        while self.host_files.contains_key(&fd)
                            || self.dir_entries.contains_key(&fd)
                        {
                            fd += 1;
                        }
                        self.dir_entries.insert(fd, names);
                        Ok(Some(fd))
                    }
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "getdents" => {
                if sargs.len() < 3 {
                    return Ok(Some((-22i64) as u64));
                }
                let fd = sargs[0];
                let buf = sargs[1];
                let cap = sargs[2] as usize;
                let Some(entries) = self.dir_entries.get_mut(&fd) else {
                    return Ok(Some((-9i64) as u64));
                };
                let mut written = 0usize;
                while let Some(name) = entries.first() {
                    // Linux dirent64: d_ino(8) + d_off(8) + d_reclen(2) + d_type(1) + name + NUL
                    let reclen = ((19 + name.len() + 1) + 7) & !7;
                    if written + reclen > cap {
                        break;
                    }
                    let name = entries.remove(0);
                    let base = buf.wrapping_add(written as u64);
                    self.mem.store_u64(base, 1); // d_ino
                    self.mem.store_u64(base + 8, (written + reclen) as u64); // d_off
                    self.mem.store_u8(base + 16, (reclen & 0xff) as u8);
                    self.mem.store_u8(base + 17, ((reclen >> 8) & 0xff) as u8);
                    self.mem.store_u8(base + 18, 0); // DT_UNKNOWN
                    self.mem.write_bytes(base + 19, name.as_bytes());
                    self.mem.store_u8(base + 19 + name.len() as u64, 0);
                    written += reclen;
                }
                Ok(Some(written as u64))
            }
            "close" => {
                if let Some(&fd) = sargs.first() {
                    self.host_files.remove(&fd);
                    self.dir_entries.remove(&fd);
                }
                Ok(Some(0))
            }
            "stat" | "statx" => {
                if sargs.len() < 3 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                let dst = sargs[2];
                match std::fs::metadata(&path) {
                    Ok(meta) => {
                        let mode: u64 = if meta.is_dir() {
                            0x41ed
                        } else if meta.is_file() {
                            0x81a4
                        } else {
                            0
                        };
                        let mtime = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .unwrap_or_default();
                        self.mem.store_u64(dst + 24, mode << 32);
                        self.mem.store_u64(dst + 40, meta.len());
                        self.mem.store_u64(dst + 112, mtime.as_secs());
                        self.mem.store_u64(dst + 120, mtime.subsec_nanos() as u64);
                        Ok(Some(0))
                    }
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "mkdir" => {
                if sargs.len() < 2 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                match std::fs::create_dir(&path) {
                    Ok(()) => Ok(Some(0)),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "unlink" => {
                if sargs.len() < 2 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                match std::fs::remove_file(&path) {
                    Ok(()) => Ok(Some(0)),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "rmdir" => {
                if sargs.len() < 2 {
                    return Ok(Some((-22i64) as u64));
                }
                let path = self.read_path(sargs[0], sargs[1]);
                match std::fs::remove_dir(&path) {
                    Ok(()) => Ok(Some(0)),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "rename" => {
                if sargs.len() < 4 {
                    return Ok(Some((-22i64) as u64));
                }
                let old = self.read_path(sargs[0], sargs[1]);
                let new = self.read_path(sargs[2], sargs[3]);
                match std::fs::rename(&old, &new) {
                    Ok(()) => Ok(Some(0)),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "lseek" => {
                if sargs.len() < 3 {
                    return Ok(Some((-22i64) as u64));
                }
                let fd = sargs[0];
                let off = sargs[1] as i64;
                let whence = sargs[2];
                let Some(f) = self.host_files.get_mut(&fd) else {
                    return Ok(Some((-9i64) as u64));
                };
                let pos = match whence {
                    0 => SeekFrom::Start(off.max(0) as u64),
                    1 => SeekFrom::Current(off),
                    2 => SeekFrom::End(off),
                    _ => return Ok(Some((-22i64) as u64)),
                };
                match f.seek(pos) {
                    Ok(p) => Ok(Some(p)),
                    Err(e) => Ok(Some(Self::io_err_to_errno(&e))),
                }
            }
            "clock_gettime" => {
                let clock = sargs.first().copied().unwrap_or(0);
                let ns: u64 = match clock {
                    0 => SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_nanos() as u64),
                    1 => self.start_instant.elapsed().as_nanos() as u64,
                    _ => return Ok(Some((-22i64) as u64)),
                };
                if sargs.len() >= 2 && sargs[1] != 0 {
                    self.mem.store_u64(sargs[1], ns / 1_000_000_000);
                    self.mem.store_u64(sargs[1] + 8, ns % 1_000_000_000);
                    Ok(Some(0))
                } else {
                    Ok(Some(ns))
                }
            }
            "nanosleep" | "mbind" | "futex_wait" | "futex_wake" => Ok(Some(0)),
            "poll" => {
                // Report ready (POLLIN|POLLOUT = 5) for open descriptors / stdin / stdout.
                let fd = sargs.first().copied().unwrap_or(0);
                if fd <= 2 || self.host_files.contains_key(&fd) {
                    Ok(Some(1))
                } else {
                    Ok(Some(0))
                }
            }
            "getpid" => Ok(Some(std::process::id() as u64)),
            _ => Ok(Some(0)),
        }
    }

    fn exec_vector(
        &mut self,
        prog: &str,
        a: u64,
        b: u64,
        c: u64,
        count: u64,
        vargs: &[u64],
    ) -> Result<Option<u64>, MirError> {
        let (kind, steps, strides) = decode_strided_vector_program(prog)
            .map_err(|e| MirError::msg(format!("interpreter: {e}")))?;
        let n = count as usize;
        let stride0 = strides[0];
        let stride1 = strides[1];
        let uses_y = steps
            .iter()
            .any(|s| s.lhs == "y" || s.rhs == "y");

        let eval_lane = |x0: u64, y0: u64| -> Result<u64, MirError> {
            let mut cur = x0;
            let mut temps = [0u64; 16];
            let resolve = |tok: &str, cur: u64, temps: &[u64; 16]| -> u64 {
                match tok {
                    "x" => cur,
                    "y" => y0,
                    "c" => c,
                    _ => {
                        if let Some(rest) = tok.strip_prefix('c')
                            && let Ok(idx) = rest.parse::<usize>()
                            && idx >= 1
                        {
                            return vargs.get(idx - 1).copied().unwrap_or(0);
                        }
                        if let Some(rest) = tok.strip_prefix('t')
                            && let Ok(idx) = rest.parse::<usize>()
                            && idx < temps.len()
                        {
                            return temps[idx];
                        }
                        tok.parse::<i64>().map_or(cur, |v| v as u64)
                    }
                }
            };
            for (si, step) in steps.iter().enumerate() {
                let lhs = if step.lhs.is_empty() {
                    cur
                } else {
                    resolve(&step.lhs, cur, &temps)
                };
                let rhs = resolve(&step.rhs, cur, &temps);
                let out = match step.op.as_str() {
                    "add" => lhs.wrapping_add(rhs),
                    "sub" => lhs.wrapping_sub(rhs),
                    "mul" => lhs.wrapping_mul(rhs),
                    "and" => lhs & rhs,
                    "or" => lhs | rhs,
                    "xor" => lhs ^ rhs,
                    "shl" => lhs << (rhs & 63),
                    "sar" => ((lhs as i64) >> (rhs & 63)) as u64,
                    "andnot" => lhs & !rhs,
                    "fadd" => eval_float_canonical(Opcode::FAdd, lhs, rhs).unwrap_or(0),
                    "fsub" => eval_float_canonical(Opcode::FSub, lhs, rhs).unwrap_or(0),
                    "fmul" => eval_float_canonical(Opcode::FMul, lhs, rhs).unwrap_or(0),
                    "fdiv" => eval_float_canonical(Opcode::FDiv, lhs, rhs).unwrap_or(0),
                    "fsqrt" => eval_float_canonical(Opcode::FSqrt, lhs, 0).unwrap_or(0),
                    other => {
                        return Err(MirError::msg(format!(
                            "interpreter: unsupported lane op {other:?}"
                        )));
                    }
                };
                if si < temps.len() {
                    temps[si] = out;
                }
                cur = out;
            }
            Ok(cur)
        };

        match kind {
            "fill" => {
                for i in 0..n {
                    self.mem.store_u64(a.wrapping_add((i as u64) * 8), c);
                }
                Ok(None)
            }
            "copy" => {
                for i in 0..n {
                    let v = self
                        .mem
                        .load_u64(b.wrapping_add((i as u64).wrapping_mul(stride0).wrapping_mul(8)));
                    self.mem.store_u64(a.wrapping_add((i as u64) * 8), v);
                }
                Ok(None)
            }
            "map" => {
                for i in 0..n {
                    let x0 = self
                        .mem
                        .load_u64(b.wrapping_add((i as u64).wrapping_mul(stride0).wrapping_mul(8)));
                    let y0 = if uses_y {
                        self.mem
                            .load_u64(c.wrapping_add((i as u64).wrapping_mul(stride1).wrapping_mul(8)))
                    } else {
                        0
                    };
                    let out = eval_lane(x0, y0)?;
                    self.mem.store_u64(a.wrapping_add((i as u64) * 8), out);
                }
                Ok(None)
            }
            "reduce-add" | "reduce-xor" | "reduce-or" | "reduce-and" => {
                let mut acc: u64 = match kind {
                    "reduce-and" => u64::MAX,
                    _ => 0,
                };
                for i in 0..n {
                    let x0 = self
                        .mem
                        .load_u64(b.wrapping_add((i as u64).wrapping_mul(stride0).wrapping_mul(8)));
                    let y0 = if uses_y {
                        self.mem
                            .load_u64(c.wrapping_add((i as u64).wrapping_mul(stride1).wrapping_mul(8)))
                    } else {
                        0
                    };
                    let x = eval_lane(x0, y0)?;
                    acc = match kind {
                        "reduce-add" => acc.wrapping_add(x),
                        "reduce-xor" => acc ^ x,
                        "reduce-or" => acc | x,
                        "reduce-and" => acc & x,
                        _ => acc,
                    };
                }
                Ok(Some(acc))
            }
            "fold-fadd" | "fold-fsub" | "fold-fmul" => {
                let fop = match kind {
                    "fold-fadd" => Opcode::FAdd,
                    "fold-fsub" => Opcode::FSub,
                    _ => Opcode::FMul,
                };
                let mut acc = a; // initial accumulator passed in `inst.a`
                for i in 0..n {
                    let x0 = self
                        .mem
                        .load_u64(b.wrapping_add((i as u64).wrapping_mul(stride0).wrapping_mul(8)));
                    let y0 = if uses_y {
                        self.mem
                            .load_u64(c.wrapping_add((i as u64).wrapping_mul(stride1).wrapping_mul(8)))
                    } else {
                        0
                    };
                    let x = eval_lane(x0, y0)?;
                    acc = eval_float_canonical(fop, acc, x).unwrap_or(acc);
                }
                Ok(Some(acc))
            }
            other => Err(MirError::msg(format!(
                "interpreter: unsupported vector kind {other:?}"
            ))),
        }
    }
}

type CallHookFn = fn(&str, usize, &mut [u64]) -> Result<(), MirError>;

/// Runs `m`'s entry function in the fast precompiled MIR interpreter.
pub fn interpret(m: &Module, args: &[u64], fuel: usize) -> Result<Interpretation, MirError> {
    let mut no_hook: Option<CallHookFn> = None;
    interpret_internal(m, args, fuel, false, &mut no_hook)
}

/// Runs an allocated LIR `Module` with strict per-instruction register clobber checking!
pub fn interpret_lir(m: &Module, args: &[u64], fuel: usize) -> Result<Interpretation, MirError> {
    let mut no_hook: Option<CallHookFn> = None;
    interpret_internal(m, args, fuel, true, &mut no_hook)
}

/// Runs `m`'s entry function with a per-call observation hook (for debugger / tracing).
pub fn interpret_with_hook<H>(
    m: &Module,
    args: &[u64],
    fuel: usize,
    hook: H,
) -> Result<Interpretation, MirError>
where
    H: FnMut(&str, usize, &mut [u64]) -> Result<(), MirError>,
{
    let mut opt_hook = Some(hook);
    interpret_internal(m, args, fuel, false, &mut opt_hook)
}

fn interpret_internal<H>(
    m: &Module,
    args: &[u64],
    fuel: usize,
    check_clobbers: bool,
    hook: &mut Option<H>,
) -> Result<Interpretation, MirError>
where
    H: FnMut(&str, usize, &mut [u64]) -> Result<(), MirError>,
{
    let entry_idx = m
        .functions
        .iter()
        .position(|f| f.name == m.entry)
        .or_else(|| (!m.functions.is_empty()).then_some(0))
        .ok_or_else(|| MirError::msg("interpreter: module has no entry function"))?;

    let mut mach = Machine::new(m, args, fuel, check_clobbers);
    let init_args = if m.functions[entry_idx].params.is_empty() {
        SmallVec::new()
    } else {
        SmallVec::from_slice(args)
    };
    let outcome = mach.exec_fn(entry_idx, init_args, 0, hook)?;
    let (exit, trapped) = match outcome {
        ExecOutcome::Return(v) => (v, false),
        ExecOutcome::Exit(code) => (code, is_trap_exit_code(code)),
    };
    Ok(Interpretation {
        exit,
        trapped,
        stdout: mach.stdout,
        stderr: mach.stderr,
        steps: mach.steps,
        inst_steps: mach.inst_steps,
        spawned: mach.spawned,
    })
}
