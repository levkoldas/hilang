//! Shared backend environment, calling-convention helpers, vector program
//! decoding, Linux syscall tables, and error types used across all 5 ISA
//! encoders and lifters.

use std::collections::{BTreeMap, BTreeSet};

use hi_mir::{
    Block, Class, Features, Function, Inst, MirError, Module, Opcode, RegFile, Signature, Target,
    TermKind, Value, decode_vector_program, for_each_term_use, for_each_use,
};
use thiserror::Error;

/// Exit status when arena allocation or thread/stack mapping fails.
pub const ALLOC_TRAP_CODE: u64 = 71;

/// Arena reservation sizing (Linux anonymous `MAP_NORESERVE`).
pub const ARENA_RESERVE: u64 = 1 << 36;
pub const ARENA_MINIMUM: u64 = 4 << 20;
pub const ARENA_BYTES: u64 = 4 << 20;
pub const MMAP_PROT: u64 = 0x3; // PROT_READ | PROT_WRITE
pub const MMAP_FLAGS: u64 = 0x4022; // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
pub const MMAP_ANON_FLAGS: u64 = 0x22; // MAP_PRIVATE | MAP_ANONYMOUS
pub const ALT_STACK_BYTES: u64 = 64 << 10;
pub const THREAD_STACK_BYTES: u64 = 8 << 20;

/// Linux thread/futex constants.
pub const CLONE_FLAGS: u64 =
    0x100 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x40000 | 0x100000 | 0x200000;
pub const CLONE_SET_TLS: u64 = 0x80000;
pub const FUTEX_WAIT: u64 = 0;
pub const FUTEX_WAIT_PRIVATE: u64 = 128;
pub const FUTEX_WAKE_PRIVATE: u64 = 129;

/// Linux exit / signal syscall numbers.
pub const X86_EXIT_GROUP: u64 = 231;
pub const X86_EXIT_THREAD: u64 = 60;
pub const X86_SIGALTSTACK: u64 = 131;
pub const X86_RT_SIGACTION: u64 = 13;
pub const GENERIC_EXIT_GROUP: u64 = 94;
pub const GENERIC_EXIT: u64 = 93;
pub const GENERIC_CLONE: u64 = 220;
pub const GENERIC_FUTEX: u64 = 98;
pub const GENERIC_MMAP: u64 = 222;
pub const GENERIC_SIGALTSTACK: u64 = 132;
pub const GENERIC_RT_SIGACTION: u64 = 134;
pub const SIG_SEGV: u64 = 11;
pub const SIG_BUS: u64 = 7;
pub const SA_ONSTACK: u64 = 0x08000000;
pub const SA_ONSTACK_RESTORER: u64 = 0x0c000000;

/// C ABI thread-local arena record offsets (matching `internal/link`).
pub const X86_ARENA_RECORD: i8 = 0x40;
pub const VARIANT1_ARENA_RECORD: i32 = -32;

/// Runtime and freestanding symbol names.
pub const RT_FLUSH: &str = "hi%flush";
pub const RT_HALT: &str = "hi_halt";
pub const RT_WRITE: &str = "hi_write";
pub const RT_ARENA_START: &str = "__hi_arena_start";
pub const RT_ARENA_END: &str = "__hi_arena_end";

/// Errors produced during native machine-code encoding, decoding, lifting, or
/// control-flow protection validation.
#[derive(Debug, Error)]
pub enum EncodeError {
    #[error("encode: {0}")]
    Encode(String),
    #[error("decode: {0}")]
    Decode(String),
    #[error("validate: {0}")]
    Validate(String),
    #[error("cf-protect: {0}")]
    CfProtect(String),
    #[error(transparent)]
    Mir(#[from] MirError),
}

impl EncodeError {
    pub fn enc(msg: impl Into<String>) -> Self {
        Self::Encode(msg.into())
    }

    pub fn dec(msg: impl Into<String>) -> Self {
        Self::Decode(msg.into())
    }

    pub fn val(msg: impl Into<String>) -> Self {
        Self::Validate(msg.into())
    }

    pub fn cf(msg: impl Into<String>) -> Self {
        Self::CfProtect(msg.into())
    }
}

/// Returns `true` for runtime helper functions (`hi%*`).
#[inline]
pub fn is_runtime_function(name: &str) -> bool {
    name.starts_with("hi%")
}

/// Rounds `v` up to a multiple of 16.
#[inline]
pub const fn align16(v: usize) -> usize {
    (v + 15) & !15
}

/// Shared read-only compilation environment derived from a [`Module`].
#[derive(Debug, Clone)]
pub struct ModuleEnv {
    pub cpu: Features,
    pub heap: bool,
    pub profile_bytes: usize,
    pub freestanding: bool,
    pub thread_areas: bool,
    pub flush: bool,
    pub sigs: BTreeMap<String, Signature>,
    pub indirect: BTreeSet<String>,
    pub external: BTreeMap<String, Signature>,
    pub data_syms: BTreeSet<String>,
}

impl ModuleEnv {
    pub fn from_module(m: &Module) -> Self {
        let mut sigs = m.signatures();
        if m.freestanding {
            sigs.entry(RT_HALT.to_owned()).or_insert_with(|| Signature {
                params: vec![Class::Int],
                result: Class::Int,
                c: None,
            });
            sigs.entry(RT_WRITE.to_owned())
                .or_insert_with(|| Signature {
                    params: vec![Class::Int, Class::Int, Class::Int],
                    result: Class::Int,
                    c: None,
                });
        }
        let indirect = address_taken(m);
        let mut data_syms = BTreeSet::new();
        for s in &m.rodata.syms {
            data_syms.insert(s.name.clone());
        }
        for s in &m.rodata.bss {
            data_syms.insert(s.name.clone());
        }
        if m.freestanding {
            data_syms.insert(RT_ARENA_START.to_owned());
            data_syms.insert(RT_ARENA_END.to_owned());
        }
        if m.c_runtime {
            for sym in [
                "__hi_tls_area",
                "__hi_tls_area_end",
                "__hi_tls_block",
                "__hi_tls_tp",
                "__hi_tls_image",
                "__hi_tls_image_end",
            ] {
                data_syms.insert(sym.to_owned());
            }
        }
        Self {
            cpu: m.cpu,
            heap: m.heap,
            profile_bytes: m.profile_bytes,
            freestanding: m.freestanding,
            thread_areas: m.c_runtime && !m.freestanding,
            flush: m.flushes_output(),
            sigs,
            indirect,
            external: m.external.clone(),
            data_syms,
        }
    }

    pub fn has_link_data(&self, sym: &str) -> bool {
        self.data_syms.contains(sym)
    }

    pub fn extern_sig(&self, name: &str) -> Option<&Signature> {
        self.external.get(name).or_else(|| {
            if self.freestanding && (name == RT_HALT || name == RT_WRITE) {
                self.sigs.get(name)
            } else {
                None
            }
        })
    }
}

/// Set of functions that may be entered indirectly: exports, interrupt
/// handlers, and targets of `Opcode::FuncAddr`.
pub fn address_taken(m: &Module) -> BTreeSet<String> {
    let mut taken = BTreeSet::new();
    for name in &m.exports {
        taken.insert(name.clone());
    }
    for intr in &m.interrupts {
        taken.insert(intr.func.clone());
    }
    for f in &m.functions {
        for b in &f.blocks {
            for inst in &b.insts {
                if inst.op == Opcode::FuncAddr {
                    taken.insert(inst.target.clone());
                }
            }
        }
    }
    taken
}

/// Returns `true` for direct or indirect call opcodes.
#[inline]
pub const fn is_call_op(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::CallIndirect)
}

/// Parses an `Opcode::CallIndirect` target string (`"(int, float) -> int"` or
/// with a trailing effect row `" ! {alloc}"`).
pub fn parse_indirect_sig(text: &str) -> Result<Signature, EncodeError> {
    let head = text.split_once(" ! {").map_or(text, |(h, _)| h);
    Signature::parse_sig_text(head).map_err(|e| EncodeError::enc(e.to_string()))
}

/// Returns the calling signature of a direct or indirect call instruction.
pub fn call_sig(sigs: &BTreeMap<String, Signature>, inst: &Inst) -> Option<Signature> {
    if inst.op == Opcode::CallIndirect {
        parse_indirect_sig(&inst.target).ok()
    } else {
        sigs.get(&inst.target).cloned()
    }
}

/// Returns the tail call instruction ending `b`, if `b` returns its result
/// directly.
pub fn tail_call(b: &Block) -> Option<&Inst> {
    if b.term.kind != TermKind::Return || b.insts.is_empty() {
        return None;
    }
    let last = b.insts.last()?;
    if !is_call_op(last.op) {
        return None;
    }
    if b.term.value == last.dst || b.term.value.is_none() {
        Some(last)
    } else {
        None
    }
}

/// Reports whether `b` ends in a tail call that `func` lowers as a tail jump.
pub fn is_tail_jump(
    func: &Function,
    is_entry: bool,
    sigs: &BTreeMap<String, Signature>,
    b: &Block,
) -> bool {
    let Some(tc) = tail_call(b) else {
        return false;
    };
    if is_entry || func.c.is_some() {
        return false;
    }
    let Some(sig) = call_sig(sigs, tc) else {
        return false;
    };
    sig.c.is_none() && sig.result == func.result
}

/// Reports whether `func` makes a non-tail call that overwrites the link
/// register (AArch64 `x30`, RISC-V `ra`).
pub fn overwrites_link(
    func: &Function,
    is_entry: bool,
    freestanding: bool,
    sigs: &BTreeMap<String, Signature>,
) -> bool {
    for b in &func.blocks {
        let tj = is_tail_jump(func, is_entry, sigs, b);
        for (ii, inst) in b.insts.iter().enumerate() {
            if is_call_op(inst.op) {
                if ii + 1 != b.insts.len() || !tj {
                    return true;
                }
            } else if inst.op == Opcode::Sys && freestanding {
                return true;
            }
        }
    }
    false
}

/// Reports whether `func` contains any call, spawn, or join (disallowing the
/// System V x86-64 red zone).
pub fn function_has_calls(func: &Function) -> bool {
    for b in &func.blocks {
        for inst in &b.insts {
            if is_call_op(inst.op) || matches!(inst.op, Opcode::Spawn | Opcode::Join) {
                return true;
            }
        }
    }
    false
}

/// Number of `Opcode::LoadParam` instructions at the start of the entry block.
pub fn param_head(b: &Block) -> usize {
    b.insts
        .iter()
        .take_while(|i| i.op == Opcode::LoadParam)
        .count()
}

/// Maximum outgoing stack-argument bytes needed by any call in `func`.
pub fn outgoing_bytes(func: &Function, rf: &RegFile, sigs: &BTreeMap<String, Signature>) -> usize {
    let mut n = 0usize;
    for b in &func.blocks {
        for inst in &b.insts {
            if !is_call_op(inst.op) {
                continue;
            }
            if let Some(sig) = call_sig(sigs, inst) {
                n = n.max(rf.stack_args(&sig)).max(rf.popped(&sig));
            }
        }
    }
    8 * n
}

/// Bytes required for all `Value::StackSlot` spill slots in `func`.
pub fn spill_bytes(func: &Function) -> usize {
    let mut max_slot: i64 = -8;
    let mut visit = |v: Value| {
        if let Value::StackSlot(off) = v {
            max_slot = max_slot.max(off as i64);
        }
    };
    for b in &func.blocks {
        for inst in &b.insts {
            visit(inst.dst);
            for_each_use(inst, &mut visit);
        }
        for_each_term_use(&b.term, &mut visit);
    }
    (max_slot + 8) as usize
}

/// Lists all register colors in `callee_mask` written by any instruction in `func`.
pub fn saved_callee(func: &Function, callee_mask: u64) -> Vec<u32> {
    let mut written = 0u64;
    for b in &func.blocks {
        for inst in &b.insts {
            if let Value::VReg(id) = inst.dst
                && id < 64
            {
                written |= 1u64 << id;
            }
        }
    }
    let mut out = Vec::new();
    let mut m = written & callee_mask;
    while m != 0 {
        let r = m.trailing_zeros();
        out.push(r);
        m &= m - 1;
    }
    out
}

/// Arena register colors handed over across C ABI boundaries.
pub fn c_arena_colors(target: Target, heap: bool, profile: bool) -> Vec<u32> {
    if !heap {
        return Vec::new();
    }
    let mut regs = match target {
        Target::AArch64 => vec![28, 27, 26],
        Target::RiscV64 => vec![27, 26, 25],
        _ => vec![15, 14, 13],
    };
    if !profile {
        regs.truncate(2);
    }
    regs
}

/// Ordered function indices placing `m.entry` first when present.
pub fn function_layout_order(m: &Module) -> Vec<usize> {
    let mut order = Vec::with_capacity(m.functions.len());
    if !m.entry.is_empty()
        && let Some(ei) = m.functions.iter().position(|f| f.name == m.entry)
    {
        order.push(ei);
        for i in 0..m.functions.len() {
            if i != ei {
                order.push(i);
            }
        }
        return order;
    }
    (0..m.functions.len()).collect()
}

// ---------------------------------------------------------------------------
// Linux Syscall Table (x86-64 + Generic AArch64 / RISC-V)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct SysArg {
    /// Index into `inst.args`, or `-1` for a fixed constant.
    pub operand: i32,
    pub value: u64,
}

#[derive(Debug, Clone)]
pub struct LinuxSys {
    pub number: u64,
    pub args: Vec<SysArg>,
}

const AT_FDCWD: u64 = (-100i64) as u64;
const O_CREATE_FLAGS: u64 = 0x241;
const O_APPEND_FLAGS: u64 = 0x441;
const CREATE_MODE: u64 = 0o644;
const MKDIR_MODE: u64 = 0o777;
const O_DIRECTORY: u64 = 0x10000;
const O_DIRECTORY_AARCH64: u64 = 0x4000;
const AT_REMOVEDIR: u64 = 0x200;
const STATX_BASIC: u64 = 0x7ff;
const MPOL_PREFERRED: u64 = 1;
const MPOL_MF_MOVE: u64 = 2;
const MBIND_MAX_NODE: u64 = 65;
const POLL_ONE: u64 = 1;
const POLL_SIGSET_SIZE: u64 = 8;

pub fn linux_syscall(kind: &str, target: Target) -> Result<LinuxSys, EncodeError> {
    let (x86_num, gen_num) = match kind {
        "write" => (1, 64),
        "read" => (0, 63),
        "open" => (257, 56),
        "close" => (3, 57),
        "create" => (257, 56),
        "mbind" => (237, 235),
        "poll" => (271, 73),
        "append" => (257, 56),
        "opendir" => (257, 56),
        "unlink" => (263, 35),
        "rmdir" => (263, 35),
        "mkdir" => (258, 34),
        "rename" => (316, 276),
        "statx" => (332, 291),
        "getdents" => (217, 61),
        "clock_gettime" => (228, 113),
        "nanosleep" => (35, 101),
        "futex_wait" => (202, 98),
        "futex_wake" => (202, 98),
        _ => return Err(EncodeError::enc(format!("unknown system call {kind:?}"))),
    };
    let number = match target {
        Target::AArch64 | Target::RiscV64 => gen_num,
        _ => x86_num,
    };
    let op = |i: i32| SysArg {
        operand: i,
        value: 0,
    };
    let c = |v: u64| SysArg {
        operand: -1,
        value: v,
    };
    let args = match kind {
        "open" => vec![c(AT_FDCWD), op(0), c(0), c(0)],
        "create" => vec![c(AT_FDCWD), op(0), c(O_CREATE_FLAGS), c(CREATE_MODE)],
        "close" => vec![op(0)],
        "mbind" => vec![
            op(0),
            op(1),
            c(MPOL_PREFERRED),
            op(2),
            c(MBIND_MAX_NODE),
            c(MPOL_MF_MOVE),
        ],
        "poll" => vec![op(0), c(POLL_ONE), op(1), c(0), c(POLL_SIGSET_SIZE)],
        "append" => vec![c(AT_FDCWD), op(0), c(O_APPEND_FLAGS), c(CREATE_MODE)],
        "opendir" => {
            let flags = if target == Target::AArch64 {
                O_DIRECTORY_AARCH64
            } else {
                O_DIRECTORY
            };
            vec![c(AT_FDCWD), op(0), c(flags), c(0)]
        }
        "unlink" => vec![c(AT_FDCWD), op(0), c(0)],
        "rmdir" => vec![c(AT_FDCWD), op(0), c(AT_REMOVEDIR)],
        "mkdir" => vec![c(AT_FDCWD), op(0), c(MKDIR_MODE)],
        "rename" => vec![c(AT_FDCWD), op(0), c(AT_FDCWD), op(2), c(0)],
        "statx" => vec![c(AT_FDCWD), op(0), c(0), c(STATX_BASIC), op(2)],
        "clock_gettime" => vec![op(0), op(1)],
        "nanosleep" => vec![op(0), op(0)],
        "futex_wait" => vec![op(0), c(FUTEX_WAIT_PRIVATE), op(1), c(0)],
        "futex_wake" => vec![op(0), c(FUTEX_WAKE_PRIVATE), c(1)],
        _ => vec![op(0), op(1), op(2)], // write, read, getdents
    };
    Ok(LinuxSys { number, args })
}

// ---------------------------------------------------------------------------
// Unified Vector Program Decoder (supports hi-mir & Go lane syntax)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VecStep {
    pub op: String,
    pub shift: u64,
    pub a: String,
    pub b: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VecProg {
    pub kind: String,
    pub steps: Vec<VecStep>,
    pub strides: [u64; 2],
}

impl VecProg {
    pub fn reduction(&self) -> Option<&str> {
        self.kind.strip_prefix("reduce-")
    }

    pub fn fold(&self) -> Option<&str> {
        self.kind.strip_prefix("fold-")
    }

    pub fn uses_c(&self) -> bool {
        self.kind == "fill" || self.steps.iter().any(|s| s.a == "c" || s.b == "c")
    }

    pub fn uses_y(&self) -> bool {
        self.steps.iter().any(|s| s.a == "y" || s.b == "y")
    }
}

pub fn reduce_identity(red: &str) -> u64 {
    match red {
        "and" => u64::MAX,
        _ => 0,
    }
}

/// Parses an invariant name `"c1"`, `"c2"`, ... into its 0-based `inst.args` index.
pub fn vector_arg_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix('c')?;
    let n: usize = rest.parse().ok()?;
    n.checked_sub(1)
}

/// Parses an `Opcode::Vector` target string (e.g. `"copy"`, `"fill"`,
/// `"reduce-add:x"`, `"reduce-xor:shl x 3"`, `"map:add x c"`, `"fold-fadd:fmul x y"`).
pub fn parse_vector_program(prog: &str) -> Result<VecProg, EncodeError> {
    // Handle optional strided suffix `[s0]` or `[s0,s1]` on kind before `:`.
    let (clean_prog, strides) = if let Some((head, tail)) = prog.split_once(':') {
        if let Some((k, rest)) = head.split_once('[')
            && let Some(inner) = rest.strip_suffix(']')
        {
            let mut st = [1u64; 2];
            for (i, p) in inner.split(',').enumerate() {
                if i < 2 {
                    st[i] = p
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| EncodeError::enc(format!("bad vector stride in {prog:?}")))?;
                }
            }
            (format!("{k}:{tail}"), st)
        } else {
            (prog.to_owned(), [1, 1])
        }
    } else {
        (prog.to_owned(), [1, 1])
    };

    let (kind, raw_steps) = decode_vector_program(&clean_prog).map_err(EncodeError::enc)?;
    let mut steps = Vec::with_capacity(raw_steps.len());
    for st in raw_steps {
        // Handle both `shl x 3` (hi-mir) and `shl3 x` (Go)
        if let Some(rest) = st.op.strip_prefix("shl")
            && !rest.is_empty()
            && let Ok(sh) = rest.parse::<u64>()
        {
            steps.push(VecStep {
                op: "shl".to_owned(),
                shift: sh & 63,
                a: st.lhs,
                b: String::new(),
            });
            continue;
        }
        if let Some(rest) = st.op.strip_prefix("sar")
            && !rest.is_empty()
            && let Ok(sh) = rest.parse::<u64>()
        {
            steps.push(VecStep {
                op: "sar".to_owned(),
                shift: sh & 63,
                a: st.lhs,
                b: String::new(),
            });
            continue;
        }
        if matches!(st.op.as_str(), "shl" | "sar") {
            let shift = st
                .rhs
                .parse::<u64>()
                .map_err(|_| EncodeError::enc(format!("non-constant vector shift in {prog:?}")))?;
            steps.push(VecStep {
                op: st.op,
                shift: shift & 63,
                a: st.lhs,
                b: String::new(),
            });
            continue;
        }
        steps.push(VecStep {
            op: st.op,
            shift: 0,
            a: st.lhs,
            b: st.rhs,
        });
    }
    Ok(VecProg {
        kind: kind.to_owned(),
        steps,
        strides,
    })
}
