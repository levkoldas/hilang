//! Core MIR/LIR intermediate representation types, target/CPU descriptors,
//! calling conventions, object/debug containers, optimization reports, and
//! validation records.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use bitflags::bitflags;
use hi_base::Span;
use hi_cert::Claim;
use hi_hash::Hash;
use smallvec::SmallVec;
use thiserror::Error;

/// Highest supported optimization level.
pub const MAX_OPT: u8 = 4;

/// Exit codes for runtime traps.
pub const ARGUMENT_EXIT_CODE: u64 = 64;
pub const TRAP_EXIT_CODE: u64 = 70;
pub const ARENA_TRAP_EXIT_CODE: u64 = 71;
pub const CHANNEL_FULL_EXIT_CODE: u64 = 72;
pub const CHANNEL_EMPTY_EXIT_CODE: u64 = 73;
pub const OVERFLOW_EXIT_CODE: u64 = 74;
pub const STACK_OVERFLOW_EXIT_CODE: u64 = 75;
pub const DIV_ZERO_EXIT_CODE: u64 = 76;
pub const GENERATION_EXIT_CODE: u64 = 79;
pub const UNCAUGHT_STRING_EXIT_CODE: u64 = 1;

/// Returns true if `code` is any C2 runtime trap exit code (70..=79).
#[inline]
pub const fn is_trap_exit_code(code: u64) -> bool {
    code >= TRAP_EXIT_CODE && code <= GENERATION_EXIT_CODE
}

/// Fence kind for device/MMIO memory ordering.
pub const FENCE_IO: &str = "io";

/// Atomic operation names for `Opcode::Atomic`.
pub const ATOMIC_GET: &str = "get";
pub const ATOMIC_SET: &str = "set";
pub const ATOMIC_ADD: &str = "add";
pub const ATOMIC_CAS: &str = "cas";

/// Stage identifiers recorded in [`PassValidation`].
pub const STAGE_BUILD: &str = "build";
pub const STAGE_AEGRAPH: &str = "aegraph";
pub const STAGE_VECTOR: &str = "vectorize";
pub const STAGE_CFG: &str = "cfg";
pub const STAGE_SCCP: &str = "sccp";
pub const STAGE_RANGES: &str = "ranges";
pub const STAGE_MEMORY: &str = "memory";
pub const STAGE_INDVARS: &str = "indvars";
pub const STAGE_UNROLL: &str = "unroll";
pub const STAGE_DCE: &str = "dce";
pub const STAGE_CALLS: &str = "calls";
pub const STAGE_INLINE: &str = "inline";
pub const STAGE_SUPEROPT: &str = "superopt";
pub const STAGE_AND_NOT: &str = "andnot";
pub const STAGE_TEST_BRANCH: &str = "test-branch";
pub const STAGE_OVERFLOW: &str = "overflow";
pub const STAGE_TAIL_CALLS: &str = "tail-calls";
pub const STAGE_BPF_STACK: &str = "bpf-stack";
pub const STAGE_CALL_SUMMARY: &str = "call-summary";
pub const STAGE_REGIONS: &str = "regions";
pub const STAGE_LOWER: &str = "lower";
pub const STAGE_REGALLOC: &str = "regalloc";
pub const STAGE_SCHEDULE: &str = "schedule";
pub const STAGE_ENCODE: &str = "encode";
pub const STAGE_LAYOUT: &str = "layout";
pub const STAGE_PIPELINE: &str = "pipeline";

pub const STAGE_CT: &str = "ct";
pub const STAGE_CF_PROTECT: &str = "cf-protect";
pub const STAGE_FLOW: &str = "flow";
pub const STAGE_NO_ALLOC: &str = "noalloc";
pub const STAGE_SIZE: &str = "size";
pub const STAGE_TYPES: &str = "types";
pub const STAGE_SSA: &str = "ssa";
pub const STAGE_LIR: &str = "lir";

pub const STAGE_RECLAIM_DROP: &str = "reclaim-drop";
pub const STAGE_RECLAIM_REGION: &str = "reclaim-region";
pub const STAGE_RECLAIM_ALIGN: &str = "reclaim-align";
pub const STAGE_RECLAIM_IMPLICIT: &str = "reclaim-implicit";

pub const RECLAIM_STAGES: &[&str] = &[
    STAGE_RECLAIM_DROP,
    STAGE_RECLAIM_REGION,
    STAGE_RECLAIM_ALIGN,
    STAGE_RECLAIM_IMPLICIT,
];

/// Claim relation identifiers used by `hi-mir` checkers.
pub const REL_CHECKED: &str = "checked";
pub const REL_FOLD: &str = "fold";
pub const REL_RING: &str = "ring";
pub const REL_BDD: &str = "bdd";
pub const REL_MAGIC_DIVISION: &str = "magic-division";
pub const REL_TENSOR_EQUAL: &str = "tensor-equal";
pub const REL_VALUE_GRAPH: &str = "value-graph";
pub const REL_MACHINE_VALUE_GRAPH: &str = "machine-value-graph";
pub const REL_EQUATIONS: &str = "equations";
pub const REL_RANGES: &str = "ranges";
pub const REL_BLOCK_ORDER: &str = "block-order";
pub const REL_CALL_SUMMARY: &str = "call-summary";
pub const REL_CONST_RESULT: &str = "constant-result";
pub const REL_REFERENCE: &str = "reference-lowering";
pub const REL_OVERFLOW: &str = "overflow-lowering";
pub const REL_BPF_STACK: &str = "bpf-stack";
pub const REL_WITNESS: &str = "witness";

/// Stages that execute at every optimization level.
pub const ALWAYS_STAGES: &[&str] = &[
    STAGE_BUILD,
    STAGE_TAIL_CALLS,
    STAGE_FLOW,
    STAGE_CT,
    STAGE_NO_ALLOC,
    STAGE_BPF_STACK,
    STAGE_AND_NOT,
    STAGE_OVERFLOW,
    STAGE_SSA,
    STAGE_TYPES,
    STAGE_REGIONS,
    STAGE_RECLAIM_DROP,
    STAGE_RECLAIM_REGION,
    STAGE_RECLAIM_ALIGN,
    STAGE_RECLAIM_IMPLICIT,
    STAGE_TEST_BRANCH,
    STAGE_LOWER,
    STAGE_LAYOUT,
    STAGE_REGALLOC,
    STAGE_SIZE,
    STAGE_LIR,
    STAGE_ENCODE,
    STAGE_CF_PROTECT,
];

/// Optimization stages run when `opt >= 1`.
pub const OPTIMIZE_STAGES: &[&str] = &[
    STAGE_CFG,
    STAGE_VECTOR,
    STAGE_SCCP,
    STAGE_RANGES,
    STAGE_MEMORY,
    STAGE_AEGRAPH,
    STAGE_CALLS,
    STAGE_INDVARS,
    STAGE_UNROLL,
    STAGE_DCE,
    STAGE_INLINE,
    STAGE_PIPELINE,
    STAGE_SCHEDULE,
    STAGE_CALL_SUMMARY,
];

/// Returns the list of pipeline stages active at optimization level `opt`.
pub fn stages_at(opt: u8) -> Vec<&'static str> {
    let mut out = ALWAYS_STAGES.to_vec();
    if opt >= 1 {
        out.extend_from_slice(OPTIMIZE_STAGES);
    }
    if opt >= 3 {
        out.push(STAGE_SUPEROPT);
    }
    out
}

/// Reports whether `stage` is scheduled to run at optimization level `opt`.
pub fn stage_runs(opt: u8, stage: &str) -> bool {
    ALWAYS_STAGES.contains(&stage)
        || (opt >= 1 && OPTIMIZE_STAGES.contains(&stage))
        || (opt >= 3 && stage == STAGE_SUPEROPT)
}

/// Error returned by MIR lowering, verification, optimization, register
/// allocation, validation, or interpretation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MirError {
    #[error("{0}")]
    Message(String),
    #[error("backend: ssa: {func}/{block}: {msg}")]
    Ssa {
        func: String,
        block: String,
        msg: String,
    },
    #[error("backend: types: {func}/{block}: {msg}")]
    Type {
        func: String,
        block: String,
        msg: String,
    },
    #[error("backend: validate: {func}/{block}: {msg}")]
    Validate {
        func: String,
        block: String,
        msg: String,
    },
    #[error("backend: regalloc check {func}: block {block}: {msg}")]
    RegAllocCheck {
        func: String,
        block: String,
        msg: String,
    },
    #[error("backend: fuel exhausted")]
    FuelExhausted,
    #[error("backend: program trapped with code {0}")]
    Trap(u64),
    #[error("backend: kernel error: {0}")]
    Kernel(String),
}

impl MirError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }
}

impl From<hi_kernel::KernelError> for MirError {
    fn from(e: hi_kernel::KernelError) -> Self {
        Self::Kernel(e.to_string())
    }
}

/// Supported backend target architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum Target {
    #[default]
    X86_64 = 0,
    AArch64 = 1,
    RiscV64 = 2,
    Bpf = 3,
    Wasm32 = 4,
    Wasm64 = 5,
}

impl Target {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "aarch64",
            Self::RiscV64 => "riscv64",
            Self::Bpf => "bpf",
            Self::Wasm32 => "wasm32",
            Self::Wasm64 => "wasm64",
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

bitflags! {
    /// Target CPU instruction-set extension flags (all 15 supported extensions).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Features: u64 {
        // x86-64
        const POPCNT  = 1 << 0;
        const LZCNT   = 1 << 1;
        const BMI1    = 1 << 2;
        const BMI2    = 1 << 3;
        const AVX2    = 1 << 4;
        // AArch64
        const LSE     = 1 << 5;
        const CSSC    = 1 << 6;
        // RISC-V
        const ZBA     = 1 << 7;
        const ZBB     = 1 << 8;
        const ZICOND  = 1 << 9;
        // x86-64 CET
        const IBT     = 1 << 10;
        const SHSTK   = 1 << 11;
        // RISC-V prefetch & vector
        const ZICBOP  = 1 << 12;
        const V       = 1 << 13;
        // Wasm threads
        const THREADS = 1 << 14;
    }
}

/// Compact MIR/LIR operand representation (16 bytes, `Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Value {
    #[default]
    None,
    /// Virtual register ID before register allocation, or physical register
    /// color after register allocation.
    VReg(u32),
    /// 64-bit immediate constant (two's complement integer or IEEE-754 bits).
    Imm(u64),
    /// 8-byte-aligned spill slot byte offset in the stack frame (LIR only).
    StackSlot(u32),
}

impl Value {
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub const fn is_vreg(self) -> bool {
        matches!(self, Self::VReg(_))
    }

    #[inline]
    pub const fn is_imm(self) -> bool {
        matches!(self, Self::Imm(_))
    }

    #[inline]
    pub const fn is_stack_slot(self) -> bool {
        matches!(self, Self::StackSlot(_))
    }

    #[inline]
    pub const fn as_vreg(self) -> Option<u32> {
        match self {
            Self::VReg(id) => Some(id),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_imm(self) -> Option<u64> {
        match self {
            Self::Imm(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_stack_slot(self) -> Option<u32> {
        match self {
            Self::StackSlot(off) => Some(off),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("_"),
            Self::VReg(id) => write!(f, "v{id}"),
            Self::Imm(v) => write!(f, "#{}", *v as i64),
            Self::StackSlot(off) => write!(f, "[sp+{off}]"),
        }
    }
}

/// Target-independent MIR/LIR opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum Opcode {
    #[default]
    Mov = 0,
    Add,
    Sub,
    Mul,
    MulHi,
    UMulHi,
    Div,
    Mod,
    And,
    Or,
    Xor,
    Shl,
    Sar,
    SetEq,
    SetNe,
    SetLt,
    SetLe,
    SetGt,
    SetGe,
    Select,
    Call,
    Argv,
    LoadParam,
    Phi,
    Alloc,
    Load,
    Store,
    HeapMark,
    HeapReset,
    StoreByte,
    LoadByte,
    Sys,
    ProfileBase,
    Atomic,
    Spawn,
    Join,
    Fence,
    Vector,
    FAdd,
    FSub,
    FMul,
    FDiv,
    FSqrt,
    FEq,
    FNe,
    FLt,
    FLe,
    IntToFloat,
    FloatToInt,
    Popcnt,
    Clz,
    Ctz,
    AndNot,
    RegionEnter,
    RegionExit,
    FreeTop,
    AddChecked,
    SubChecked,
    MulChecked,
    DataAddr,
    Prefetch,
    MMIORead,
    MMIOWrite,
    FuncAddr,
    CallIndirect,
    FrameLoad,
    FrameStore,
    FrameAddr,
    BlockLoad,
    BlockStore,
}

impl Opcode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mov => "mov",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::MulHi => "mulhi",
            Self::UMulHi => "umulhi",
            Self::Div => "div",
            Self::Mod => "mod",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::Sar => "sar",
            Self::SetEq => "seteq",
            Self::SetNe => "setne",
            Self::SetLt => "setlt",
            Self::SetLe => "setle",
            Self::SetGt => "setgt",
            Self::SetGe => "setge",
            Self::Select => "select",
            Self::Call => "call",
            Self::Argv => "argv",
            Self::LoadParam => "param",
            Self::Phi => "phi",
            Self::Alloc => "alloc",
            Self::Load => "load",
            Self::Store => "store",
            Self::HeapMark => "heapmark",
            Self::HeapReset => "heapreset",
            Self::StoreByte => "storeb",
            Self::LoadByte => "loadb",
            Self::Sys => "sys",
            Self::ProfileBase => "profbase",
            Self::Atomic => "atomic",
            Self::Spawn => "spawn",
            Self::Join => "join",
            Self::Fence => "fence",
            Self::Vector => "vector",
            Self::FAdd => "fadd",
            Self::FSub => "fsub",
            Self::FMul => "fmul",
            Self::FDiv => "fdiv",
            Self::FSqrt => "fsqrt",
            Self::FEq => "feq",
            Self::FNe => "fne",
            Self::FLt => "flt",
            Self::FLe => "fle",
            Self::IntToFloat => "itof",
            Self::FloatToInt => "ftoi",
            Self::Popcnt => "popcnt",
            Self::Clz => "clz",
            Self::Ctz => "ctz",
            Self::AndNot => "andn",
            Self::RegionEnter => "region.enter",
            Self::RegionExit => "region.exit",
            Self::FreeTop => "freetop",
            Self::AddChecked => "addck",
            Self::SubChecked => "subck",
            Self::MulChecked => "mulck",
            Self::DataAddr => "dataaddr",
            Self::Prefetch => "prefetch",
            Self::MMIORead => "mmio.read",
            Self::MMIOWrite => "mmio.write",
            Self::FuncAddr => "funcaddr",
            Self::CallIndirect => "calli",
            Self::FrameLoad => "frameload",
            Self::FrameStore => "framestore",
            Self::FrameAddr => "frameaddr",
            Self::BlockLoad => "blockload",
            Self::BlockStore => "blockstore",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "mov" => Self::Mov,
            "add" => Self::Add,
            "sub" => Self::Sub,
            "mul" => Self::Mul,
            "mulhi" => Self::MulHi,
            "umulhi" => Self::UMulHi,
            "div" => Self::Div,
            "mod" => Self::Mod,
            "and" => Self::And,
            "or" => Self::Or,
            "xor" => Self::Xor,
            "shl" => Self::Shl,
            "sar" => Self::Sar,
            "seteq" => Self::SetEq,
            "setne" => Self::SetNe,
            "setlt" => Self::SetLt,
            "setle" => Self::SetLe,
            "setgt" => Self::SetGt,
            "setge" => Self::SetGe,
            "select" => Self::Select,
            "call" => Self::Call,
            "argv" => Self::Argv,
            "param" => Self::LoadParam,
            "phi" => Self::Phi,
            "alloc" => Self::Alloc,
            "load" => Self::Load,
            "store" => Self::Store,
            "heapmark" => Self::HeapMark,
            "heapreset" => Self::HeapReset,
            "storeb" => Self::StoreByte,
            "loadb" => Self::LoadByte,
            "sys" => Self::Sys,
            "profbase" => Self::ProfileBase,
            "atomic" => Self::Atomic,
            "spawn" => Self::Spawn,
            "join" => Self::Join,
            "fence" => Self::Fence,
            "vector" => Self::Vector,
            "fadd" => Self::FAdd,
            "fsub" => Self::FSub,
            "fmul" => Self::FMul,
            "fdiv" => Self::FDiv,
            "fsqrt" => Self::FSqrt,
            "feq" => Self::FEq,
            "fne" => Self::FNe,
            "flt" => Self::FLt,
            "fle" => Self::FLe,
            "itof" => Self::IntToFloat,
            "ftoi" => Self::FloatToInt,
            "popcnt" => Self::Popcnt,
            "clz" => Self::Clz,
            "ctz" => Self::Ctz,
            "andn" => Self::AndNot,
            "region.enter" => Self::RegionEnter,
            "region.exit" => Self::RegionExit,
            "freetop" => Self::FreeTop,
            "addck" => Self::AddChecked,
            "subck" => Self::SubChecked,
            "mulck" => Self::MulChecked,
            "dataaddr" => Self::DataAddr,
            "prefetch" => Self::Prefetch,
            "mmio.read" => Self::MMIORead,
            "mmio.write" => Self::MMIOWrite,
            "funcaddr" => Self::FuncAddr,
            "calli" => Self::CallIndirect,
            "frameload" => Self::FrameLoad,
            "framestore" => Self::FrameStore,
            "frameaddr" => Self::FrameAddr,
            "blockload" => Self::BlockLoad,
            "blockstore" => Self::BlockStore,
            _ => return None,
        })
    }
}

impl fmt::Display for Opcode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Conditional branch / select predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum Cond {
    #[default]
    NZ = 0,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    TestZ,
    TestNZ,
}

impl Cond {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NZ => "nz",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::TestZ => "tz",
            Self::TestNZ => "tnz",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "nz" => Self::NZ,
            "eq" => Self::Eq,
            "ne" => Self::Ne,
            "lt" => Self::Lt,
            "le" => Self::Le,
            "gt" => Self::Gt,
            "ge" => Self::Ge,
            "tz" => Self::TestZ,
            "tnz" => Self::TestNZ,
            _ => return None,
        })
    }

    /// Returns the negated predicate, or `None` for [`Cond::NZ`] (swap targets instead).
    pub const fn inverse(self) -> Option<Self> {
        Some(match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::TestZ => Self::TestNZ,
            Self::TestNZ => Self::TestZ,
            Self::NZ => return None,
        })
    }

    /// Returns `p` such that `(b p a) == (a self b)`.
    pub const fn swapped(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            other => other,
        }
    }

    /// Evaluates the predicate on concrete 64-bit operands.
    #[inline]
    pub const fn holds(self, a: u64, b: u64) -> bool {
        match self {
            Self::NZ => a != 0,
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => (a as i64) < (b as i64),
            Self::Le => (a as i64) <= (b as i64),
            Self::Gt => (a as i64) > (b as i64),
            Self::Ge => (a as i64) >= (b as i64),
            Self::TestZ => (a & b) == 0,
            Self::TestNZ => (a & b) != 0,
        }
    }

    /// Maps a set-on-compare opcode to its [`Cond`].
    pub const fn of_set_op(op: Opcode) -> Option<Self> {
        Some(match op {
            Opcode::SetEq => Self::Eq,
            Opcode::SetNe => Self::Ne,
            Opcode::SetLt => Self::Lt,
            Opcode::SetLe => Self::Le,
            Opcode::SetGt => Self::Gt,
            Opcode::SetGe => Self::Ge,
            _ => return None,
        })
    }

    /// Maps a comparison predicate back to its set-on-compare opcode.
    pub const fn to_set_op(self) -> Option<Opcode> {
        Some(match self {
            Self::Eq => Opcode::SetEq,
            Self::Ne => Opcode::SetNe,
            Self::Lt => Opcode::SetLt,
            Self::Le => Opcode::SetLe,
            Self::Gt => Opcode::SetGt,
            Self::Ge => Opcode::SetGe,
            _ => return None,
        })
    }
}

impl fmt::Display for Cond {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Incoming predecessor value for an SSA `Opcode::Phi`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PhiArg {
    pub pred: String,
    pub value: Value,
}

/// Compact MIR/LIR instruction. Uses `SmallVec<[Value; 4]>` for call/vector
/// arguments and `Option<Box<Vec<PhiArg>>>` so non-phi instructions stay lean.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub op: Opcode,
    pub cmp: Cond,
    pub dst: Value,
    pub a: Value,
    pub b: Value,
    pub c: Value,
    pub d: Value,
    pub target: String,
    pub args: SmallVec<[Value; 4]>,
    pub phi: Option<Box<Vec<PhiArg>>>,
    /// Source span table index (1-based; 0 means none).
    pub pos: i32,
    /// Inlined call-site scope index (1-based into `Function::inlines`; 0 means own code).
    pub scope: i32,
}

impl Default for Inst {
    fn default() -> Self {
        Self {
            op: Opcode::Mov,
            cmp: Cond::NZ,
            dst: Value::None,
            a: Value::None,
            b: Value::None,
            c: Value::None,
            d: Value::None,
            target: String::new(),
            args: SmallVec::new(),
            phi: None,
            pos: 0,
            scope: 0,
        }
    }
}

impl Inst {
    #[inline]
    pub fn new(op: Opcode, dst: Value, a: Value, b: Value) -> Self {
        Self {
            op,
            dst,
            a,
            b,
            ..Self::default()
        }
    }

    #[inline]
    pub fn mov(dst: Value, src: Value) -> Self {
        Self::new(Opcode::Mov, dst, src, Value::None)
    }

    #[inline]
    pub fn phi(dst: Value, args: Vec<PhiArg>) -> Self {
        Self {
            op: Opcode::Phi,
            dst,
            phi: Some(Box::new(args)),
            ..Self::default()
        }
    }

    #[inline]
    pub fn call(dst: Value, target: impl Into<String>, args: SmallVec<[Value; 4]>) -> Self {
        Self {
            op: Opcode::Call,
            dst,
            target: target.into(),
            args,
            ..Self::default()
        }
    }

    #[inline]
    pub fn phi_args(&self) -> &[PhiArg] {
        self.phi.as_deref().map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub fn phi_args_mut(&mut self) -> &mut Vec<PhiArg> {
        self.phi.get_or_insert_with(|| Box::new(Vec::new()))
    }
}

/// Classification of a basic-block terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum TermKind {
    #[default]
    Return = 0,
    Branch = 1,
    If = 2,
    Exit = 3,
}

/// Basic-block terminator.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Term {
    pub kind: TermKind,
    pub cmp: Cond,
    pub a: Value,
    pub b: Value,
    pub then_label: String,
    pub else_label: String,
    pub value: Value,
}

impl Term {
    pub fn ret(value: Value) -> Self {
        Self {
            kind: TermKind::Return,
            value,
            ..Self::default()
        }
    }

    pub fn exit(value: Value) -> Self {
        Self {
            kind: TermKind::Exit,
            value,
            ..Self::default()
        }
    }

    pub fn branch(target: impl Into<String>) -> Self {
        Self {
            kind: TermKind::Branch,
            then_label: target.into(),
            ..Self::default()
        }
    }

    pub fn if_branch(
        cmp: Cond,
        a: Value,
        b: Value,
        then_label: impl Into<String>,
        else_label: impl Into<String>,
    ) -> Self {
        Self {
            kind: TermKind::If,
            cmp,
            a,
            b,
            then_label: then_label.into(),
            else_label: else_label.into(),
            value: Value::None,
        }
    }

    pub fn successors(&self) -> SmallVec<[&str; 2]> {
        let mut out = SmallVec::new();
        match self.kind {
            TermKind::Branch => out.push(self.then_label.as_str()),
            TermKind::If => {
                out.push(self.then_label.as_str());
                out.push(self.else_label.as_str());
            }
            TermKind::Return | TermKind::Exit => {}
        }
        out
    }
}

/// Basic block in MIR/LIR.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Block {
    pub label: String,
    pub insts: Vec<Inst>,
    pub term: Term,
    pub cold: bool,
    pub hot: bool,
}

impl Block {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            ..Self::default()
        }
    }
}

/// ABI register class across call boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum Class {
    #[default]
    Int = 0,
    Float = 1,
}

impl Class {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
        }
    }
}

impl fmt::Display for Class {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Platform C calling convention placement (SysV x86-64, AAPCS64, RISC-V LP64D).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CConv {
    /// Register color (`>= 0`) or outgoing stack word `-1 - k` for each IR arg.
    pub locs: Vec<i32>,
    /// Number of outgoing stack words used by the call.
    pub stack: i32,
    /// Return register colors (empty for void, 1 for scalar, >1 for register struct).
    pub results: Vec<i32>,
    /// Index of the IR argument carrying the return buffer address (for multi-word structs).
    pub ret_buf: i32,
    /// For x86-64 variadic calls, number of vector regs used (AL); `-1` otherwise.
    pub vector_args: i32,
    /// Foreign C symbol name (empty for HILANG callbacks exported to C).
    pub symbol: String,
}

/// Calling convention signature for a function or indirect call.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Signature {
    pub params: Vec<Class>,
    pub result: Class,
    pub c: Option<CConv>,
}

impl Signature {
    pub fn link_symbol<'a>(&'a self, target: &'a str) -> &'a str {
        if let Some(cc) = &self.c
            && !cc.symbol.is_empty()
        {
            return &cc.symbol;
        }
        target
    }

    /// Formats signature as `"(int, float) -> int"`.
    pub fn to_sig_text(&self) -> String {
        let mut s = String::from("(");
        for (i, c) in self.params.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(c.as_str());
        }
        s.push_str(") -> ");
        s.push_str(self.result.as_str());
        s
    }

    /// Parses signature text formatted by [`Self::to_sig_text`].
    pub fn parse_sig_text(text: &str) -> Result<Self, MirError> {
        let (lhs, rhs) = text
            .split_once("->")
            .ok_or_else(|| MirError::msg(format!("malformed signature {text:?}")))?;
        let lhs = lhs.trim();
        let inner = lhs
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| MirError::msg(format!("malformed signature params {text:?}")))?;
        let parse_class = |tok: &str| match tok.trim() {
            "int" => Ok(Class::Int),
            "float" => Ok(Class::Float),
            other => Err(MirError::msg(format!("unknown ABI class {other:?}"))),
        };
        let mut params = Vec::new();
        let inner = inner.trim();
        if !inner.is_empty() {
            for part in inner.split(',') {
                params.push(parse_class(part)?);
            }
        }
        let result = parse_class(rhs)?;
        Ok(Self {
            params,
            result,
            c: None,
        })
    }
}

/// Frontend-proved semantic facts carried on each [`Function`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Facts {
    pub pure: bool,
    pub effects: Vec<String>,
    pub evidence_slots: BTreeMap<String, i32>,
    pub open_row: bool,
    pub constant: Option<u64>,
    pub cold_paths: Vec<i32>,
    pub secret: Vec<i32>,
    pub flow_secret: Vec<i32>,
    pub no_alloc: bool,
    pub size_budget: usize,
}

/// Kernel-proved algebraic equation lowered into an e-graph rewrite law.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgLaw {
    pub name: String,
    pub params: Vec<String>,
    pub lhs: Vec<u8>,
    pub rhs: Vec<u8>,
}

/// Debug source metadata for a function.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuncSource {
    pub name: String,
    pub span: i32,
    pub params: Vec<String>,
}

/// One inlined call scope for DWARF debug info.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InlineScope {
    pub callee: String,
    pub call_span: i32,
    pub decl_span: i32,
    pub parent: i32,
    pub params: Vec<DebugParam>,
}

/// Parameter debug location after register allocation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugParam {
    pub name: String,
    pub location: Value,
    pub class: Class,
}

/// Per-function DWARF debug description emitted alongside [`Object`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuncDebug {
    pub name: String,
    pub source_name: String,
    pub span: i32,
    pub params: Vec<DebugParam>,
    pub inlines: Vec<InlineScope>,
}

/// Aggregated debug information for a compiled object.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugInfo {
    pub lines: Vec<LineEntry>,
    pub spans: Vec<Span>,
    pub funcs: Vec<FuncDebug>,
}

/// One compiled function in MIR/LIR.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Function {
    pub name: String,
    pub params: Vec<Class>,
    pub result: Class,
    pub c: Option<CConv>,
    pub blocks: Vec<Block>,
    pub facts: Facts,
    // Lowering telemetry
    pub region_resets: usize,
    pub arrays_freed: usize,
    pub exn_joins: usize,
    pub fences: usize,
    pub fences_elided: usize,
    pub session_ops: usize,
    pub tensor_rewrites: usize,
    pub tensor_fusions: usize,
    pub tensor_saturated: usize,
    pub tensor_budget_hit: usize,
    pub tensor_claims: Vec<String>,
    /// Register allocator deletion witness: per block, indices of `Mov`s deleted
    /// from the pre-allocation block.
    pub regalloc_deleted: Option<Vec<Vec<usize>>>,
    /// Debug metadata
    pub src: FuncSource,
    pub inlines: Vec<InlineScope>,
}

impl Function {
    pub fn param_class(&self, i: u64) -> Class {
        self.params.get(i as usize).copied().unwrap_or(Class::Int)
    }

    pub fn signature(&self) -> Signature {
        Signature {
            params: self.params.clone(),
            result: self.result,
            c: self.c.clone(),
        }
    }
}

/// One eBPF map descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BPFMap {
    pub name: String,
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
}

/// eBPF program metadata for ELF loader emission.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BPFProgram {
    pub section: String,
    pub license: String,
    pub maps: Vec<BPFMap>,
}

/// Interrupt handler registration for freestanding targets.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Interrupt {
    pub vector: i32,
    pub func: String,
}

/// One constant-pool item in `.rodata`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DataSym {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

/// One zero-initialized writable item in `.bss`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BssSym {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

/// Content-addressed read-only constant pool and writable `.bss` pool.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RodataPool {
    pub bytes: Vec<u8>,
    pub syms: Vec<DataSym>,
    pub index: BTreeMap<String, usize>,
    pub bss: Vec<BssSym>,
    pub bss_index: BTreeMap<String, usize>,
    pub bss_size: usize,
}

impl RodataPool {
    pub fn bss_symbol(&mut self, name: &str, size: usize) -> String {
        if self.bss_index.contains_key(name) {
            return name.to_owned();
        }
        let idx = self.bss.len();
        self.bss_index.insert(name.to_owned(), idx);
        self.bss.push(BssSym {
            name: name.to_owned(),
            offset: self.bss_size,
            size,
        });
        self.bss_size += (size + 7) & !7;
        name.to_owned()
    }

    pub fn bss_base(&self) -> usize {
        (self.bytes.len() + 7) & !7
    }

    pub fn string_symbol(&mut self, text: &str) -> String {
        let digest = Hash::bytes(text.as_bytes());
        let name = format!(".Lstr.{}", short_hex(&digest.as_bytes()[..8]));
        if self.index.contains_key(&name) {
            return name;
        }
        while !self.bytes.len().is_multiple_of(8) {
            self.bytes.push(0);
        }
        self.bytes
            .extend_from_slice(&(text.len() as u64).to_le_bytes());
        let off = self.bytes.len();
        self.bytes.extend_from_slice(text.as_bytes());
        self.bytes.push(0);
        while !self.bytes.len().is_multiple_of(8) {
            self.bytes.push(0);
        }
        let idx = self.syms.len();
        self.index.insert(name.clone(), idx);
        self.syms.push(DataSym {
            name: name.clone(),
            offset: off,
            size: text.len() + 1,
        });
        name
    }

    pub fn words_symbol(&mut self, words: &[u64]) -> String {
        let mut raw = Vec::with_capacity(words.len() * 8);
        for &w in words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let digest = Hash::bytes(&raw);
        let name = format!(".Lwords.{}", short_hex(&digest.as_bytes()[..8]));
        if self.index.contains_key(&name) {
            return name;
        }
        while !self.bytes.len().is_multiple_of(8) {
            self.bytes.push(0);
        }
        let off = self.bytes.len();
        self.bytes.extend_from_slice(&raw);
        let idx = self.syms.len();
        self.index.insert(name.clone(), idx);
        self.syms.push(DataSym {
            name: name.clone(),
            offset: off,
            size: raw.len(),
        });
        name
    }

    pub fn symbol(&self, name: &str) -> Option<DataSym> {
        if let Some(&i) = self.index.get(name) {
            return Some(self.syms[i].clone());
        }
        if let Some(&i) = self.bss_index.get(name) {
            let s = &self.bss[i];
            return Some(DataSym {
                name: s.name.clone(),
                offset: s.offset + self.bss_base(),
                size: s.size,
            });
        }
        None
    }
}

fn short_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Data representation counts chosen during CORE lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DataReprCounts {
    pub r#enum: usize,
    pub unboxed: usize,
    pub sentinel: usize,
    pub packed: usize,
    pub boxed: usize,
}

/// Inputs that produced a lowered MIR [`Module`] (retained for `constant-result`
/// and `reference-lowering` claim verification).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BuildInputs {
    pub core_bytes: Vec<u8>,
    pub target: Target,
    pub cpu: Features,
    pub constants: BTreeMap<String, u64>,
}

/// Complete MIR/LIR compilation unit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Module {
    pub entry: String,
    pub functions: Vec<Function>,
    pub target: Target,
    pub cpu: Features,
    pub laws: Vec<EgLaw>,
    pub heap: bool,
    pub rodata: RodataPool,
    pub argv_probes: Vec<Vec<String>>,
    pub external: BTreeMap<String, Signature>,
    pub freestanding: bool,
    pub c_runtime: bool,
    pub exports: Vec<String>,
    pub interrupts: Vec<Interrupt>,
    pub bpf: Option<BPFProgram>,
    pub closures: usize,
    pub handlers_expanded: usize,
    pub profile_bytes: usize,
    pub spans: Vec<Span>,
    pub data_counts: DataReprCounts,
    pub build_inputs: Option<BuildInputs>,
}

impl Module {
    pub fn signatures(&self) -> BTreeMap<String, Signature> {
        let mut sigs = self.external.clone();
        for f in &self.functions {
            sigs.insert(f.name.clone(), f.signature());
        }
        sigs
    }

    pub fn signature(&self, name: &str) -> Option<Signature> {
        if let Some(f) = self.functions.iter().find(|f| f.name == name) {
            return Some(f.signature());
        }
        self.external.get(name).cloned()
    }

    pub fn function(&self, name: &str) -> Option<&Function> {
        self.functions.iter().find(|f| f.name == name)
    }

    pub fn function_mut(&mut self, name: &str) -> Option<&mut Function> {
        self.functions.iter_mut().find(|f| f.name == name)
    }

    pub fn flushes_output(&self) -> bool {
        self.functions.iter().any(|f| f.name == "hi%flush")
    }
}

/// Function code span in an encoded [`Object`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuncMap {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

/// Extended per-function code metadata carrying indirect-call site signatures
/// and device/MMIO instruction offsets (Wave 1C encoder/lifter parity).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuncMapExt {
    pub base: FuncMap,
    /// Offsets within the function of indirect calls mapped to their MIR signature text.
    pub indirect: BTreeMap<usize, String>,
    /// Offsets within the function of device/MMIO memory instructions.
    pub device: BTreeSet<usize>,
}

/// Half-open machine-code byte range `[start, end)` where a debug parameter
/// lives at `location` (register color, stack slot, or constant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LocRange {
    pub start: usize,
    pub end: usize,
    pub location: Value,
}

/// Multi-range DWARF location list for one function parameter.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParamDebug {
    pub name: String,
    pub class: Class,
    pub ranges: Vec<LocRange>,
}

/// Single CFI unwind rule update at a code offset relative to function start.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CfiRule {
    pub offset: usize,
    pub cfa_reg: u32,
    pub cfa_offset: i64,
    /// Saved callee-saved register `(reg_color, offset_from_cfa)`.
    pub saved_regs: Vec<(u32, i64)>,
}

/// Per-function DWARF `.eh_frame` / CFI unwind description.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FuncCfi {
    pub name: String,
    pub start: usize,
    pub size: usize,
    pub frame_size: usize,
    pub rules: Vec<CfiRule>,
}

/// Multi-range inlined subroutine debug span.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InlineDebug {
    pub callee: String,
    pub call_span: i32,
    pub decl_span: i32,
    pub parent: i32,
    pub ranges: Vec<(usize, usize)>,
}

/// Extended debug/CFI container bundling multi-range parameter locations,
/// inline subroutine ranges, and CFI unwind records alongside [`DebugInfo`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugInfoExt {
    pub base: DebugInfo,
    pub param_ranges: BTreeMap<String, Vec<ParamDebug>>,
    pub inline_ranges: BTreeMap<String, Vec<InlineDebug>>,
    pub cfi: Vec<FuncCfi>,
}

/// Source-line table entry mapping machine code offset to a span index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LineEntry {
    pub offset: usize,
    pub span: i32,
    pub scope: i32,
}

/// Relocation kind emitted by `hi-encode` and consumed by `hi-codegen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RelocKind {
    X86PC32 = 1,
    X86PLT32 = 2,
    A64AdrPage = 3,
    A64AddLo12 = 4,
    A64Call26 = 5,
    RvPcRelHi20 = 6,
    RvPcRelLo12I = 7,
    RvCallPlt = 8,
    Bpf64 = 9,
}

/// Unresolved relocation in [`Object::text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    pub offset: usize,
    pub kind: RelocKind,
    pub symbol: String,
    pub addend: i64,
}

/// Generates the local label pairing a RISC-V `PCREL_LO12` relocation with its `auipc`.
pub fn pair_label(at: usize) -> String {
    let bytes = (at as u32).to_be_bytes();
    format!(".Lpcrel_hi{}", short_hex(&bytes))
}

/// Relocatable compiled object consumed by `hi-codegen` / linker.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Object {
    pub target: Target,
    pub entry: String,
    pub exports: Vec<String>,
    pub interrupts: Vec<Interrupt>,
    pub bpf: Option<BPFProgram>,
    pub text: Vec<u8>,
    pub funcs: Vec<FuncMap>,
    pub rodata: Vec<u8>,
    pub data_syms: Vec<DataSym>,
    pub bss: usize,
    pub bss_syms: Vec<BssSym>,
    pub relocs: Vec<Reloc>,
    pub debug: DebugInfo,
}

/// Proof claim emitted by an individual rewrite rule or pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RuleClaim {
    pub relation: String,
    pub lhs: Vec<u8>,
    pub rhs: Vec<u8>,
}

impl RuleClaim {
    pub fn new(relation: impl Into<String>, payload: Vec<u8>) -> Self {
        Self {
            relation: relation.into(),
            lhs: payload,
            rhs: Vec::new(),
        }
    }

    pub fn pair(relation: impl Into<String>, lhs: Vec<u8>, rhs: Vec<u8>) -> Self {
        Self {
            relation: relation.into(),
            lhs,
            rhs,
        }
    }

    /// Serializes the claim payload (length-prefixed pair for `bdd`/`ring`, raw `lhs` otherwise).
    pub fn payload(&self) -> Vec<u8> {
        if self.rhs.is_empty() {
            return self.lhs.clone();
        }
        let mut out = Vec::with_capacity(self.lhs.len() + self.rhs.len() + 10);
        hi_cert::encode_uvarint(&mut out, self.lhs.len() as u64);
        out.extend_from_slice(&self.lhs);
        hi_cert::encode_uvarint(&mut out, self.rhs.len() as u64);
        out.extend_from_slice(&self.rhs);
        out
    }
}

/// Per-pass translation-validation record for one function.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PassValidation {
    pub pass: String,
    pub function: String,
    pub before: Hash,
    pub after: Hash,
    pub claims: Vec<Claim>,
    pub proofs: Vec<Vec<u8>>,
    pub unverified: String,
}

impl PassValidation {
    pub fn new(
        pass: impl Into<String>,
        function: impl Into<String>,
        before: Hash,
        after: Hash,
    ) -> Self {
        Self {
            pass: pass.into(),
            function: function.into(),
            before,
            after,
            claims: Vec::new(),
            proofs: Vec::new(),
            unverified: String::new(),
        }
    }

    pub fn add_claim(&mut self, relation: impl Into<String>, payload: Option<Vec<u8>>) {
        let digest = payload.as_deref().map(Hash::bytes).unwrap_or(Hash::ZERO);
        self.add_claim_with_digest(relation, payload.unwrap_or_default(), digest);
    }

    pub fn add_claim_with_digest(
        &mut self,
        relation: impl Into<String>,
        payload: Vec<u8>,
        digest: Hash,
    ) {
        self.claims.push(Claim {
            relation: relation.into(),
            before: self.before,
            after: self.after,
            solver: Hash::ZERO,
            proof: digest,
        });
        self.proofs.push(payload);
    }

    /// Builds a [`hi_cert::ReflCert`] from this validation record.
    pub fn to_refl_cert(&self, func_hash: Hash) -> hi_cert::ReflCert {
        hi_cert::ReflCert {
            version: 1,
            function: func_hash,
            pass: self.pass.clone(),
            before_ir: self.before,
            after_ir: self.after,
            precondition: Hash::ZERO,
            claims: self.claims.clone(),
            solver_certificates: Vec::new(),
        }
    }
}

/// Machine-code translation-validation gap recorded by `hi-encode`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MachineGap {
    pub function: String,
    pub reason: String,
}

/// Profiling configuration for [`Options`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Profiling {
    pub instrument: bool,
    pub counts: Option<BTreeMap<String, Vec<u64>>>,
}

/// Compilation options controlling MIR lowering and optimization.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Options {
    pub target: Target,
    pub cpu: Features,
    pub constants: BTreeMap<String, u64>,
    pub opt: u8,
    pub profile: Profiling,
    pub freestanding: bool,
    pub c_runtime: bool,
    pub disable_stages: Vec<String>,
    pub budget: ResourceBudget,
}

/// Convergence status for bounded iterative optimization loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConvergenceStatus {
    #[default]
    Converged,
    CycleDetected,
    BudgetExhausted,
}

/// Explicit deterministic resource bounds for backend passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBudget {
    pub pipeline_rounds: usize,
    pub cfg_rounds: usize,
    pub egraph_nodes: usize,
    pub base_egraph_nodes: usize,
    pub tensor_nodes: usize,
    pub inline_search_evals: usize,
    pub superopt_candidates: usize,
    pub mem_walk_steps: usize,
    pub range_narrowing_cap: usize,
    pub vg_node_budget: usize,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self {
            pipeline_rounds: 64,
            cfg_rounds: 64,
            egraph_nodes: 1 << 20,
            base_egraph_nodes: 1 << 20,
            tensor_nodes: 1 << 16,
            inline_search_evals: 1 << 20,
            superopt_candidates: 20_000,
            mem_walk_steps: 256,
            range_narrowing_cap: 8,
            vg_node_budget: 1 << 16,
        }
    }
}

/// Comprehensive backend optimization and verification telemetry report.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Report {
    pub instructions_in: usize,
    pub instructions_out: usize,
    pub constants_folded: usize,
    pub branches_folded: usize,
    pub overflow_checks_removed: usize,
    pub changes_refused: usize,
    pub values_numbered: usize,
    pub dead_code_removed: usize,
    pub blocks_merged: usize,
    pub cold_blocks: usize,
    pub blocks_reordered: usize,
    pub evidence_slots: usize,
    pub functions_inlined: usize,
    pub inline_plans_exact: usize,
    pub tail_calls_eliminated: usize,
    pub loop_invariants_hoisted: usize,
    pub loops_created: usize,
    pub superopt_rewrites: usize,
    pub moves_coalesced: usize,
    pub stack_bytes: usize,
    pub spills: usize,
    pub rematerialized: usize,
    pub validation_hash: String,
    pub registers_used: usize,
    pub loads_eliminated: usize,
    pub allocs_eliminated: usize,
    pub frame_blocks: usize,
    pub region_resets: usize,
    pub arrays_freed: usize,
    pub exception_joins: usize,
    pub fences_inserted: usize,
    pub fences_elided: usize,
    pub session_ops: usize,
    pub loops_vectorized: usize,
    pub simd_synthesized: usize,
    pub closures: usize,
    pub handlers_expanded: usize,
    pub loops_unrolled: usize,
    pub ct_branches_converted: usize,
    pub constant_time_verified: usize,
    pub flow_functions_verified: usize,
    pub no_alloc_verified: usize,
    pub syscalls: usize,
    pub profile_counters: usize,
    pub profile_cold_blocks: usize,
    pub profile_hot_blocks: usize,
    pub regions_verified: usize,
    pub calls_deduplicated: usize,
    pub saturation_iterations: usize,
    pub saturated_functions: usize,
    pub rewrites_refused: usize,
    pub egraphs_reused: usize,
    pub blocks_cross_jumped: usize,
    pub cfg_saturations: usize,
    pub tensor_rewrites: usize,
    pub tensor_fusions: usize,
    pub tensor_saturations: usize,
    pub tensor_budget_hits: usize,
    pub pipeline_rounds: usize,
    pub pipeline_cycles: usize,
    pub pipeline_budget_hits: usize,
    pub inline_search_evals: usize,
    pub inline_budget_hits: usize,
    pub superopt_candidates: usize,
    pub superopt_budget_hits: usize,
    pub mem_walk_budget_hits: usize,
    pub range_narrowing_capped: usize,
    pub data_enum: usize,
    pub data_unboxed: usize,
    pub data_sentinel: usize,
    pub data_packed: usize,
    pub data_boxed: usize,
    pub grades: BTreeMap<String, String>,
    pub wcet: BTreeMap<String, String>,
    pub strategies: Vec<String>,
    pub validation: Vec<PassValidation>,
    pub machine_proved: Vec<String>,
    pub machine_decoded: Vec<MachineGap>,
    /// Transient claims accumulated during the currently running pass.
    pub rule_claims: Vec<RuleClaim>,
}

impl Report {
    /// Deterministically merges `other` into `self`.
    pub fn merge(&mut self, other: Report) {
        self.instructions_in += other.instructions_in;
        self.instructions_out += other.instructions_out;
        self.constants_folded += other.constants_folded;
        self.branches_folded += other.branches_folded;
        self.overflow_checks_removed += other.overflow_checks_removed;
        self.changes_refused += other.changes_refused;
        self.values_numbered += other.values_numbered;
        self.dead_code_removed += other.dead_code_removed;
        self.blocks_merged += other.blocks_merged;
        self.cold_blocks += other.cold_blocks;
        self.blocks_reordered += other.blocks_reordered;
        self.evidence_slots += other.evidence_slots;
        self.functions_inlined += other.functions_inlined;
        self.inline_plans_exact += other.inline_plans_exact;
        self.tail_calls_eliminated += other.tail_calls_eliminated;
        self.loop_invariants_hoisted += other.loop_invariants_hoisted;
        self.loops_created += other.loops_created;
        self.superopt_rewrites += other.superopt_rewrites;
        self.moves_coalesced += other.moves_coalesced;
        self.stack_bytes = self.stack_bytes.max(other.stack_bytes);
        self.spills += other.spills;
        self.rematerialized += other.rematerialized;
        self.registers_used = self.registers_used.max(other.registers_used);
        if !other.validation_hash.is_empty() {
            self.validation_hash = other.validation_hash;
        }
        self.loads_eliminated += other.loads_eliminated;
        self.allocs_eliminated += other.allocs_eliminated;
        self.frame_blocks += other.frame_blocks;
        self.region_resets += other.region_resets;
        self.arrays_freed += other.arrays_freed;
        self.exception_joins += other.exception_joins;
        self.fences_inserted += other.fences_inserted;
        self.fences_elided += other.fences_elided;
        self.session_ops += other.session_ops;
        self.loops_vectorized += other.loops_vectorized;
        self.simd_synthesized += other.simd_synthesized;
        self.closures += other.closures;
        self.handlers_expanded += other.handlers_expanded;
        self.loops_unrolled += other.loops_unrolled;
        self.ct_branches_converted += other.ct_branches_converted;
        self.constant_time_verified += other.constant_time_verified;
        self.flow_functions_verified += other.flow_functions_verified;
        self.no_alloc_verified += other.no_alloc_verified;
        self.syscalls += other.syscalls;
        self.profile_counters += other.profile_counters;
        self.profile_cold_blocks += other.profile_cold_blocks;
        self.profile_hot_blocks += other.profile_hot_blocks;
        self.regions_verified += other.regions_verified;
        self.calls_deduplicated += other.calls_deduplicated;
        self.saturation_iterations += other.saturation_iterations;
        self.saturated_functions += other.saturated_functions;
        self.rewrites_refused += other.rewrites_refused;
        self.egraphs_reused += other.egraphs_reused;
        self.blocks_cross_jumped += other.blocks_cross_jumped;
        self.cfg_saturations += other.cfg_saturations;
        self.tensor_rewrites += other.tensor_rewrites;
        self.tensor_fusions += other.tensor_fusions;
        self.tensor_saturations += other.tensor_saturations;
        self.tensor_budget_hits += other.tensor_budget_hits;
        self.pipeline_rounds += other.pipeline_rounds;
        self.pipeline_cycles += other.pipeline_cycles;
        self.pipeline_budget_hits += other.pipeline_budget_hits;
        self.inline_search_evals += other.inline_search_evals;
        self.inline_budget_hits += other.inline_budget_hits;
        self.superopt_candidates += other.superopt_candidates;
        self.superopt_budget_hits += other.superopt_budget_hits;
        self.mem_walk_budget_hits += other.mem_walk_budget_hits;
        self.range_narrowing_capped += other.range_narrowing_capped;
        self.data_enum += other.data_enum;
        self.data_unboxed += other.data_unboxed;
        self.data_sentinel += other.data_sentinel;
        self.data_packed += other.data_packed;
        self.data_boxed += other.data_boxed;
        for (k, v) in other.grades {
            self.grades.insert(k, v);
        }
        for (k, v) in other.wcet {
            self.wcet.insert(k, v);
        }
        self.strategies.extend(other.strategies);
        self.validation.extend(other.validation);
        self.machine_proved.extend(other.machine_proved);
        self.machine_decoded.extend(other.machine_decoded);
    }
}
