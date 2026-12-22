//! Opcode properties, concrete 64-bit evaluation, operand-shape checking,
//! Granlund-Montgomery magic division, and operand traversal helpers.

use hi_base::DetHashSet;

use crate::types::{
    ATOMIC_ADD, ATOMIC_CAS, ATOMIC_GET, ATOMIC_SET, Cond, FENCE_IO, Function, Inst, MirError,
    Opcode, Signature, Target, Term, TermKind, Value,
};

#[inline]
pub const fn is_float_op(op: Opcode) -> bool {
    (op as u8) >= (Opcode::FAdd as u8) && (op as u8) <= (Opcode::FloatToInt as u8)
}

#[inline]
pub const fn is_unary_float_op(op: Opcode) -> bool {
    matches!(op, Opcode::FSqrt | Opcode::IntToFloat | Opcode::FloatToInt)
}

#[inline]
pub const fn is_checked_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked
    )
}

#[inline]
pub const fn wrapping(op: Opcode) -> Opcode {
    match op {
        Opcode::AddChecked => Opcode::Add,
        Opcode::SubChecked => Opcode::Sub,
        Opcode::MulChecked => Opcode::Mul,
        other => other,
    }
}

#[inline]
pub const fn is_pure_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Mov
            | Opcode::Add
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
            | Opcode::Sar
            | Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe
            | Opcode::Select
            | Opcode::Popcnt
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::AndNot
            | Opcode::AddChecked
            | Opcode::SubChecked
            | Opcode::MulChecked
    ) || is_float_op(op)
}

#[inline]
pub const fn is_commutative(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Add
            | Opcode::Mul
            | Opcode::MulHi
            | Opcode::UMulHi
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::SetEq
            | Opcode::SetNe
            | Opcode::AddChecked
            | Opcode::MulChecked
    )
}

#[inline]
pub const fn is_set_op(op: Opcode) -> bool {
    (op as u8) >= (Opcode::SetEq as u8) && (op as u8) <= (Opcode::SetGe as u8)
}

#[inline]
pub const fn is_call(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::CallIndirect)
}

#[inline]
pub const fn safe_divisor(v: Value) -> bool {
    matches!(v, Value::Imm(imm) if imm != 0 && imm != u64::MAX)
}

/// Reports whether a checked instruction with constant operands traps.
pub fn checked_overflows(inst: &Inst) -> Option<bool> {
    if let (Value::Imm(a), Value::Imm(b)) = (inst.a, inst.b) {
        return Some(eval_op(inst.op, a, b).is_none());
    }
    None
}

/// Reports whether `inst` may be speculated (pure and cannot trap).
pub fn is_speculatable(inst: &Inst) -> bool {
    if !is_pure_op(inst.op) {
        return false;
    }
    if matches!(inst.op, Opcode::Div | Opcode::Mod) {
        return safe_divisor(inst.b);
    }
    if is_checked_op(inst.op) {
        return checked_overflows(inst) == Some(false);
    }
    true
}

/// Reports whether an `Opcode::Vector` instruction stores to memory (as opposed to a pure reduction/fold).
pub fn vector_stores(inst: &Inst) -> bool {
    if inst.op != Opcode::Vector {
        return false;
    }
    !inst.target.starts_with("reduce-") && !inst.target.starts_with("fold-")
}

/// Reports whether `inst` has observable side effects and must not be removed by DCE.
pub fn has_side_effect(inst: &Inst, pure_funcs: &DetHashSet<String>) -> bool {
    match inst.op {
        Opcode::Call => !pure_funcs.contains(&inst.target),
        Opcode::Store
        | Opcode::HeapReset
        | Opcode::StoreByte
        | Opcode::Sys
        | Opcode::Fence
        | Opcode::Atomic
        | Opcode::Spawn
        | Opcode::Join
        | Opcode::RegionExit
        | Opcode::FreeTop
        | Opcode::Prefetch
        | Opcode::MMIORead
        | Opcode::MMIOWrite
        | Opcode::CallIndirect
        | Opcode::FrameStore
        | Opcode::BlockStore => true,
        Opcode::FrameLoad | Opcode::BlockLoad => match (inst.a, inst.c) {
            (Value::Imm(idx), Value::Imm(words)) => idx >= words,
            _ => true,
        },
        Opcode::Vector => vector_stores(inst),
        Opcode::Div | Opcode::Mod => !safe_divisor(inst.b),
        Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => {
            checked_overflows(inst) != Some(false)
        }
        _ => false,
    }
}

/// Concrete evaluation of pure binary/unary opcodes. Returns `None` on trap or NaN float.
pub fn eval_op(op: Opcode, a: u64, b: u64) -> Option<u64> {
    Some(match op {
        Opcode::Mov => a,
        Opcode::Add => a.wrapping_add(b),
        Opcode::Sub => a.wrapping_sub(b),
        Opcode::Mul => a.wrapping_mul(b),
        Opcode::MulHi => hi_bv::mul_hi_signed(a, b),
        Opcode::UMulHi => hi_bv::mul_hi_unsigned(a, b),
        Opcode::And => a & b,
        Opcode::Or => a | b,
        Opcode::Xor => a ^ b,
        Opcode::Shl => a << (b & 63),
        Opcode::Sar => ((a as i64) >> (b & 63)) as u64,
        Opcode::Popcnt => a.count_ones() as u64,
        Opcode::Clz => a.leading_zeros() as u64,
        Opcode::Ctz => a.trailing_zeros() as u64,
        Opcode::AndNot => a & !b,
        Opcode::AddChecked => {
            let (r, ov) = (a as i64).overflowing_add(b as i64);
            if ov {
                return None;
            }
            r as u64
        }
        Opcode::SubChecked => {
            let (r, ov) = (a as i64).overflowing_sub(b as i64);
            if ov {
                return None;
            }
            r as u64
        }
        Opcode::MulChecked => {
            let (r, ov) = (a as i64).overflowing_mul(b as i64);
            if ov {
                return None;
            }
            r as u64
        }
        Opcode::Div => {
            if b == 0 || (a == (1u64 << 63) && b == u64::MAX) {
                return None;
            }
            ((a as i64) / (b as i64)) as u64
        }
        Opcode::Mod => {
            if b == 0 || (a == (1u64 << 63) && b == u64::MAX) {
                return None;
            }
            ((a as i64) % (b as i64)) as u64
        }
        Opcode::SetEq => u64::from(a == b),
        Opcode::SetNe => u64::from(a != b),
        Opcode::SetLt => u64::from((a as i64) < (b as i64)),
        Opcode::SetLe => u64::from((a as i64) <= (b as i64)),
        Opcode::SetGt => u64::from((a as i64) > (b as i64)),
        Opcode::SetGe => u64::from((a as i64) >= (b as i64)),
        other if is_float_op(other) => return hi_bv::eval_op(other.as_str(), a, b),
        _ => return None,
    })
}

/// Evaluates an IEEE-754 binary64 operation, canonicalizing NaN outputs to `0x7ff8_0000_0000_0000`.
pub fn eval_float_canonical(op: Opcode, a: u64, b: u64) -> Option<u64> {
    const CANON_QNAN: u64 = 0x7ff8_0000_0000_0000;
    let fa = f64::from_bits(a);
    let fb = f64::from_bits(b);
    let canon = |x: f64| -> u64 {
        if x.is_nan() {
            CANON_QNAN
        } else {
            x.to_bits()
        }
    };
    Some(match op {
        Opcode::FAdd => canon(fa + fb),
        Opcode::FSub => canon(fa - fb),
        Opcode::FMul => canon(fa * fb),
        Opcode::FDiv => canon(fa / fb),
        Opcode::FSqrt => canon(fa.sqrt()),
        Opcode::FEq => u64::from(fa == fb),
        Opcode::FNe => u64::from(fa != fb),
        Opcode::FLt => u64::from(fa < fb),
        Opcode::FLe => u64::from(fa <= fb),
        Opcode::IntToFloat => ((a as i64) as f64).to_bits(),
        Opcode::FloatToInt => hi_bv::float_to_int(f64::from_bits(a)),
        _ => return None,
    })
}

#[inline]
pub const fn target_has_mul_hi(t: Target) -> bool {
    matches!(t, Target::X86_64 | Target::AArch64 | Target::RiscV64)
}

/// Latency cost model used by e-graph extraction and list scheduling.
#[inline]
pub const fn op_cost(op: Opcode) -> u32 {
    match op {
        Opcode::Mul => 3,
        Opcode::AddChecked | Opcode::SubChecked => 2,
        Opcode::MulChecked => 4,
        Opcode::MulHi | Opcode::UMulHi => 4,
        Opcode::Div | Opcode::Mod => 40,
        Opcode::Select => 2,
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::IntToFloat | Opcode::FloatToInt => 4,
        Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => 3,
        Opcode::FDiv | Opcode::FSqrt => 15,
        Opcode::Load | Opcode::LoadByte | Opcode::FrameLoad | Opcode::BlockLoad => 4,
        Opcode::Call | Opcode::CallIndirect | Opcode::Sys => 10,
        _ => 1,
    }
}

/// Computes the Granlund-Montgomery signed 64-bit magic multiplier `m` and shift `s`
/// for signed division by constant `d` (`|d| >= 2`).
pub fn signed_magic(d: i64) -> (i64, u64) {
    const TWO63: u64 = 1u64 << 63;
    let ad = d.unsigned_abs();
    let t = TWO63.wrapping_add((d as u64) >> 63);
    let anc = t - 1 - (t % ad);
    let mut p: u64 = 63;
    let mut q1 = TWO63 / anc;
    let mut r1 = TWO63 - q1 * anc;
    let mut q2 = TWO63 / ad;
    let mut r2 = TWO63 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = (q2.wrapping_add(1)) as i64;
    if d < 0 {
        m = m.wrapping_neg();
    }
    (m, p - 64)
}

/// Valid syscall names and their argument arities (matches Go `sys.go` and `hi-encode`).
pub fn sys_arity(name: &str) -> Option<usize> {
    Some(match name {
        "write" | "read" | "mbind" | "statx" | "getdents" | "path_filestat_get"
        | "poll_oneoff" | "lseek" => 3,
        "open" | "create" | "append" | "opendir" | "unlink" | "rmdir" | "mkdir" | "poll"
        | "clock_gettime" | "futex_wait" | "clock_time_get" | "args_sizes_get"
        | "environ_sizes_get" | "stat" | "fstat" => 2,
        "close" | "exit" | "exit_group" | "nanosleep" | "futex_wake" => 1,
        "rename" | "args_get" | "environ_get" => 4,
        "fd_readdir" => 5,
        "mmap" => 6,
        "getpid" => 0,
        _ => return None,
    })
}

/// Valid atomic operation names and their argument arities.
pub fn atomic_arity(name: &str) -> Option<usize> {
    Some(match name {
        ATOMIC_GET => 2,
        ATOMIC_SET | ATOMIC_ADD => 3,
        ATOMIC_CAS => 4,
        _ => return None,
    })
}

/// Valid MMIO access widths in bytes.
#[inline]
pub const fn valid_mmio_width(w: u64) -> bool {
    matches!(w, 1 | 2 | 4 | 8)
}

// ---------------------------------------------------------------------------
// Operand traversal helpers
// ---------------------------------------------------------------------------

/// Visits every value read by `inst`.
pub fn for_each_use<F: FnMut(Value)>(inst: &Inst, mut f: F) {
    match inst.op {
        Opcode::Phi => {
            for arg in inst.phi_args() {
                f(arg.value);
            }
        }
        Opcode::Call | Opcode::Sys | Opcode::Atomic | Opcode::Spawn | Opcode::Join => {
            for &v in &inst.args {
                f(v);
            }
        }
        Opcode::CallIndirect => {
            f(inst.a);
            for &v in &inst.args {
                f(v);
            }
        }
        Opcode::Select => {
            f(inst.a);
            if !inst.b.is_none() {
                f(inst.b);
            }
            f(inst.c);
            f(inst.d);
        }
        Opcode::Vector => {
            if !inst.a.is_none() {
                f(inst.a);
            }
            if !inst.b.is_none() {
                f(inst.b);
            }
            if !inst.c.is_none() {
                f(inst.c);
            }
            if !inst.d.is_none() {
                f(inst.d);
            }
            for &v in &inst.args {
                f(v);
            }
        }
        Opcode::Store | Opcode::StoreByte | Opcode::MMIOWrite | Opcode::FrameStore | Opcode::BlockStore => {
            f(inst.a);
            f(inst.b);
            f(inst.c);
            if !inst.d.is_none() {
                f(inst.d);
            }
        }
        Opcode::FrameLoad | Opcode::BlockLoad => {
            f(inst.a);
            f(inst.b);
            f(inst.c);
        }
        Opcode::LoadParam | Opcode::FrameAddr => {
            if !inst.b.is_none() {
                f(inst.b);
            }
        }
        Opcode::Argv | Opcode::HeapMark | Opcode::ProfileBase | Opcode::Fence
        | Opcode::RegionEnter | Opcode::DataAddr | Opcode::FuncAddr => {}
        _ => {
            if !inst.a.is_none() {
                f(inst.a);
            }
            if !inst.b.is_none() {
                f(inst.b);
            }
            if !inst.c.is_none() {
                f(inst.c);
            }
        }
    }
}

/// Mutably visits every value read by `inst`.
pub fn for_each_use_mut<F: FnMut(&mut Value)>(inst: &mut Inst, mut f: F) {
    match inst.op {
        Opcode::Phi => {
            if let Some(phi) = inst.phi.as_deref_mut() {
                for arg in phi.iter_mut() {
                    f(&mut arg.value);
                }
            }
        }
        Opcode::Call | Opcode::Sys | Opcode::Atomic | Opcode::Spawn | Opcode::Join => {
            for v in &mut inst.args {
                f(v);
            }
        }
        Opcode::CallIndirect => {
            f(&mut inst.a);
            for v in &mut inst.args {
                f(v);
            }
        }
        Opcode::Select => {
            f(&mut inst.a);
            if !inst.b.is_none() {
                f(&mut inst.b);
            }
            f(&mut inst.c);
            f(&mut inst.d);
        }
        Opcode::Vector => {
            if !inst.a.is_none() {
                f(&mut inst.a);
            }
            if !inst.b.is_none() {
                f(&mut inst.b);
            }
            if !inst.c.is_none() {
                f(&mut inst.c);
            }
            if !inst.d.is_none() {
                f(&mut inst.d);
            }
            for v in &mut inst.args {
                f(v);
            }
        }
        Opcode::Store | Opcode::StoreByte | Opcode::MMIOWrite | Opcode::FrameStore | Opcode::BlockStore => {
            f(&mut inst.a);
            f(&mut inst.b);
            f(&mut inst.c);
            if !inst.d.is_none() {
                f(&mut inst.d);
            }
        }
        Opcode::FrameLoad | Opcode::BlockLoad => {
            f(&mut inst.a);
            f(&mut inst.b);
            f(&mut inst.c);
        }
        Opcode::LoadParam | Opcode::FrameAddr => {
            if !inst.b.is_none() {
                f(&mut inst.b);
            }
        }
        Opcode::Argv | Opcode::HeapMark | Opcode::ProfileBase | Opcode::Fence
        | Opcode::RegionEnter | Opcode::DataAddr | Opcode::FuncAddr => {}
        _ => {
            if !inst.a.is_none() {
                f(&mut inst.a);
            }
            if !inst.b.is_none() {
                f(&mut inst.b);
            }
            if !inst.c.is_none() {
                f(&mut inst.c);
            }
        }
    }
}

/// Visits every value read by terminator `t`.
pub fn for_each_term_use<F: FnMut(Value)>(t: &Term, mut f: F) {
    match t.kind {
        TermKind::Return | TermKind::Exit => f(t.value),
        TermKind::If => {
            f(t.a);
            if !t.b.is_none() {
                f(t.b);
            }
        }
        TermKind::Branch => {}
    }
}

/// Mutably visits every value read by terminator `t`.
pub fn for_each_term_use_mut<F: FnMut(&mut Value)>(t: &mut Term, mut f: F) {
    match t.kind {
        TermKind::Return | TermKind::Exit => f(&mut t.value),
        TermKind::If => {
            f(&mut t.a);
            if !t.b.is_none() {
                f(&mut t.b);
            }
        }
        TermKind::Branch => {}
    }
}

/// Returns the highest VReg ID referenced in `fn`, or 0 if none.
pub fn max_vreg(func: &Function) -> u32 {
    let mut m = 0u32;
    let mut bump = |v: Value| {
        if let Value::VReg(id) = v {
            m = m.max(id);
        }
    };
    for b in &func.blocks {
        for inst in &b.insts {
            bump(inst.dst);
            for_each_use(inst, &mut bump);
        }
        for_each_term_use(&b.term, &mut bump);
    }
    m
}

/// Total number of non-terminator instructions in `func`.
pub fn inst_count(func: &Function) -> usize {
    func.blocks.iter().map(|b| b.insts.len()).sum()
}

/// Reports whether `func` contains any instruction with opcode `op`.
pub fn uses_op(func: &Function, op: Opcode) -> bool {
    func.blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.op == op))
}

// ---------------------------------------------------------------------------
// Operand shape validation (`opshape`)
// ---------------------------------------------------------------------------

const OPD_NONE: u8 = 0;
const OPD_REG: u8 = 1 << 0;
const OPD_IMM: u8 = 1 << 1;
const OPD_SLOT: u8 = 1 << 2;
const OPD_OPT: u8 = 1 << 3;
const OPD_VAL: u8 = OPD_REG | OPD_IMM;

const ARGS_NONE: i8 = -1;
const ARGS_ANY: i8 = -2;
const ARGS_AT_LEAST_2: i8 = -3;

#[derive(Clone, Copy)]
enum TargetRule {
    None,
    Func,
    Sys,
    Atomic,
    Vector,
    Data,
    Sig,
    Fence,
}

#[derive(Clone, Copy)]
struct OpShape {
    dst: u8,
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    args: i8,
    target: TargetRule,
    cmp: bool,
    mir_only: bool,
}

const SHAPE_BINARY: OpShape = OpShape {
    dst: OPD_REG,
    a: OPD_VAL,
    b: OPD_VAL,
    c: OPD_NONE,
    d: OPD_NONE,
    args: ARGS_NONE,
    target: TargetRule::None,
    cmp: false,
    mir_only: false,
};

const SHAPE_UNARY: OpShape = OpShape {
    dst: OPD_REG,
    a: OPD_VAL,
    b: OPD_NONE,
    c: OPD_NONE,
    d: OPD_NONE,
    args: ARGS_NONE,
    target: TargetRule::None,
    cmp: false,
    mir_only: false,
};

fn shape_of(op: Opcode) -> OpShape {
    match op {
        Opcode::Mov
        | Opcode::Alloc
        | Opcode::FSqrt
        | Opcode::IntToFloat
        | Opcode::FloatToInt
        | Opcode::Popcnt
        | Opcode::Clz
        | Opcode::Ctz => SHAPE_UNARY,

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
        | Opcode::Sar
        | Opcode::SetEq
        | Opcode::SetNe
        | Opcode::SetLt
        | Opcode::SetLe
        | Opcode::SetGt
        | Opcode::SetGe
        | Opcode::Load
        | Opcode::LoadByte
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FEq
        | Opcode::FNe
        | Opcode::FLt
        | Opcode::FLe
        | Opcode::AndNot
        | Opcode::AddChecked
        | Opcode::SubChecked
        | Opcode::MulChecked => SHAPE_BINARY,

        Opcode::Select => OpShape {
            dst: OPD_REG,
            a: OPD_VAL,
            b: OPD_VAL | OPD_OPT,
            c: OPD_VAL,
            d: OPD_VAL,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: true,
            mir_only: false,
        },
        Opcode::Call => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_ANY,
            target: TargetRule::Func,
            cmp: false,
            mir_only: false,
        },
        Opcode::Argv | Opcode::HeapMark | Opcode::ProfileBase => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::LoadParam | Opcode::FrameAddr => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_IMM,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::Phi => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::Store | Opcode::StoreByte => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_VAL,
            c: OPD_VAL,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::HeapReset => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::Sys => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_ANY,
            target: TargetRule::Sys,
            cmp: false,
            mir_only: false,
        },
        Opcode::Atomic => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_AT_LEAST_2,
            target: TargetRule::Atomic,
            cmp: false,
            mir_only: false,
        },
        Opcode::Spawn => OpShape {
            dst: OPD_NONE,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: 1,
            target: TargetRule::Func,
            cmp: false,
            mir_only: false,
        },
        Opcode::Join => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: 1,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::Fence => OpShape {
            dst: OPD_NONE,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::Fence,
            cmp: false,
            mir_only: false,
        },
        Opcode::Vector => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_VAL | OPD_OPT,
            b: OPD_VAL | OPD_OPT,
            c: OPD_VAL | OPD_OPT,
            d: OPD_VAL,
            args: ARGS_ANY,
            target: TargetRule::Vector,
            cmp: false,
            mir_only: false,
        },
        Opcode::RegionEnter => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: true,
        },
        Opcode::RegionExit | Opcode::FreeTop => OpShape {
            dst: OPD_NONE,
            a: OPD_REG,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: true,
        },
        Opcode::DataAddr => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::Data,
            cmp: false,
            mir_only: false,
        },
        Opcode::Prefetch => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_VAL,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::MMIORead => OpShape {
            dst: OPD_REG,
            a: OPD_VAL,
            b: OPD_IMM,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::MMIOWrite => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_IMM,
            c: OPD_VAL,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::FuncAddr => OpShape {
            dst: OPD_REG,
            a: OPD_NONE,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::Func,
            cmp: false,
            mir_only: false,
        },
        Opcode::CallIndirect => OpShape {
            dst: OPD_REG | OPD_OPT,
            a: OPD_REG,
            b: OPD_NONE,
            c: OPD_NONE,
            d: OPD_NONE,
            args: ARGS_ANY,
            target: TargetRule::Sig,
            cmp: false,
            mir_only: false,
        },
        Opcode::FrameLoad => OpShape {
            dst: OPD_REG,
            a: OPD_VAL,
            b: OPD_IMM,
            c: OPD_IMM,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::FrameStore => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_IMM,
            c: OPD_VAL,
            d: OPD_IMM,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::BlockLoad => OpShape {
            dst: OPD_REG,
            a: OPD_VAL,
            b: OPD_REG,
            c: OPD_IMM,
            d: OPD_NONE,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
        Opcode::BlockStore => OpShape {
            dst: OPD_NONE,
            a: OPD_VAL,
            b: OPD_REG,
            c: OPD_VAL,
            d: OPD_IMM,
            args: ARGS_NONE,
            target: TargetRule::None,
            cmp: false,
            mir_only: false,
        },
    }
}

/// Validates the operand shape of `inst`. In `lir` mode, `StackSlot` is permitted
/// wherever a register is permitted, and MIR-only opcodes are forbidden.
pub fn check_inst(inst: &Inst, lir: bool) -> Result<(), MirError> {
    let s = shape_of(inst.op);
    if lir && s.mir_only {
        return Err(MirError::msg(format!("{} survives lowering", inst.op)));
    }
    let check_field = |name: &str, v: Value, mut allow: u8| -> Result<(), MirError> {
        if lir && (allow & OPD_REG) != 0 {
            allow |= OPD_SLOT;
        }
        let ok = match v {
            Value::None => allow == OPD_NONE || (allow & OPD_OPT) != 0,
            Value::VReg(_) => (allow & OPD_REG) != 0,
            Value::Imm(_) => (allow & OPD_IMM) != 0,
            Value::StackSlot(_) => (allow & OPD_SLOT) != 0,
        };
        if !ok {
            return Err(MirError::msg(format!(
                "{}: operand {name} may not be {v}",
                inst.op
            )));
        }
        Ok(())
    };
    check_field("dst", inst.dst, s.dst)?;
    check_field("a", inst.a, s.a)?;
    check_field("b", inst.b, s.b)?;
    check_field("c", inst.c, s.c)?;
    check_field("d", inst.d, s.d)?;
    if (s.dst & OPD_REG) != 0 && (s.dst & OPD_OPT) == 0 && inst.dst.is_none() {
        return Err(MirError::msg(format!("{}: missing operand dst", inst.op)));
    }
    if inst.cmp != Cond::NZ && !s.cmp {
        return Err(MirError::msg(format!(
            "{}: unexpected condition {}",
            inst.op, inst.cmp
        )));
    }
    if inst.op == Opcode::Select {
        if inst.cmp == Cond::NZ && !inst.b.is_none() {
            return Err(MirError::msg("select.nz: operand b must be absent"));
        }
        if inst.cmp != Cond::NZ && inst.b.is_none() {
            return Err(MirError::msg(format!(
                "select.{}: missing operand b",
                inst.cmp
            )));
        }
    }
    if inst.op != Opcode::Phi && inst.phi.is_some() {
        return Err(MirError::msg(format!(
            "{}: phi arguments on a non-phi",
            inst.op
        )));
    }
    let n = inst.args.len();
    let bad_arity = match s.args {
        ARGS_NONE => n > 0,
        ARGS_ANY => false,
        ARGS_AT_LEAST_2 => n < 2,
        exact => n != exact as usize,
    };
    if bad_arity {
        return Err(MirError::msg(format!("{}: {n} arguments", inst.op)));
    }
    for (i, &v) in inst.args.iter().enumerate() {
        check_field(&format!("arg{i}"), v, OPD_VAL)?;
    }
    match s.target {
        TargetRule::None => {
            if !inst.target.is_empty() {
                return Err(MirError::msg(format!(
                    "{}: unexpected target {:?}",
                    inst.op, inst.target
                )));
            }
        }
        TargetRule::Func | TargetRule::Data => {
            if inst.target.is_empty() {
                return Err(MirError::msg(format!("{}: missing target", inst.op)));
            }
        }
        TargetRule::Sys => {
            if sys_arity(&inst.target) != Some(n) {
                return Err(MirError::msg(format!(
                    "system call {:?} with {n} arguments",
                    inst.target
                )));
            }
        }
        TargetRule::Atomic => {
            if atomic_arity(&inst.target) != Some(n) {
                return Err(MirError::msg(format!(
                    "atomic {:?} with {n} arguments",
                    inst.target
                )));
            }
        }
        TargetRule::Vector => {
            if inst.target.is_empty() {
                return Err(MirError::msg("vector: empty lane program"));
            }
        }
        TargetRule::Sig => {
            let sig = Signature::parse_sig_text(&inst.target)?;
            if sig.params.len() != n {
                return Err(MirError::msg(format!(
                    "{}: {n} arguments for signature {}",
                    inst.op, inst.target
                )));
            }
        }
        TargetRule::Fence => {
            if !inst.target.is_empty() && inst.target != FENCE_IO {
                return Err(MirError::msg(format!(
                    "fence: unknown kind {:?}",
                    inst.target
                )));
            }
        }
    }
    if matches!(inst.op, Opcode::MMIORead | Opcode::MMIOWrite)
        && let Value::Imm(w) = inst.b
        && !valid_mmio_width(w)
    {
        return Err(MirError::msg(format!("{}: invalid width {w}", inst.op)));
    }
    Ok(())
}

/// Validates a block terminator's operand shape.
pub fn check_term(t: &Term, lir: bool) -> Result<(), MirError> {
    let is_val = |v: Value| {
        matches!(v, Value::VReg(_) | Value::Imm(_)) || (lir && matches!(v, Value::StackSlot(_)))
    };
    match t.kind {
        TermKind::Return | TermKind::Exit => {
            if !is_val(t.value) {
                return Err(MirError::msg("missing return/exit value"));
            }
        }
        TermKind::Branch => {
            if t.then_label.is_empty() || !t.else_label.is_empty() {
                return Err(MirError::msg(format!(
                    "branch with targets {:?}, {:?}",
                    t.then_label, t.else_label
                )));
            }
        }
        TermKind::If => {
            if !is_val(t.a) {
                return Err(MirError::msg("conditional branch without operand a"));
            }
            if (t.cmp == Cond::NZ) != t.b.is_none() || (!t.b.is_none() && !is_val(t.b)) {
                return Err(MirError::msg(format!(
                    "conditional branch {} with operand b {}",
                    t.cmp, t.b
                )));
            }
            if t.then_label.is_empty() || t.else_label.is_empty() {
                return Err(MirError::msg("conditional branch missing target label"));
            }
        }
    }
    Ok(())
}
