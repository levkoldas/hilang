//! Target register file definitions, ABI calling-convention placement,
//! per-instruction clobber masks, and stack-frame sizing.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use crate::types::{Class, Features, Function, Inst, MirError, Module, Opcode, Signature, Target, Value};

// Hardware register color numbers shared with `hi-encode` and `hi-codegen`.

// x86-64 GPRs (0..=15) and XMMs (16..=31)
pub const X86_RAX: u32 = 0;
pub const X86_RCX: u32 = 1;
pub const X86_RDX: u32 = 2;
pub const X86_RBX: u32 = 3;
pub const X86_RSP: u32 = 4;
pub const X86_RBP: u32 = 5;
pub const X86_RSI: u32 = 6;
pub const X86_RDI: u32 = 7;
pub const X86_R8: u32 = 8;
pub const X86_R9: u32 = 9;
pub const X86_R10: u32 = 10;
pub const X86_R11: u32 = 11;
pub const X86_R12: u32 = 12;
pub const X86_R13: u32 = 13;
pub const X86_R14: u32 = 14;
pub const X86_R15: u32 = 15;
pub const X86_XMM0: u32 = 16;

// AArch64 GPRs (0..=31) and SIMD/FP V0..V31 (32..=63)
pub const ARM_X0: u32 = 0;
pub const ARM_X8: u32 = 8;
pub const ARM_X9: u32 = 9;
pub const ARM_X15: u32 = 15;
pub const ARM_X19: u32 = 19;
pub const ARM_X26: u32 = 26;
pub const ARM_X27: u32 = 27;
pub const ARM_X28: u32 = 28;
pub const ARM_V0: u32 = 32;

// RISC-V LP64D GPRs (0..=31) and FP F0..F31 (32..=63)
pub const RISCV_S0: u32 = 8;
pub const RISCV_S1: u32 = 9;
pub const RISCV_A0: u32 = 10;
pub const RISCV_A7: u32 = 17;
pub const RISCV_S2: u32 = 18;
pub const RISCV_S9: u32 = 25;
pub const RISCV_S10: u32 = 26;
pub const RISCV_S11: u32 = 27;
pub const RISCV_T3: u32 = 28;
pub const RISCV_T4: u32 = 29;
pub const RISCV_T6: u32 = 31;
pub const RISCV_F0: u32 = 32;

// eBPF registers (0..=10)
pub const BPF_R0: u32 = 0;
pub const BPF_R1: u32 = 1;
pub const BPF_R2: u32 = 2;
pub const BPF_R3: u32 = 3;
pub const BPF_R4: u32 = 4;
pub const BPF_R5: u32 = 5;
pub const BPF_R6: u32 = 6;
pub const BPF_R7: u32 = 7;
pub const BPF_R8: u32 = 8;
pub const BPF_R9: u32 = 9;

/// Target register file specification used by the register allocator,
/// Rideau-Leroy allocation verifier, LIR validator, and native encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegFile {
    /// Bitmask of all allocatable register colors (GPR + FP).
    pub avail: u64,
    /// Subset of `avail` representing floating-point registers.
    pub fp_avail: u64,
    /// Bitmask of caller-saved colors clobbered by calls.
    pub caller_saved: u64,
    /// Bitmask clobbered by `Div`, `Mod`, `MulHi`, `UMulHi`.
    pub div_clobber: u64,
    /// Bitmask clobbered by `SetEq..SetGe`.
    pub set_clobber: u64,
    /// Bitmask clobbered by variable-count `Shl`/`Sar`.
    pub shift_clobber: u64,
    /// Bitmask clobbered by `Atomic`.
    pub atomic_clobber: u64,
    /// Bitmask clobbered by `Vector`.
    pub vector_clobber: u64,
    /// Preferred color selection order when no hint applies.
    pub order: Vec<u32>,
    /// Colors in which integer call arguments are passed.
    pub arg_color: Vec<u32>,
    /// Color holding integer return value (`-1` if none).
    pub ret_color: i32,
    /// Colors in which float call arguments are passed (empty = pass as int).
    pub fp_arg_color: Vec<u32>,
    /// Color holding float return value when `fp_arg_color` is non-empty.
    pub fp_ret_color: i32,
    /// Fixed color for `Div` result (`-1` if unconstrained).
    pub quot_color: i32,
    /// Fixed color for `Mod` result (`-1` if unconstrained).
    pub rem_color: i32,
    /// Fixed color for variable shift count (`-1` if unconstrained).
    pub count_color: i32,
}

impl RegFile {
    #[inline]
    pub const fn count(&self) -> u32 {
        self.avail.count_ones()
    }

    #[inline]
    pub const fn gpr_avail(&self) -> u64 {
        self.avail & !self.fp_avail
    }

    #[inline]
    pub const fn callee_saved(&self) -> u64 {
        self.avail & !self.caller_saved
    }

    /// Computes parameter locations for `sig`: `>= 0` is a color, `-1 - k` is outgoing stack word `k`.
    pub fn arg_locs(&self, sig: &Signature) -> Vec<i32> {
        if let Some(cc) = &sig.c {
            return cc.locs.clone();
        }
        let mut out = Vec::with_capacity(sig.params.len());
        let (mut ints, mut floats, mut stack) = (0usize, 0usize, 0i32);
        for &c in &sig.params {
            if c == Class::Float && !self.fp_arg_color.is_empty() {
                if floats < self.fp_arg_color.len() {
                    out.push(self.fp_arg_color[floats] as i32);
                    floats += 1;
                    continue;
                }
            } else if ints < self.arg_color.len() {
                out.push(self.arg_color[ints] as i32);
                ints += 1;
                continue;
            }
            out.push(-1 - stack);
            stack += 1;
        }
        out
    }

    /// Number of outgoing stack argument words for `sig`.
    pub fn stack_args(&self, sig: &Signature) -> usize {
        if let Some(cc) = &sig.c {
            return cc.stack.max(0) as usize;
        }
        self.arg_locs(sig).into_iter().filter(|&l| l < 0).count()
    }

    /// Number of callee-popped stack words (16-byte aligned).
    pub fn popped(&self, sig: &Signature) -> usize {
        if sig.c.is_some() {
            return 0;
        }
        (self.stack_args(sig) + 1) & !1
    }

    /// Color in which the result of calling `sig` is returned.
    pub fn result_color(&self, sig: &Signature) -> i32 {
        if let Some(cc) = &sig.c
            && let Some(&first) = cc.results.first()
        {
            return first;
        }
        if sig.result == Class::Float && !self.fp_arg_color.is_empty() {
            return self.fp_ret_color;
        }
        self.ret_color
    }
}

fn mask_of(colors: &[u32]) -> u64 {
    let mut m = 0u64;
    for &c in colors {
        m |= 1u64 << c;
    }
    m
}

fn color_range(lo: u32, hi: u32) -> Vec<u32> {
    (lo..=hi).collect()
}

fn base_x86() -> RegFile {
    let gprs = vec![
        X86_RAX, X86_RCX, X86_RDX, X86_RBX, X86_RBP, X86_RSI, X86_RDI, X86_R8, X86_R9, X86_R12,
        X86_R13, X86_R14, X86_R15,
    ];
    let xmms = color_range(X86_XMM0, X86_XMM0 + 13);
    let mut all = gprs.clone();
    all.extend_from_slice(&xmms);
    let mut caller = vec![X86_RAX, X86_RCX, X86_RDX, X86_RSI, X86_RDI, X86_R8, X86_R9];
    caller.extend_from_slice(&xmms);
    let mut order = vec![
        X86_RAX, X86_RCX, X86_RDX, X86_RSI, X86_RDI, X86_R8, X86_R9, X86_RBX, X86_RBP, X86_R12,
        X86_R13, X86_R14, X86_R15,
    ];
    order.extend(color_range(X86_XMM0 + 8, X86_XMM0 + 13));
    order.extend(color_range(X86_XMM0, X86_XMM0 + 7));
    RegFile {
        avail: mask_of(&all),
        fp_avail: mask_of(&xmms),
        caller_saved: mask_of(&caller),
        div_clobber: mask_of(&[X86_RAX, X86_RDX]),
        set_clobber: 0,
        shift_clobber: mask_of(&[X86_RCX]),
        atomic_clobber: mask_of(&[X86_RAX]),
        vector_clobber: mask_of(&xmms),
        order,
        arg_color: vec![X86_RDI, X86_RSI, X86_RDX, X86_RCX, X86_R8, X86_R9],
        ret_color: X86_RAX as i32,
        fp_arg_color: color_range(X86_XMM0, X86_XMM0 + 7),
        fp_ret_color: X86_XMM0 as i32,
        quot_color: X86_RAX as i32,
        rem_color: X86_RDX as i32,
        count_color: X86_RCX as i32,
    }
}

fn base_arm() -> RegFile {
    let mut all = Vec::new();
    all.extend(color_range(ARM_X0, 7));
    all.extend(color_range(ARM_X9, ARM_X15));
    all.extend(color_range(ARM_X19, ARM_X28));
    let mut fp = Vec::new();
    fp.extend(color_range(ARM_V0, ARM_V0 + 15));
    fp.extend(color_range(ARM_V0 + 18, ARM_V0 + 31));
    all.extend_from_slice(&fp);
    let mut caller = Vec::new();
    caller.extend(color_range(ARM_X0, 7));
    caller.extend(color_range(ARM_X9, ARM_X15));
    caller.extend(color_range(ARM_V0, ARM_V0 + 7));
    caller.extend(color_range(ARM_V0 + 18, ARM_V0 + 31));
    let mut vec_clob = vec![ARM_X9, 10, 11, 12];
    vec_clob.extend(color_range(ARM_V0, ARM_V0 + 7));
    vec_clob.extend(color_range(ARM_V0 + 18, ARM_V0 + 25));
    let mut order = Vec::new();
    order.extend(color_range(ARM_X9, ARM_X15));
    order.extend(color_range(ARM_X0, 7));
    order.extend(color_range(ARM_X19, ARM_X28));
    order.extend(color_range(ARM_V0 + 18, ARM_V0 + 31));
    order.extend(color_range(ARM_V0, ARM_V0 + 7));
    order.extend(color_range(ARM_V0 + 8, ARM_V0 + 15));
    RegFile {
        avail: mask_of(&all),
        fp_avail: mask_of(&fp),
        caller_saved: mask_of(&caller),
        div_clobber: 0,
        set_clobber: 0,
        shift_clobber: 0,
        atomic_clobber: mask_of(&[ARM_X9, 10]),
        vector_clobber: mask_of(&vec_clob),
        order,
        arg_color: color_range(ARM_X0, 7),
        ret_color: ARM_X0 as i32,
        fp_arg_color: color_range(ARM_V0, ARM_V0 + 7),
        fp_ret_color: ARM_V0 as i32,
        quot_color: -1,
        rem_color: -1,
        count_color: -1,
    }
}

fn base_riscv() -> RegFile {
    let mut all = Vec::new();
    all.extend(color_range(RISCV_S0, RISCV_S1));
    all.extend(color_range(RISCV_A0, RISCV_A7));
    all.extend(color_range(RISCV_S2, RISCV_S11));
    all.extend(color_range(RISCV_T3, RISCV_T6));
    let fp = color_range(RISCV_F0 + 2, RISCV_F0 + 31);
    all.extend_from_slice(&fp);
    let mut caller = Vec::new();
    caller.extend(color_range(RISCV_A0, RISCV_A7));
    caller.extend(color_range(RISCV_T3, RISCV_T6));
    caller.extend(color_range(RISCV_F0 + 2, RISCV_F0 + 7));
    caller.extend(color_range(RISCV_F0 + 10, RISCV_F0 + 17));
    caller.extend(color_range(RISCV_F0 + 28, RISCV_F0 + 31));
    let mut order = Vec::new();
    order.extend(color_range(RISCV_T3, RISCV_T6));
    order.extend(color_range(RISCV_A0, RISCV_A7));
    order.extend(color_range(RISCV_S0, RISCV_S1));
    order.extend(color_range(RISCV_S2, RISCV_S11));
    order.extend(color_range(RISCV_F0 + 2, RISCV_F0 + 7));
    order.extend(color_range(RISCV_F0 + 28, RISCV_F0 + 31));
    order.extend(color_range(RISCV_F0 + 10, RISCV_F0 + 17));
    order.extend(color_range(RISCV_F0 + 8, RISCV_F0 + 9));
    order.extend(color_range(RISCV_F0 + 18, RISCV_F0 + 27));
    RegFile {
        avail: mask_of(&all),
        fp_avail: mask_of(&fp),
        caller_saved: mask_of(&caller),
        div_clobber: 0,
        set_clobber: 0,
        shift_clobber: 0,
        atomic_clobber: mask_of(&[RISCV_T3, RISCV_T4]),
        vector_clobber: mask_of(&color_range(RISCV_T3, RISCV_T6)),
        order,
        arg_color: color_range(RISCV_A0, RISCV_A7),
        ret_color: RISCV_A0 as i32,
        fp_arg_color: color_range(RISCV_F0 + 10, RISCV_F0 + 17),
        fp_ret_color: (RISCV_F0 + 10) as i32,
        quot_color: -1,
        rem_color: -1,
        count_color: -1,
    }
}

fn base_bpf() -> RegFile {
    let regs = vec![BPF_R0, BPF_R1, BPF_R2, BPF_R3, BPF_R6, BPF_R7, BPF_R8, BPF_R9];
    RegFile {
        avail: mask_of(&regs),
        fp_avail: 0,
        caller_saved: mask_of(&[BPF_R0, BPF_R1, BPF_R2, BPF_R3]),
        div_clobber: 0,
        set_clobber: 0,
        shift_clobber: 0,
        atomic_clobber: 0,
        vector_clobber: 0,
        order: regs,
        arg_color: vec![BPF_R1, BPF_R2, BPF_R3, BPF_R4, BPF_R5],
        ret_color: BPF_R0 as i32,
        fp_arg_color: Vec::new(),
        fp_ret_color: -1,
        quot_color: -1,
        rem_color: -1,
        count_color: -1,
    }
}

fn base_wasm() -> RegFile {
    RegFile {
        avail: u64::MAX,
        fp_avail: 0,
        caller_saved: 0,
        div_clobber: 0,
        set_clobber: 0,
        shift_clobber: 0,
        atomic_clobber: 0,
        vector_clobber: 0,
        order: color_range(0, 63),
        arg_color: Vec::new(),
        ret_color: -1,
        fp_arg_color: Vec::new(),
        fp_ret_color: -1,
        quot_color: -1,
        rem_color: -1,
        count_color: -1,
    }
}

fn build_variants(
    base: RegFile,
    heap_regs: u64,
    profile_regs: u64,
    bmi2_fn: Option<fn(&mut RegFile)>,
) -> [RegFile; 8] {
    std::array::from_fn(|i| {
        let heap = (i & 1) != 0;
        let profile = (i & 2) != 0;
        let with_bmi2 = (i & 4) != 0;
        let mut r = base.clone();
        let mut reserved = 0u64;
        if heap || profile {
            reserved |= heap_regs;
        }
        if profile {
            reserved |= profile_regs;
        }
        r.avail &= !reserved;
        r.order.retain(|&c| (reserved & (1u64 << c)) == 0);
        if with_bmi2 && let Some(f) = bmi2_fn {
            f(&mut r);
        }
        r
    })
}

static X86_FILES: LazyLock<[RegFile; 8]> = LazyLock::new(|| {
    build_variants(
        base_x86(),
        mask_of(&[X86_R14, X86_R15]),
        mask_of(&[X86_R13]),
        Some(|r| {
            r.shift_clobber = 0;
            r.count_color = -1;
        }),
    )
});

static ARM_FILES: LazyLock<[RegFile; 8]> = LazyLock::new(|| {
    build_variants(
        base_arm(),
        mask_of(&[ARM_X27, ARM_X28]),
        mask_of(&[ARM_X26]),
        None,
    )
});

static RISCV_FILES: LazyLock<[RegFile; 8]> = LazyLock::new(|| {
    build_variants(
        base_riscv(),
        mask_of(&[RISCV_S10, RISCV_S11]),
        mask_of(&[RISCV_S9]),
        None,
    )
});

static BPF_FILE: LazyLock<RegFile> = LazyLock::new(base_bpf);
static WASM_FILE: LazyLock<RegFile> = LazyLock::new(base_wasm);

fn module_file_index(m: &Module) -> usize {
    let mut idx = 0usize;
    if m.heap {
        idx |= 1;
    }
    if m.heap && m.profile_bytes > 0 {
        idx |= 2;
    }
    if m.target == Target::X86_64 && m.cpu.contains(Features::BMI2) {
        idx |= 4;
    }
    idx
}

/// Returns the [`RegFile`] active for module `m`.
pub fn reg_file_of(m: &Module) -> &'static RegFile {
    match m.target {
        Target::X86_64 => &X86_FILES[module_file_index(m)],
        Target::AArch64 => &ARM_FILES[module_file_index(m)],
        Target::RiscV64 => &RISCV_FILES[module_file_index(m)],
        Target::Bpf => &BPF_FILE,
        Target::Wasm32 | Target::Wasm64 => &WASM_FILE,
    }
}

/// Canonical serialization key identifying `m`'s register file for `equations` claims.
pub fn reg_file_key(m: &Module) -> String {
    match m.target {
        Target::X86_64 | Target::AArch64 | Target::RiscV64 => {
            format!("{}:{}", m.target.as_str(), module_file_index(m))
        }
        Target::Bpf | Target::Wasm32 | Target::Wasm64 => m.target.as_str().to_owned(),
    }
}

/// Resolves a register file key produced by [`reg_file_key`].
pub fn reg_file_by_key(key: &str) -> Result<&'static RegFile, MirError> {
    if let Some((target, idx_s)) = key.split_once(':') {
        let idx: usize = idx_s
            .parse()
            .map_err(|_| MirError::msg(format!("backend: bad register file {key:?}")))?;
        if idx >= 8 {
            return Err(MirError::msg(format!("backend: bad register file {key:?}")));
        }
        return match target {
            "x86_64" => Ok(&X86_FILES[idx]),
            "aarch64" => Ok(&ARM_FILES[idx]),
            "riscv64" => Ok(&RISCV_FILES[idx]),
            _ => Err(MirError::msg(format!("backend: bad register file {key:?}"))),
        };
    }
    match key {
        "bpf" => Ok(&BPF_FILE),
        "wasm32" | "wasm64" => Ok(&WASM_FILE),
        _ => Err(MirError::msg(format!("backend: bad register file {key:?}"))),
    }
}

/// Returns the bitmask of physical register colors clobbered by executing `inst`.
pub fn clobber_mask(rf: &RegFile, inst: &Inst) -> u64 {
    match inst.op {
        Opcode::Call | Opcode::CallIndirect | Opcode::Sys | Opcode::Spawn | Opcode::Join => {
            rf.caller_saved
        }
        Opcode::Div | Opcode::Mod | Opcode::MulHi | Opcode::UMulHi => rf.div_clobber,
        Opcode::Shl | Opcode::Sar => {
            if inst.b.is_imm() {
                0
            } else {
                rf.shift_clobber
            }
        }
        Opcode::SetEq
        | Opcode::SetNe
        | Opcode::SetLt
        | Opcode::SetLe
        | Opcode::SetGt
        | Opcode::SetGe => rf.set_clobber,
        Opcode::Atomic => rf.atomic_clobber,
        Opcode::Vector => rf.vector_clobber,
        _ => 0,
    }
}

/// Computes the stack frame byte size required by allocated function `fn_`.
pub fn frame_for(func: &Function, sigs: &BTreeMap<String, Signature>) -> usize {
    let mut max_spill = 0usize;
    let mut max_out_args = 0usize;
    for b in &func.blocks {
        for inst in &b.insts {
            let mut check = |v: Value| {
                if let Value::StackSlot(off) = v {
                    max_spill = max_spill.max(off as usize + 8);
                }
            };
            check(inst.dst);
            crate::ops::for_each_use(inst, &mut check);
            if inst.op == Opcode::Call
                && let Some(sig) = sigs.get(&inst.target)
            {
                let out_words = if let Some(cc) = &sig.c {
                    cc.stack.max(0) as usize
                } else {
                    sig.params.len().saturating_sub(6)
                };
                max_out_args = max_out_args.max(out_words * 8);
            }
        }
        crate::ops::for_each_term_use(&b.term, |v| {
            if let Value::StackSlot(off) = v {
                max_spill = max_spill.max(off as usize + 8);
            }
        });
    }
    let total = max_spill + max_out_args;
    (total + 15) & !15
}
