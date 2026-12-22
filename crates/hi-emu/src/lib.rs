//! `hi-emu` — Freestanding x86-64 Machine Emulator (`iced-x86`), BTF Validator,
//! RFC 9669 eBPF Static Structural & Path-Sensitive Verifier (`Tnum` + intervals),
//! eBPF ELF Loader, Kernel Map Implementations, and eBPF VM.

pub mod bpf;
pub mod bpf_maps;
pub mod bpf_verify;
pub mod btf;
pub mod error;
pub mod x86emu;

pub use bpf::{
    BpfFunc, BpfLine, BpfObject, BpfResult, BpfRun, R_BPF_64_32, R_BPF_64_64, run_bpf, run_bpf_raw,
};
pub use bpf_maps::{
    BPF_NUM_CPU, BpfMap, BpfMapType, ERRNO_E2BIG, ERRNO_EAGAIN, ERRNO_EEXIST, ERRNO_EFAULT,
    ERRNO_EINVAL, ERRNO_ENOENT,
};
pub use bpf_verify::{
    BPF_ATOMIC_CMPXCHG, BPF_ATOMIC_FETCH, BPF_ATOMIC_XCHG, BPF_CLASS_MASK, BPF_CLS_ALU,
    BPF_CLS_ALU64, BPF_CLS_JMP, BPF_CLS_JMP32, BPF_CLS_LD, BPF_CLS_LDX, BPF_CLS_ST, BPF_CLS_STX,
    BPF_FRAME_ROUND, BPF_JMP_CALL, BPF_JMP_EXIT, BPF_JMP_JA, BPF_JMP_JEQ, BPF_JMP_JGE, BPF_JMP_JGT,
    BPF_JMP_JLE, BPF_JMP_JLT, BPF_JMP_JNE, BPF_JMP_JSET, BPF_JMP_JSGE, BPF_JMP_JSGT, BPF_JMP_JSLE,
    BPF_JMP_JSLT, BPF_MAX_FRAMES, BPF_MAX_INSNS, BPF_MAX_STEPS, BPF_MODE_ATOMIC, BPF_MODE_IMM,
    BPF_MODE_MEM, BPF_MODE_MEMSX, BPF_OP_ADD, BPF_OP_AND, BPF_OP_ARSH, BPF_OP_DIV, BPF_OP_END,
    BPF_OP_LSH,
    BPF_OP_MOD, BPF_OP_MOV, BPF_OP_MUL, BPF_OP_NEG, BPF_OP_OR, BPF_OP_RSH, BPF_OP_SUB, BPF_OP_XOR,
    BPF_PSEUDO_CALL_SRC, BPF_PSEUDO_MAP_FD, BPF_SIZE_B, BPF_SIZE_DW, BPF_SIZE_H, BPF_SIZE_W,
    BPF_SRC_K, BPF_SRC_X, BPF_STACK_BYTES, BpfBounds, BpfContext, BpfEnv, BpfHelperProto, BpfInsn,
    BpfMapMeta, MAX_PACKET_OFF, RegType, Tnum, bpf_access_size, bpf_gpl_compatible,
    bpf_subprog_starts, decode_bpf, lookup_helper, verify_bpf, verify_bpf_insns,
    verify_bpf_paths, verify_bpf_structural,
};
pub use btf::{
    BTF_MAGIC, Btf, BtfExt, BtfFuncInfo, BtfKind, BtfLineInfo, BtfMember, BtfType, is_btf_ident,
    is_btf_section_name,
};
pub use error::EmuError;
pub use x86emu::{
    MemPerm, MmioAccess, MmioDevice, X86_FLAG_AF, X86_FLAG_CF, X86_FLAG_DF, X86_FLAG_IF,
    X86_FLAG_OF, X86_FLAG_PF, X86_FLAG_SF, X86_FLAG_ZF, X86_FREESTANDING_BASE, X86_MAX_STEPS,
    X86_MMIO_UART_BASE, X86_MMIO_UART_SIZE, X86Machine, X86Outcome, run_x86_bin, run_x86_elf,
    run_x86_hex,
};
