//! Error types for the `hi-emu` freestanding x86-64 emulator, BTF validator,
//! eBPF verifier, and eBPF VM.

use thiserror::Error;

/// Unified error type returned by `hi-emu` loaders, validators, verifiers, and VMs.
#[derive(Debug, Error)]
pub enum EmuError {
    /// Freestanding x86-64 emulator error (ELF/binary/HEX load, decode, IDT, step limit).
    #[error("x86emu: {0}")]
    X86(String),

    /// BTF / `.BTF.ext` parsing or validation error.
    #[error("btf: {0}")]
    Btf(String),

    /// eBPF ELF object loading, relocation, or map definition error.
    #[error("bpf elf: {0}")]
    BpfLoad(String),

    /// eBPF map validation or user-space operation error.
    #[error("bpf map: {0}")]
    BpfMap(String),

    /// eBPF static structural or path-sensitive verification error.
    #[error("bpf verify: {0}")]
    BpfVerify(String),

    /// eBPF VM runtime execution error.
    #[error("bpf exec: {0}")]
    BpfExec(String),
}

impl EmuError {
    pub(crate) fn x86(msg: impl Into<String>) -> Self {
        Self::X86(msg.into())
    }

    pub(crate) fn btf(msg: impl Into<String>) -> Self {
        Self::Btf(msg.into())
    }

    pub(crate) fn bpf_load(msg: impl Into<String>) -> Self {
        Self::BpfLoad(msg.into())
    }

    pub(crate) fn bpf_map(msg: impl Into<String>) -> Self {
        Self::BpfMap(msg.into())
    }

    pub(crate) fn bpf_verify(msg: impl Into<String>) -> Self {
        Self::BpfVerify(msg.into())
    }

    pub(crate) fn bpf_exec(msg: impl Into<String>) -> Self {
        Self::BpfExec(msg.into())
    }
}
