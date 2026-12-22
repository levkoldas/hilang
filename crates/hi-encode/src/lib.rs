//! `hi-encode` — State-of-the-art, Rayon-parallelized Native ISA Encoder &
//! Machine-Code Lifting/Validation crate for HILANG.
//!
//! Targets:
//! - **x86-64** (`encode_x86_64`) — System V / HILANG ABI, SSE2/AVX2 vector ops,
//!   CET/IBT `endbr64`, >4096 B stack probes, decoded & lifted via `iced-x86`.
//! - **AArch64** (`encode_aarch64`) — AAPCS64 / HILANG ABI, NEON vector loops,
//!   LSE/LL-SC atomics, >4096 B stack probes, decoded & lifted via `disarm64`.
//! - **RISC-V 64** (`encode_riscv64`) — LP64D / HILANG ABI, Zba/Zbb/Zicond/Zicbop
//!   & RVV 1.0 strip-mined vectors, >4096 B stack probes, decoded & lifted via `riscv-decode`.
//! - **WebAssembly** (`encode_wasm`) — `wasm32-wasi`, `wasm32-wasi-threads`,
//!   `wasm64-wasi`, emitted via `wasm-encoder` with full WASI + 77-byte errno table,
//!   `wasm64` window copying, `argv`, Ramsey's Beyond Relooper CFG structuring,
//!   `return_call`, and SIMD128, validated via `wasmparser`.
//! - **eBPF** (`encode_bpf`) — RFC 9669 little-endian 64-bit instructions,
//!   512-byte stack frames, map `LDDW` relocs, and helper calls.

mod common;
pub mod debug;
mod decode;
mod encode_aarch64;
mod encode_bpf;
mod encode_riscv64;
mod encode_wasm;
mod encode_x86_64;
mod lift;
pub mod lift_llvm;
pub mod listing;
mod validate;
mod vg_alloc;

use std::ops::Deref;

use hi_hash::Hash;
use hi_mir::{
    DebugInfo, DebugInfoExt, FuncCfi, FuncMapExt, Module, Object, Options, Report, Target,
};

pub use common::EncodeError;
pub use debug::{
    bind_inline_param, build_debug_info_ext, build_func_cfi, build_inline_ranges,
    build_param_ranges, dwarf_reg, intersect_ranges,
};
pub use decode::{bpf_check_opcode, decode_bpf, hilang_wasm_features, validate_wasm_binary};
pub use encode_bpf::{BpfContext, bpf_context_of, bpf_symbol, check_ctx_access};
pub use encode_wasm::{WASI_ERRNOS, wasi_to_neg_linux_errno};
pub use lift_llvm::{LlvmObject, load_llvm_object, validate_llvm_object};
pub use listing::{format_assembly, format_object_assembly};
pub use validate::{
    REL_DECODED, REL_WASM_VALIDATED, all_claim_checkers, check_decoded_payload,
    check_wasm_validated_payload, validate_cf_protect, validate_cf_protect_ext, validate_machine,
    validate_machine_ext,
};
pub use vg_alloc::{
    LIFTED_ENTRY_SPAN, NON_TAIL_CALL_SCOPE, TAIL_JUMP_SCOPE, check_tail_jumps, prove_lifted,
};

/// Extended encoded object carrying the relocatable [`Object`] alongside
/// per-function indirect/MMIO metadata ([`FuncMapExt`]) and DWARF 5 parameter
/// location lists, inline ranges, and `.eh_frame` CFI unwind tables ([`DebugInfoExt`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EncodedObject {
    pub object: Object,
    pub funcs_ext: Vec<FuncMapExt>,
    pub debug_ext: DebugInfoExt,
}

impl EncodedObject {
    #[inline]
    pub fn object(&self) -> &Object {
        &self.object
    }

    #[inline]
    pub fn into_object(self) -> Object {
        self.object
    }

    #[inline]
    pub fn funcs_ext(&self) -> &[FuncMapExt] {
        &self.funcs_ext
    }

    #[inline]
    pub fn debug_ext(&self) -> &DebugInfoExt {
        &self.debug_ext
    }

    #[inline]
    pub fn cfi(&self) -> &[FuncCfi] {
        &self.debug_ext.cfi
    }
}

impl Deref for EncodedObject {
    type Target = Object;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.object
    }
}

impl AsRef<Object> for EncodedObject {
    #[inline]
    fn as_ref(&self) -> &Object {
        &self.object
    }
}

/// Encodes an allocated LIR [`Module`] into an [`EncodedObject`] carrying the
/// relocatable [`Object`], [`FuncMapExt`] indirect/device metadata, and populated
/// [`DebugInfoExt`] (multi-range DWARF 5 parameter locations, inline ranges, and
/// `.eh_frame` CFI records).
pub fn encode_object_ext(m: &Module) -> Result<EncodedObject, EncodeError> {
    let mut obj = Object {
        target: m.target,
        entry: m.entry.clone(),
        exports: m.exports.clone(),
        interrupts: m.interrupts.clone(),
        bpf: m.bpf.clone(),
        rodata: m.rodata.bytes.clone(),
        data_syms: m.rodata.syms.clone(),
        bss: m.rodata.bss_size,
        bss_syms: m.rodata.bss.clone(),
        ..Object::default()
    };

    let funcs_ext = match m.target {
        Target::X86_64 => {
            let enc = encode_x86_64::encode_module(m)?;
            obj.text = enc.text;
            obj.funcs = enc.funcs;
            obj.relocs = enc.relocs;
            obj.debug = DebugInfo {
                lines: enc.lines,
                spans: m.spans.clone(),
                funcs: enc.debug_funcs,
            };
            enc.funcs_ext
        }
        Target::AArch64 => {
            let enc = encode_aarch64::encode_module(m)?;
            obj.text = enc.text;
            obj.funcs = enc.funcs;
            obj.relocs = enc.relocs;
            obj.debug = DebugInfo {
                lines: enc.lines,
                spans: m.spans.clone(),
                funcs: enc.debug_funcs,
            };
            enc.funcs_ext
        }
        Target::RiscV64 => {
            let enc = encode_riscv64::encode_module(m)?;
            obj.text = enc.text;
            obj.funcs = enc.funcs;
            obj.relocs = enc.relocs;
            obj.debug = DebugInfo {
                lines: enc.lines,
                spans: m.spans.clone(),
                funcs: enc.debug_funcs,
            };
            enc.funcs_ext
        }
        Target::Wasm32 => {
            let enc = encode_wasm::encode_module(m, false)?;
            obj.text = enc.bytes;
            obj.funcs = enc.funcs;
            obj.funcs
                .iter()
                .cloned()
                .map(|base| FuncMapExt {
                    base,
                    ..FuncMapExt::default()
                })
                .collect()
        }
        Target::Wasm64 => {
            let enc = encode_wasm::encode_module(m, true)?;
            obj.text = enc.bytes;
            obj.funcs = enc.funcs;
            obj.funcs
                .iter()
                .cloned()
                .map(|base| FuncMapExt {
                    base,
                    ..FuncMapExt::default()
                })
                .collect()
        }
        Target::Bpf => {
            let enc = encode_bpf::encode_module(m)?;
            obj.text = enc.text;
            obj.funcs = enc.funcs;
            obj.relocs = enc.relocs;
            obj.debug = DebugInfo {
                lines: enc.lines,
                spans: m.spans.clone(),
                funcs: enc.debug_funcs,
            };
            obj.funcs
                .iter()
                .cloned()
                .map(|base| FuncMapExt {
                    base,
                    ..FuncMapExt::default()
                })
                .collect()
        }
    };

    let debug_ext = debug::build_debug_info_ext(m, &obj);
    Ok(EncodedObject {
        object: obj,
        funcs_ext,
        debug_ext,
    })
}

/// Encodes an allocated LIR [`Module`] into a relocatable [`Object`] for
/// `m.target`, parallelizing per-function encoding across Rayon workers and
/// deterministically concatenating and patching intra-module references.
pub fn encode_object(m: &Module) -> Result<Object, EncodeError> {
    Ok(encode_object_ext(m)?.into_object())
}

/// Runs the complete end-to-end backend pipeline returning an [`EncodedObject`]:
/// `compile_to_lir` → `encode_object_ext` → `validate_machine_ext` → `validate_cf_protect_ext`.
pub fn emit_ext(
    md: hi_kernel::ModuleData,
    core_hash: Hash,
    opts: Options,
    _engine: &hi_query::Engine,
) -> Result<(EncodedObject, Report), EncodeError> {
    let (m, mut report) = hi_mir::compile_to_lir(md, core_hash, &opts)?;
    let enc = encode_object_ext(&m)?;
    validate_machine_ext(&m, &enc, &mut report)?;
    validate_cf_protect_ext(&m, &enc, &mut report)?;
    Ok((enc, report))
}

/// Runs the complete end-to-end backend pipeline:
/// `compile_to_lir` → `encode_object_ext` → `validate_machine_ext` → `validate_cf_protect_ext`.
pub fn emit(
    md: hi_kernel::ModuleData,
    core_hash: Hash,
    opts: Options,
    engine: &hi_query::Engine,
) -> Result<(Object, Report), EncodeError> {
    let (enc, report) = emit_ext(md, core_hash, opts, engine)?;
    Ok((enc.into_object(), report))
}
