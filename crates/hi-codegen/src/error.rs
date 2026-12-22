//! Error types for `hi-codegen` (target codegen, ELF/DWARF/BTF/Wasm emission,
//! firmware images, LLVM IR lowering, and deterministic static linking).

use thiserror::Error;

/// Unified error type returned across `hi-codegen`.
#[derive(Debug, Error)]
pub enum CodegenError {
    #[error("codegen: unsupported target triple {triple:?}")]
    UnsupportedTarget { triple: String },

    #[error("codegen: target mismatch: {0}")]
    TargetMismatch(String),

    #[error("codegen: {0}")]
    Codegen(String),

    #[error("dwarf: {0}")]
    Dwarf(String),

    #[error("bpf: {0}")]
    Bpf(String),

    #[error("wasm: {0}")]
    Wasm(String),

    #[error("image: {0}")]
    Image(String),

    #[error("link: {0}")]
    Link(String),

    #[error("link: undefined symbols: {0}")]
    UndefinedSymbols(String),

    #[error("link: duplicate symbol {symbol:?} in {first} and {second}")]
    DuplicateSymbol {
        symbol: String,
        first: String,
        second: String,
    },

    #[error("llvm: untranslated operation {op} (profiling uses the custom backend)")]
    UntranslatedLlvmOp { op: String },

    #[error("llvm: required tool {tool:?} not found on PATH")]
    MissingLlvmTool { tool: String },

    #[error("llvm: {tool} failed: {message}")]
    LlvmToolFailed { tool: String, message: String },

    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

impl CodegenError {
    pub fn codegen(msg: impl Into<String>) -> Self {
        Self::Codegen(msg.into())
    }

    pub fn link(msg: impl Into<String>) -> Self {
        Self::Link(msg.into())
    }

    pub fn dwarf(msg: impl Into<String>) -> Self {
        Self::Dwarf(msg.into())
    }

    pub fn bpf(msg: impl Into<String>) -> Self {
        Self::Bpf(msg.into())
    }

    pub fn wasm(msg: impl Into<String>) -> Self {
        Self::Wasm(msg.into())
    }

    pub fn image(msg: impl Into<String>) -> Self {
        Self::Image(msg.into())
    }
}
