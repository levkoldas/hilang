//! Error types for manifest extraction, canonical CBOR decoding, evidence
//! unpacking, Axiom A13 auditing, and strict independent verification.

use hi_cert::CertError;
use hi_hash::{CborError, Hash};
use hi_kernel::KernelError;
use thiserror::Error;

/// Errors produced by `hi-manifest` operations.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("manifest: artifact is neither ELF nor Wasm")]
    UnsupportedFormat,

    #[error("manifest: missing {section} section")]
    MissingSection { section: String },

    #[error("manifest: malformed ELF: {0}")]
    InvalidElf(String),

    #[error("manifest: malformed Wasm: {0}")]
    InvalidWasm(String),

    #[error("manifest: build-id mismatch (expected {expected}, got {actual_hex})")]
    BuildIdMismatch { expected: Hash, actual_hex: String },

    #[error("manifest: unsupported manifest version {0}")]
    UnsupportedVersion(u64),

    #[error("manifest: schema error: {0}")]
    Schema(String),

    #[error("manifest: canonical CBOR error: {0}")]
    Cbor(#[from] CborError),

    #[error("manifest: certificate error: {0}")]
    Cert(#[from] CertError),

    #[error("manifest: kernel error: {0}")]
    Kernel(#[from] KernelError),

    #[error("manifest: certificate digest mismatch for pass {pass}")]
    CertificateDigestMismatch { pass: String },

    #[error("manifest: evidence error: {0}")]
    Evidence(String),

    #[error("manifest: provenance error: {0}")]
    Provenance(String),

    #[error("manifest: strategy error: {0}")]
    Strategy(String),

    #[error("manifest: Axiom A13 violation: {0}")]
    AxiomA13(String),

    #[error("manifest: artifact code binding error: {0}")]
    CodeBinding(String),

    #[error("manifest: verification failed: {0}")]
    Verification(String),
}
