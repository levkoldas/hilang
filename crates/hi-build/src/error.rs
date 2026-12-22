//! Error types for the `hi-build` hermetic build system.

use thiserror::Error;

/// Unified error type for all `hi-build` operations.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error("dry run: uncached actions were not executed")]
    DryRun,

    #[error("starlark: {0}")]
    Starlark(String),

    #[error("package: {0}")]
    Package(String),

    #[error("cas blob {digest} is corrupt")]
    CasCorrupt { digest: String },

    #[error("cas: {0}")]
    Cas(String),

    #[error("graph: {0}")]
    Graph(String),

    #[error("worker: {0}")]
    Worker(String),

    #[error("sandbox: {0}")]
    Sandbox(String),

    #[error("remote: {0}")]
    Remote(String),

    #[error("http: {0}")]
    Http(String),

    #[error("lockfile: {0}")]
    Lockfile(String),

    #[error("release: {0}")]
    Release(String),

    #[error("action {name} failed: {message}")]
    ActionFailed { name: String, message: String },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("cbor error: {0}")]
    Cbor(#[from] hi_hash::CborError),

    #[error("manifest error: {0}")]
    Manifest(#[from] hi_manifest::ManifestError),
}

pub type Result<T> = std::result::Result<T, BuildError>;
