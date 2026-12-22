//! Canonical CST serialization (`encode`, `decode`, `content_hash`) with magic `"HILCST2\n"`.

use std::cell::RefCell;

use hi_hash::Hash;
use thiserror::Error;

use crate::cst::File;

/// Wire format magic header for canonical HILANG v2 CST payloads.
pub const CST_MAGIC: &[u8] = b"HILCST2\n";

const MAX_SCRATCH_CAP: usize = 1 << 20;

thread_local! {
    static SCRATCH_BUF: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(4096));
}

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("syntax.decode: invalid CST encoding (missing HILCST2 header)")]
    InvalidHeader,
    #[error("syntax.codec: JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Encodes `file` into a canonical, independently owned byte buffer prefixed
/// with [`CST_MAGIC`].
pub fn encode(file: &File) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(CST_MAGIC.len() + 256 + file.source.len() * 2);
    out.extend_from_slice(CST_MAGIC);
    serde_json::to_writer(&mut out, file)?;
    Ok(out)
}

/// Computes the BLAKE2b-256 content hash of the canonical CST encoding using
/// a thread-local scratch buffer.
pub fn content_hash(file: &File) -> Result<Hash, CodecError> {
    SCRATCH_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.extend_from_slice(CST_MAGIC);
        serde_json::to_writer(&mut *buf, file)?;
        let digest = Hash::bytes(&buf);
        if buf.capacity() > MAX_SCRATCH_CAP {
            buf.clear();
            buf.shrink_to(4096);
        }
        Ok(digest)
    })
}

/// Decodes a canonical CST payload produced by [`encode`].
/// When `file` is non-zero, installs it on the decoded `File` and on any span
/// whose file hash is `Hash::ZERO`.
pub fn decode(data: &[u8], file: Hash) -> Result<File, CodecError> {
    if !data.starts_with(CST_MAGIC) {
        return Err(CodecError::InvalidHeader);
    }
    let mut parsed: File = serde_json::from_slice(&data[CST_MAGIC.len()..])?;
    if !file.is_zero() {
        parsed.file_hash = file;
        for s in &mut parsed.spans {
            if s.file.is_zero() {
                s.file = file;
            }
        }
    }
    Ok(parsed)
}
