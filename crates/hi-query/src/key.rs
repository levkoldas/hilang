//! Canonical query keys, dependency evidence, and query results.

use hi_hash::{CborEncoder, Hash};

/// Identifies a deterministic compiler or build query.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Key {
    pub kind: String,
    pub inputs: Vec<Hash>,
    pub version: u64,
}

impl Key {
    /// Constructs a new query key.
    #[inline]
    pub fn new(kind: impl Into<String>, inputs: impl Into<Vec<Hash>>, version: u64) -> Self {
        Self {
            kind: kind.into(),
            inputs: inputs.into(),
            version,
        }
    }

    /// Encodes this key in strict canonical CBOR (RFC 8949 §4.2.1).
    ///
    /// Text-string map keys are emitted in canonical length-then-lexicographical order:
    /// `"Kind"` (4 bytes), `"Inputs"` (6 bytes), `"Version"` (7 bytes).
    #[inline]
    pub fn encode_cbor(&self, enc: &mut CborEncoder) {
        enc.map(3);
        enc.text("Kind");
        enc.text(&self.kind);
        enc.text("Inputs");
        enc.array(self.inputs.len());
        for input in &self.inputs {
            enc.hash(input);
        }
        enc.text("Version");
        enc.uint(self.version);
    }

    /// Computes the canonical BLAKE2b-256 content address of this key's canonical CBOR encoding.
    #[inline]
    pub fn digest(&self) -> Hash {
        Hash::from_cbor(|enc| self.encode_cbor(enc))
    }
}

/// Records the content-addressed result hash and sorted, deduplicated dependencies
/// observed while computing a query.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Evidence {
    pub hash: Hash,
    pub deps: Vec<Hash>,
}

/// A memoized query result paired with its provenance evidence.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Result {
    pub value: Vec<u8>,
    pub evidence: Evidence,
}

/// Alias for [`Result`] that avoids shadowing [`std::result::Result`].
pub type QueryResult = Result;

/// Fixed canonical CBOR prefix for `["evidence", <32-byte hash>]`:
/// - `0x82`: array(2)
/// - `0x68`: text(8)
/// - `b"evidence"`
/// - `0x58, 0x20`: bytes(32)
const EVIDENCE_CBOR_PREFIX: [u8; 12] = [
    0x82, 0x68, b'e', b'v', b'i', b'd', b'e', b'n', b'c', b'e', 0x58, 0x20,
];

/// Returns the canonical store ref key under which a query's dependency evidence blob is stored.
///
/// Equal to the BLAKE2b-256 digest of the canonical CBOR array `["evidence", qh]`.
#[inline]
pub fn evidence_key(qh: Hash) -> Hash {
    let mut buf = [0u8; 12 + 32];
    buf[..12].copy_from_slice(&EVIDENCE_CBOR_PREFIX);
    buf[12..].copy_from_slice(qh.as_bytes());
    Hash::bytes(&buf)
}
