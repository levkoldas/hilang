//! Content addressing (BLAKE2b-256 via dynamic SIMD) and strict canonical CBOR
//! (RFC 8949 §4.2.1) for the HILANG compiler toolchain.

pub mod cbor;

use std::cell::RefCell;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

pub use cbor::{CborEncoder, CborError, CborReader, CborTape, CborValue, cbor_key_cmp};

/// Fixed 32-byte BLAKE2b-256 content address used across manifests, IR, queries, and CAS.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Hash(pub [u8; 32]);

#[derive(Debug, Error, Clone, PartialEq)]
pub enum HashError {
    #[error("hash: got {got} hex digits, expected 64")]
    InvalidLength { got: usize },
    #[error("hash: invalid hex encoding: {0}")]
    InvalidHex(#[from] hex::FromHexError),
}

thread_local! {
    static SCRATCH_ENCODER: RefCell<CborEncoder> = RefCell::new(CborEncoder::with_capacity(256));
}

impl Hash {
    pub const ZERO: Self = Self([0u8; 32]);

    /// Computes the BLAKE2b-256 digest of `data` using SIMD acceleration.
    #[inline]
    pub fn bytes(data: &[u8]) -> Self {
        let digest = blake2b_simd::Params::new().hash_length(32).hash(data);
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_bytes());
        Self(out)
    }

    /// Computes the digest of a canonical CBOR byte string wrapping `data` without
    /// copying `data` into an intermediate buffer.
    #[inline]
    pub fn byte_string(data: &[u8]) -> Self {
        let mut header = [0u8; 9];
        let hdr_len = cbor::encode_head_into(&mut header, 2, data.len() as u64);
        let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
        state.update(&header[..hdr_len]);
        state.update(data);
        let digest = state.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_bytes());
        Self(out)
    }

    /// Computes the digest of canonical CBOR emitted into a thread-local scratch encoder
    /// (safely falling back to a fresh encoder on re-entrant calls).
    #[inline]
    pub fn from_cbor<F: FnOnce(&mut CborEncoder)>(f: F) -> Self {
        SCRATCH_ENCODER.with(|cell| {
            if let Ok(mut enc) = cell.try_borrow_mut() {
                enc.clear();
                f(&mut enc);
                let h = Self::bytes(enc.as_slice());
                if enc.capacity() > (2 << 20) {
                    enc.shrink_to(1024);
                }
                h
            } else {
                let mut enc = CborEncoder::with_capacity(256);
                f(&mut enc);
                Self::bytes(enc.as_slice())
            }
        })
    }

    #[inline]
    pub fn from_cbor_value(v: &CborValue) -> Self {
        Self::from_cbor(|e| e.value(v))
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub const fn is_zero(&self) -> bool {
        let mut i = 0;
        while i < 32 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Lowercase 64-character hexadecimal string.
    #[inline]
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }

    /// Short 12-character hex prefix for diagnostics.
    #[inline]
    pub fn short_hex(&self) -> String {
        hex::encode(&self.0[..6])
    }

    pub fn from_hex(s: &str) -> Result<Self, HashError> {
        if s.len() != 64 {
            return Err(HashError::InvalidLength { got: s.len() });
        }
        let mut out = [0u8; 32];
        hex::decode_to_slice(s, &mut out)?;
        Ok(Self(out))
    }
}

impl From<[u8; 32]> for Hash {
    #[inline]
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl AsRef<[u8]> for Hash {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Display for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 64];
        hex::encode_to_slice(self.0, &mut buf).expect("fixed 64-byte hex buffer");
        let s = std::str::from_utf8(&buf).expect("hex is valid UTF-8");
        f.write_str(s)
    }
}

impl fmt::Debug for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Hash({self})")
    }
}

impl FromStr for Hash {
    type Err = HashError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}

impl Serialize for Hash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut buf = [0u8; 64];
        hex::encode_to_slice(self.0, &mut buf).expect("fixed 64-byte hex buffer");
        let s = std::str::from_utf8(&buf).expect("hex is valid UTF-8");
        serializer.serialize_str(s)
    }
}

impl<'de> Deserialize<'de> for Hash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_hex_roundtrip() {
        let h = Hash::bytes(b"hilang");
        let s = h.to_hex();
        assert_eq!(s.len(), 64);
        assert_eq!(Hash::from_hex(&s).unwrap(), h);
        assert_eq!(h.to_string(), s);
    }

    #[test]
    fn byte_string_matches_cbor_bytes() {
        for payload in [&b""[..], b"hello", &[0xAB; 300], &[0x42; 70_000]] {
            let direct = Hash::byte_string(payload);
            let via_cbor = Hash::from_cbor(|e| e.bytes(payload));
            assert_eq!(direct, via_cbor);
        }
    }

    #[test]
    fn json_serialization_is_hex() {
        let h = Hash::bytes(b"manifest");
        let json = serde_json::to_string(&h).unwrap();
        assert_eq!(json, format!("\"{}\"", h.to_hex()));
        let back: Hash = serde_json::from_str(&json).unwrap();
        assert_eq!(back, h);
    }
}
