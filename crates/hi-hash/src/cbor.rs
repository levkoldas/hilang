//! Strict deterministic CBOR encoder and zero-copy decoder (RFC 8949 §4.2.1).
//!
//! Enforces:
//! - Definite-length items only (indefinite-length headers are rejected).
//! - Shortest integer and IEEE-754 floating-point encodings (half/single/double).
//! - Canonical map key order: bytewise lexicographical order of encoded keys
//!   (for text keys, shorter length first then lexicographical).
//! - Tags (major type 6) forbidden in HILANG canonical wire format.

use std::cmp::Ordering;

use thiserror::Error;

use crate::Hash;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CborError {
    #[error("cbor: unexpected end of input at byte {offset}")]
    UnexpectedEof { offset: usize },
    #[error("cbor: non-canonical integer argument at byte {offset}")]
    NonCanonicalInt { offset: usize },
    #[error("cbor: indefinite length forbidden at byte {offset}")]
    IndefiniteLength { offset: usize },
    #[error("cbor: unsupported major type {major} / additional info {ai} at byte {offset}")]
    UnsupportedType { major: u8, ai: u8, offset: usize },
    #[error("cbor: expected major type {expected}, got {got} at byte {offset}")]
    WrongMajor { expected: u8, got: u8, offset: usize },
    #[error("cbor: invalid UTF-8 text string at byte {offset}")]
    InvalidUtf8 { offset: usize },
    #[error("cbor: integer overflow at byte {offset}")]
    IntOverflow { offset: usize },
    #[error("cbor: non-canonical float encoding at byte {offset}")]
    NonCanonicalFloat { offset: usize },
    #[error("cbor: unsorted or duplicate map keys at byte {offset}")]
    UnsortedMapKeys { offset: usize },
    #[error("cbor: duplicate map key")]
    DuplicateMapKey,
    #[error("cbor: expected 32-byte hash, got {got} bytes at byte {offset}")]
    WrongHashLen { got: usize, offset: usize },
    #[error("cbor: expected null at byte {offset}")]
    ExpectedNull { offset: usize },
    #[error("cbor: expected bool at byte {offset}")]
    ExpectedBool { offset: usize },
    #[error("cbor: trailing {remaining} bytes after root item")]
    TrailingBytes { remaining: usize },
    #[error("cbor: nesting depth limit exceeded")]
    DepthLimit,
    #[error("cbor: allocation size limit exceeded ({len})")]
    SizeLimit { len: usize },
}

const MAX_DEPTH: usize = 256;
const MAX_CONTAINER_LEN: usize = 1 << 26;

/// Canonical RFC 8949 §4.2.1 ordering for CBOR text-string map keys:
/// shorter byte length first, then bytewise lexicographical.
#[inline]
pub fn cbor_key_cmp(a: &str, b: &str) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.as_bytes().cmp(b.as_bytes()))
}

/// Encodes a CBOR major-type + argument header into `dst` (at least 9 bytes) and returns length.
#[inline]
pub fn encode_head_into(dst: &mut [u8; 9], major: u8, val: u64) -> usize {
    let m = major << 5;
    if val < 24 {
        dst[0] = m | (val as u8);
        1
    } else if val <= u8::MAX as u64 {
        dst[0] = m | 24;
        dst[1] = val as u8;
        2
    } else if val <= u16::MAX as u64 {
        dst[0] = m | 25;
        dst[1..3].copy_from_slice(&(val as u16).to_be_bytes());
        3
    } else if val <= u32::MAX as u64 {
        dst[0] = m | 26;
        dst[1..5].copy_from_slice(&(val as u32).to_be_bytes());
        5
    } else {
        dst[0] = m | 27;
        dst[1..9].copy_from_slice(&val.to_be_bytes());
        9
    }
}

/// Dynamic CBOR value representation for generic inspection, manifests, and tests.
#[derive(Debug, Clone, PartialEq)]
pub enum CborValue {
    Null,
    Bool(bool),
    Uint(u64),
    /// Negative integer stored as `i64` (values `< 0`).
    NegInt(i64),
    Float(f64),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<CborValue>),
    Map(Vec<(CborValue, CborValue)>),
}

impl CborValue {
    /// Encodes `self` into canonical RFC 8949 §4.2.1 CBOR.
    ///
    /// # Panics
    /// Panics if any `CborValue::Map` contains duplicate encoded keys; use
    /// [`Self::try_encode_canonical`] for fallible encoding.
    pub fn encode_canonical(&self) -> Vec<u8> {
        self.try_encode_canonical()
            .expect("cbor: cannot canonically encode map with duplicate keys")
    }

    /// Fallibly encodes `self` into canonical RFC 8949 §4.2.1 CBOR, rejecting
    /// maps with duplicate encoded keys.
    pub fn try_encode_canonical(&self) -> Result<Vec<u8>, CborError> {
        let mut enc = CborEncoder::with_capacity(64);
        enc.try_value(self)?;
        Ok(enc.into_vec())
    }

    pub fn decode_canonical(data: &[u8]) -> Result<Self, CborError> {
        let mut r = CborReader::new(data);
        let v = r.read_value()?;
        r.finish()?;
        Ok(v)
    }
}

/// Fast canonical CBOR encoder writing directly into a contiguous `Vec<u8>`.
#[derive(Debug, Clone, Default)]
pub struct CborEncoder {
    buf: Vec<u8>,
}

impl CborEncoder {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    #[inline]
    pub fn shrink_to(&mut self, cap: usize) {
        self.buf.shrink_to(cap);
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    fn head(&mut self, major: u8, val: u64) {
        let m = major << 5;
        if val < 24 {
            self.buf.push(m | (val as u8));
        } else if val <= u8::MAX as u64 {
            self.buf.push(m | 24);
            self.buf.push(val as u8);
        } else if val <= u16::MAX as u64 {
            self.buf.push(m | 25);
            self.buf.extend_from_slice(&(val as u16).to_be_bytes());
        } else if val <= u32::MAX as u64 {
            self.buf.push(m | 26);
            self.buf.extend_from_slice(&(val as u32).to_be_bytes());
        } else {
            self.buf.push(m | 27);
            self.buf.extend_from_slice(&val.to_be_bytes());
        }
    }

    #[inline]
    pub fn uint(&mut self, v: u64) {
        self.head(0, v);
    }

    #[inline]
    pub fn int(&mut self, v: i64) {
        if v >= 0 {
            self.head(0, v as u64);
        } else {
            // Exact for i64::MIN: (-1i128 - v as i128) as u64 == !(v as u64)
            self.head(1, !(v as u64));
        }
    }

    #[inline]
    pub fn bool(&mut self, v: bool) {
        self.buf.push(if v { 0xf5 } else { 0xf4 });
    }

    #[inline]
    pub fn null(&mut self) {
        self.buf.push(0xf6);
    }

    /// Encodes `f` in the shortest exact IEEE-754 CBOR form (RFC 8949 §4.2.1):
    /// canonical NaN -> f16 `0x7e00`, else f16 if lossless, else f32 if lossless, else f64.
    pub fn float(&mut self, f: f64) {
        if f.is_nan() {
            self.buf.extend_from_slice(&[0xf9, 0x7e, 0x00]);
            return;
        }
        if let Some(h) = f64_to_exact_f16_bits(f) {
            self.buf.push(0xf9);
            self.buf.extend_from_slice(&h.to_be_bytes());
            return;
        }
        let f32_val = f as f32;
        if (f32_val as f64).to_bits() == f.to_bits() {
            self.buf.push(0xfa);
            self.buf.extend_from_slice(&f32_val.to_bits().to_be_bytes());
            return;
        }
        self.buf.push(0xfb);
        self.buf.extend_from_slice(&f.to_bits().to_be_bytes());
    }

    #[inline]
    pub fn bytes(&mut self, b: &[u8]) {
        self.head(2, b.len() as u64);
        self.buf.extend_from_slice(b);
    }

    #[inline]
    pub fn hash(&mut self, h: &Hash) {
        self.buf.push(0x58); // major 2, 1-byte length
        self.buf.push(32);
        self.buf.extend_from_slice(&h.0);
    }

    #[inline]
    pub fn text(&mut self, s: &str) {
        let len = s.len();
        if len < 24 {
            self.buf.push(0x60 | (len as u8));
        } else {
            self.head(3, len as u64);
        }
        self.buf.extend_from_slice(s.as_bytes());
    }

    #[inline]
    pub fn array(&mut self, len: usize) {
        self.head(4, len as u64);
    }

    /// Starts a map of `len` entries. Callers MUST emit keys in canonical RFC 8949 order.
    #[inline]
    pub fn map(&mut self, len: usize) {
        self.head(5, len as u64);
    }

    /// Emits a text-keyed map sorted in canonical RFC 8949 §4.2.1 key order.
    ///
    /// # Panics
    /// Panics if `entries` contains duplicate keys.
    pub fn text_map<T>(&mut self, entries: &mut [(&str, T)], mut write_val: impl FnMut(&mut Self, &T)) {
        entries.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
        assert!(
            !entries.windows(2).any(|w| w[0].0 == w[1].0),
            "cbor: duplicate key in text_map"
        );
        self.map(entries.len());
        for (k, v) in entries.iter() {
            self.text(k);
            write_val(self, v);
        }
    }

    /// Appends raw pre-encoded CBOR bytes verbatim.
    #[inline]
    pub fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Encodes `v` into canonical CBOR, returning [`CborError::DuplicateMapKey`]
    /// (without mutating the encoder buffer) if any nested map has duplicate encoded keys.
    pub fn try_value(&mut self, v: &CborValue) -> Result<(), CborError> {
        let saved_len = self.buf.len();
        let res = self.try_value_inner(v);
        if res.is_err() {
            self.buf.truncate(saved_len);
        }
        res
    }

    fn try_value_inner(&mut self, v: &CborValue) -> Result<(), CborError> {
        match v {
            CborValue::Null => self.null(),
            CborValue::Bool(b) => self.bool(*b),
            CborValue::Uint(u) => self.uint(*u),
            CborValue::NegInt(i) => self.int(*i),
            CborValue::Float(f) => self.float(*f),
            CborValue::Bytes(b) => self.bytes(b),
            CborValue::Text(s) => self.text(s),
            CborValue::Array(items) => {
                self.array(items.len());
                for item in items {
                    self.try_value_inner(item)?;
                }
            }
            CborValue::Map(entries) => {
                let mut encoded: Vec<(Vec<u8>, usize)> = Vec::with_capacity(entries.len());
                for (idx, (k, _)) in entries.iter().enumerate() {
                    let mut ke = CborEncoder::with_capacity(16);
                    ke.try_value_inner(k)?;
                    encoded.push((ke.into_vec(), idx));
                }
                encoded.sort_by(|(a, _), (b, _)| a.cmp(b));
                if encoded.windows(2).any(|w| w[0].0 == w[1].0) {
                    return Err(CborError::DuplicateMapKey);
                }
                self.map(encoded.len());
                for (kbytes, idx) in encoded {
                    self.raw(&kbytes);
                    self.try_value_inner(&entries[idx].1)?;
                }
            }
        }
        Ok(())
    }

    /// Encodes `v` into canonical CBOR.
    ///
    /// # Panics
    /// Panics if `v` contains a map with duplicate encoded keys; use
    /// [`Self::try_value`] to handle duplicate keys fallibly.
    pub fn value(&mut self, v: &CborValue) {
        self.try_value(v)
            .expect("cbor: cannot canonically encode map with duplicate keys");
    }
}

/// Zero-copy streaming decoder enforcing strict canonical CBOR (RFC 8949 §4.2.1).
#[derive(Debug, Clone)]
pub struct CborReader<'a> {
    data: &'a [u8],
    pos: usize,
    strict_canonical: bool,
}

impl<'a> CborReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            strict_canonical: true,
        }
    }

    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    pub fn finish(&self) -> Result<(), CborError> {
        let rem = self.data.len() - self.pos;
        if rem != 0 {
            Err(CborError::TrailingBytes { remaining: rem })
        } else {
            Ok(())
        }
    }

    #[inline]
    pub fn peek_byte(&self) -> Result<u8, CborError> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or(CborError::UnexpectedEof { offset: self.pos })
    }

    #[inline]
    pub fn peek_major(&self) -> Result<u8, CborError> {
        Ok(self.peek_byte()? >> 5)
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        self.data.get(self.pos) == Some(&0xf6)
    }

    #[inline]
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], CborError> {
        let end = self.pos.checked_add(n).ok_or(CborError::UnexpectedEof { offset: self.pos })?;
        if end > self.data.len() {
            return Err(CborError::UnexpectedEof { offset: self.pos });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_head(&mut self) -> Result<(u8, u64), CborError> {
        let offset = self.pos;
        let b = self.read_exact(1)?[0];
        let major = b >> 5;
        let ai = b & 0x1f;
        let val = match ai {
            0..=23 => ai as u64,
            24 => {
                let v = self.read_exact(1)?[0] as u64;
                if self.strict_canonical && v < 24 {
                    return Err(CborError::NonCanonicalInt { offset });
                }
                v
            }
            25 => {
                let bytes = self.read_exact(2)?;
                let v = u16::from_be_bytes([bytes[0], bytes[1]]) as u64;
                if self.strict_canonical && v <= u8::MAX as u64 {
                    return Err(CborError::NonCanonicalInt { offset });
                }
                v
            }
            26 => {
                let bytes = self.read_exact(4)?;
                let v = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
                if self.strict_canonical && v <= u16::MAX as u64 {
                    return Err(CborError::NonCanonicalInt { offset });
                }
                v
            }
            27 => {
                let bytes = self.read_exact(8)?;
                let v = u64::from_be_bytes(bytes.try_into().unwrap());
                if self.strict_canonical && v <= u32::MAX as u64 {
                    return Err(CborError::NonCanonicalInt { offset });
                }
                v
            }
            31 => return Err(CborError::IndefiniteLength { offset }),
            _ => return Err(CborError::UnsupportedType { major, ai, offset }),
        };
        Ok((major, val))
    }

    #[inline]
    pub fn read_uint(&mut self) -> Result<u64, CborError> {
        let offset = self.pos;
        let (major, v) = self.read_head()?;
        if major != 0 {
            return Err(CborError::WrongMajor { expected: 0, got: major, offset });
        }
        Ok(v)
    }

    #[inline]
    pub fn read_int(&mut self) -> Result<i64, CborError> {
        let offset = self.pos;
        let (major, v) = self.read_head()?;
        match major {
            0 => i64::try_from(v).map_err(|_| CborError::IntOverflow { offset }),
            1 => {
                if v > (i64::MAX as u64) {
                    return Err(CborError::IntOverflow { offset });
                }
                Ok(!(v as i64))
            }
            _ => Err(CborError::WrongMajor { expected: 0, got: major, offset }),
        }
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool, CborError> {
        let offset = self.pos;
        match self.read_exact(1)?[0] {
            0xf4 => Ok(false),
            0xf5 => Ok(true),
            _ => Err(CborError::ExpectedBool { offset }),
        }
    }

    #[inline]
    pub fn read_null(&mut self) -> Result<(), CborError> {
        let offset = self.pos;
        if self.read_exact(1)?[0] == 0xf6 {
            Ok(())
        } else {
            Err(CborError::ExpectedNull { offset })
        }
    }

    pub fn read_float(&mut self) -> Result<f64, CborError> {
        let offset = self.pos;
        let b = self.read_exact(1)?[0];
        let val = match b {
            0xf9 => {
                let bytes = self.read_exact(2)?;
                let bits = u16::from_be_bytes([bytes[0], bytes[1]]);
                let f = f16_bits_to_f64(bits);
                if self.strict_canonical && f.is_nan() && bits != 0x7e00 {
                    return Err(CborError::NonCanonicalFloat { offset });
                }
                f
            }
            0xfa => {
                let bytes = self.read_exact(4)?;
                let bits = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                let f = f32::from_bits(bits) as f64;
                if self.strict_canonical && (f.is_nan() || f64_to_exact_f16_bits(f).is_some()) {
                    return Err(CborError::NonCanonicalFloat { offset });
                }
                f
            }
            0xfb => {
                let bytes = self.read_exact(8)?;
                let bits = u64::from_be_bytes(bytes.try_into().unwrap());
                let f = f64::from_bits(bits);
                if self.strict_canonical {
                    if f.is_nan() || f64_to_exact_f16_bits(f).is_some() {
                        return Err(CborError::NonCanonicalFloat { offset });
                    }
                    let f32_val = f as f32;
                    if (f32_val as f64).to_bits() == bits {
                        return Err(CborError::NonCanonicalFloat { offset });
                    }
                }
                f
            }
            _ => return Err(CborError::WrongMajor { expected: 7, got: b >> 5, offset }),
        };
        Ok(val)
    }

    #[inline]
    pub fn read_bytes(&mut self) -> Result<&'a [u8], CborError> {
        let offset = self.pos;
        let (major, len) = self.read_head()?;
        if major != 2 {
            return Err(CborError::WrongMajor { expected: 2, got: major, offset });
        }
        let len = usize::try_from(len).map_err(|_| CborError::SizeLimit { len: usize::MAX })?;
        self.read_exact(len)
    }

    #[inline]
    pub fn read_hash(&mut self) -> Result<Hash, CborError> {
        let offset = self.pos;
        let bytes = self.read_bytes()?;
        if bytes.len() != 32 {
            return Err(CborError::WrongHashLen { got: bytes.len(), offset });
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(bytes);
        Ok(Hash(out))
    }

    #[inline]
    pub fn read_text(&mut self) -> Result<&'a str, CborError> {
        let offset = self.pos;
        let (major, len) = self.read_head()?;
        if major != 3 {
            return Err(CborError::WrongMajor { expected: 3, got: major, offset });
        }
        let len = usize::try_from(len).map_err(|_| CborError::SizeLimit { len: usize::MAX })?;
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw).map_err(|_| CborError::InvalidUtf8 { offset })
    }

    #[inline]
    pub fn read_array_len(&mut self) -> Result<usize, CborError> {
        let offset = self.pos;
        let (major, len) = self.read_head()?;
        if major != 4 {
            return Err(CborError::WrongMajor { expected: 4, got: major, offset });
        }
        let len = usize::try_from(len).map_err(|_| CborError::SizeLimit { len: usize::MAX })?;
        if len > MAX_CONTAINER_LEN {
            return Err(CborError::SizeLimit { len });
        }
        Ok(len)
    }

    #[inline]
    pub fn read_map_len(&mut self) -> Result<usize, CborError> {
        let offset = self.pos;
        let (major, len) = self.read_head()?;
        if major != 5 {
            return Err(CborError::WrongMajor { expected: 5, got: major, offset });
        }
        let len = usize::try_from(len).map_err(|_| CborError::SizeLimit { len: usize::MAX })?;
        if len > MAX_CONTAINER_LEN {
            return Err(CborError::SizeLimit { len });
        }
        Ok(len)
    }

    /// Reads one raw CBOR item slice without decoding into `CborValue`.
    pub fn read_raw_item(&mut self) -> Result<&'a [u8], CborError> {
        let start = self.pos;
        self.skip_depth(0)?;
        Ok(&self.data[start..self.pos])
    }

    fn skip_depth(&mut self, depth: usize) -> Result<(), CborError> {
        if depth > MAX_DEPTH {
            return Err(CborError::DepthLimit);
        }
        let offset = self.pos;
        let b = self.peek_byte()?;
        let major = b >> 5;
        match major {
            0 | 1 => {
                self.read_head()?;
            }
            2 => {
                self.read_bytes()?;
            }
            3 => {
                self.read_text()?;
            }
            4 => {
                let n = self.read_array_len()?;
                for _ in 0..n {
                    self.skip_depth(depth + 1)?;
                }
            }
            5 => {
                let n = self.read_map_len()?;
                let mut prev_key: Option<&'a [u8]> = None;
                for _ in 0..n {
                    let k_offset = self.pos;
                    let k_raw = self.read_raw_item_depth(depth + 1)?;
                    if self.strict_canonical {
                        if let Some(prev) = prev_key
                            && prev >= k_raw
                        {
                            return Err(CborError::UnsortedMapKeys { offset: k_offset });
                        }
                        prev_key = Some(k_raw);
                    }
                    self.skip_depth(depth + 1)?;
                }
            }
            7 => match b {
                0xf4..=0xf6 => {
                    self.pos += 1;
                }
                0xf9..=0xfb => {
                    self.read_float()?;
                }
                _ => {
                    return Err(CborError::UnsupportedType {
                        major,
                        ai: b & 0x1f,
                        offset,
                    });
                }
            },
            _ => {
                return Err(CborError::UnsupportedType {
                    major,
                    ai: b & 0x1f,
                    offset,
                });
            }
        }
        Ok(())
    }

    fn read_raw_item_depth(&mut self, depth: usize) -> Result<&'a [u8], CborError> {
        let start = self.pos;
        self.skip_depth(depth)?;
        Ok(&self.data[start..self.pos])
    }

    pub fn read_value(&mut self) -> Result<CborValue, CborError> {
        self.read_value_depth(0)
    }

    fn read_value_depth(&mut self, depth: usize) -> Result<CborValue, CborError> {
        if depth > MAX_DEPTH {
            return Err(CborError::DepthLimit);
        }
        let offset = self.pos;
        let b = self.peek_byte()?;
        let major = b >> 5;
        match major {
            0 => Ok(CborValue::Uint(self.read_uint()?)),
            1 => Ok(CborValue::NegInt(self.read_int()?)),
            2 => Ok(CborValue::Bytes(self.read_bytes()?.to_vec())),
            3 => Ok(CborValue::Text(self.read_text()?.to_owned())),
            4 => {
                let n = self.read_array_len()?;
                let mut out = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    out.push(self.read_value_depth(depth + 1)?);
                }
                Ok(CborValue::Array(out))
            }
            5 => {
                let n = self.read_map_len()?;
                let mut out = Vec::with_capacity(n.min(1024));
                let mut prev_key: Option<&'a [u8]> = None;
                for _ in 0..n {
                    let k_start = self.pos;
                    let k = self.read_value_depth(depth + 1)?;
                    let k_raw = &self.data[k_start..self.pos];
                    if self.strict_canonical {
                        if let Some(prev) = prev_key
                            && prev >= k_raw
                        {
                            return Err(CborError::UnsortedMapKeys { offset: k_start });
                        }
                        prev_key = Some(k_raw);
                    }
                    let v = self.read_value_depth(depth + 1)?;
                    out.push((k, v));
                }
                Ok(CborValue::Map(out))
            }
            7 => match b {
                0xf4 => {
                    self.pos += 1;
                    Ok(CborValue::Bool(false))
                }
                0xf5 => {
                    self.pos += 1;
                    Ok(CborValue::Bool(true))
                }
                0xf6 => {
                    self.pos += 1;
                    Ok(CborValue::Null)
                }
                0xf9..=0xfb => Ok(CborValue::Float(self.read_float()?)),
                _ => Err(CborError::UnsupportedType {
                    major,
                    ai: b & 0x1f,
                    offset,
                }),
            },
            _ => Err(CborError::UnsupportedType {
                major,
                ai: b & 0x1f,
                offset,
            }),
        }
    }
}

/// Flat tape entry indexing a CBOR item's byte span for O(1) skipping and incremental caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapeItem {
    pub start: u32,
    pub end: u32,
    pub next_sibling: u32,
}

/// Pre-indexed tape over a canonical CBOR payload.
#[derive(Debug, Clone)]
pub struct CborTape<'a> {
    data: &'a [u8],
    items: Vec<TapeItem>,
}

impl<'a> CborTape<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, CborError> {
        let mut tape = Self {
            data,
            items: Vec::with_capacity(data.len() / 4 + 1),
        };
        let mut r = CborReader::new(data);
        tape.index_one(&mut r, 0)?;
        r.finish()?;
        Ok(tape)
    }

    fn index_one(&mut self, r: &mut CborReader<'a>, depth: usize) -> Result<(), CborError> {
        if depth > MAX_DEPTH {
            return Err(CborError::DepthLimit);
        }
        let idx = self.items.len();
        let start = r.pos as u32;
        self.items.push(TapeItem {
            start,
            end: start,
            next_sibling: 0,
        });
        let b = r.peek_byte()?;
        match b >> 5 {
            4 => {
                let n = r.read_array_len()?;
                for _ in 0..n {
                    self.index_one(r, depth + 1)?;
                }
            }
            5 => {
                let n = r.read_map_len()?;
                let mut prev_key: Option<&'a [u8]> = None;
                for _ in 0..n {
                    let k_start = r.pos;
                    self.index_one(r, depth + 1)?;
                    let k_raw = &self.data[k_start..r.pos];
                    if let Some(prev) = prev_key
                        && prev >= k_raw
                    {
                        return Err(CborError::UnsortedMapKeys { offset: k_start });
                    }
                    prev_key = Some(k_raw);
                    self.index_one(r, depth + 1)?;
                }
            }
            _ => {
                r.skip_depth(depth)?;
            }
        }
        let end = r.pos as u32;
        let next = self.items.len() as u32;
        self.items[idx].end = end;
        self.items[idx].next_sibling = next;
        Ok(())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn item(&self, idx: usize) -> TapeItem {
        self.items[idx]
    }

    #[inline]
    pub fn raw_slice(&self, idx: usize) -> &'a [u8] {
        let it = self.items[idx];
        &self.data[it.start as usize..it.end as usize]
    }
}

/// Converts IEEE-754 binary16 bit pattern to `f64`.
fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) as u64) << 63;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x3ff) as u64;
    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }
        // Subnormal: (-1)^sign * 2^-14 * (frac / 1024)
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3ff;
        let f64_exp = ((e + 1023) as u64) << 52;
        return f64::from_bits(sign | f64_exp | (f << 42));
    }
    if exp == 0x1f {
        return f64::from_bits(sign | (0x7ffu64 << 52) | (frac << 42));
    }
    let f64_exp = (((exp as i32) - 15 + 1023) as u64) << 52;
    f64::from_bits(sign | f64_exp | (frac << 42))
}

/// Returns `Some(bits)` iff `f` can be represented losslessly as an IEEE-754 binary16 float
/// (preserving `-0.0` vs `+0.0`).
fn f64_to_exact_f16_bits(f: f64) -> Option<u16> {
    let bits = f.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0 {
        return if frac == 0 { Some(sign) } else { None };
    }
    if exp == 0x7ff {
        return if frac == 0 { Some(sign | 0x7c00) } else { None };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return None;
    }
    if unbiased >= -14 {
        // Normal f16: lower 42 bits of mantissa must be zero
        if (frac & ((1u64 << 42) - 1)) != 0 {
            return None;
        }
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_frac = (frac >> 42) as u16;
        return Some(sign | h_exp | h_frac);
    }
    // Subnormal f16: exponent in [-24, -15]
    if unbiased < -24 {
        return None;
    }
    let shift = (-14 - unbiased) as u32; // 1..=10
    let mant = (1u64 << 52) | frac;
    let drop_bits = 42 + shift;
    if (mant & ((1u64 << drop_bits) - 1)) != 0 {
        return None;
    }
    let h_frac = (mant >> drop_bits) as u16;
    Some(sign | h_frac)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn canonical_float_widths() {
        let mut e = CborEncoder::new();
        e.float(0.0);
        assert_eq!(e.as_slice(), &[0xf9, 0x00, 0x00]);
        e.clear();
        e.float(-0.0);
        assert_eq!(e.as_slice(), &[0xf9, 0x80, 0x00]);
        e.clear();
        e.float(1.5);
        assert_eq!(e.as_slice(), &[0xf9, 0x3e, 0x00]);
        e.clear();
        e.float(f64::NAN);
        assert_eq!(e.as_slice(), &[0xf9, 0x7e, 0x00]);
        e.clear();
        e.float(100000.0);
        assert_eq!(e.as_slice()[0], 0xfa); // f32
        e.clear();
        e.float(1.1);
        assert_eq!(e.as_slice()[0], 0xfb); // f64
    }

    #[test]
    fn canonical_map_key_sorting_and_rejection() {
        let v = CborValue::Map(vec![
            (CborValue::Text("bb".into()), CborValue::Uint(1)),
            (CborValue::Text("a".into()), CborValue::Uint(2)),
            (CborValue::Text("aa".into()), CborValue::Uint(3)),
            (CborValue::Text("z".into()), CborValue::Uint(4)),
        ]);
        let bytes = v.encode_canonical();
        let decoded = CborValue::decode_canonical(&bytes).unwrap();
        let CborValue::Map(entries) = decoded else { panic!("expected map") };
        let keys: Vec<&str> = entries
            .iter()
            .map(|(k, _)| match k {
                CborValue::Text(s) => s.as_str(),
                _ => panic!(),
            })
            .collect();
        assert_eq!(keys, vec!["a", "z", "aa", "bb"]);

        // Non-canonical map order must be rejected.
        let mut bad = CborEncoder::new();
        bad.map(2);
        bad.text("aa");
        bad.uint(1);
        bad.text("a");
        bad.uint(2);
        assert!(matches!(
            CborValue::decode_canonical(bad.as_slice()),
            Err(CborError::UnsortedMapKeys { .. })
        ));
    }

    #[test]
    fn duplicate_map_keys_rejected_by_try_value_and_value() {
        let dup = CborValue::Map(vec![
            (CborValue::Text("a".into()), CborValue::Uint(1)),
            (CborValue::Text("a".into()), CborValue::Uint(2)),
        ]);
        let mut enc = CborEncoder::new();
        enc.uint(7);
        let len_before = enc.len();
        assert_eq!(enc.try_value(&dup), Err(CborError::DuplicateMapKey));
        // Buffer must be cleanly rolled back on error.
        assert_eq!(enc.len(), len_before);
        assert_eq!(dup.try_encode_canonical(), Err(CborError::DuplicateMapKey));

        // Nested duplicate keys inside an array/map value must also be rejected.
        let nested = CborValue::Array(vec![CborValue::Map(vec![
            (CborValue::Float(f64::NAN), CborValue::Uint(1)),
            (
                CborValue::Float(f64::from_bits(0x7ff8_0000_0000_0001)),
                CborValue::Uint(2),
            ),
        ])]);
        assert_eq!(
            nested.try_encode_canonical(),
            Err(CborError::DuplicateMapKey)
        );
    }

    #[test]
    #[should_panic(expected = "duplicate keys")]
    fn encode_canonical_panics_on_duplicate_map_keys() {
        let dup = CborValue::Map(vec![
            (CborValue::Text("k".into()), CborValue::Uint(1)),
            (CborValue::Text("k".into()), CborValue::Uint(2)),
        ]);
        let _ = dup.encode_canonical();
    }

    #[test]
    fn i64_min_and_max_roundtrip() {
        for x in [i64::MIN, i64::MIN + 1, -25, -24, -1, 0, 23, 24, i64::MAX] {
            let mut e = CborEncoder::new();
            e.int(x);
            let mut r = CborReader::new(e.as_slice());
            assert_eq!(r.read_int().unwrap(), x);
            r.finish().unwrap();
        }
    }

    #[test]
    fn tape_indexes_nested_structures() {
        let v = CborValue::Array(vec![
            CborValue::Uint(42),
            CborValue::Map(vec![
                (CborValue::Text("k".into()), CborValue::Text("val".into())),
            ]),
        ]);
        let bytes = v.encode_canonical();
        let tape = CborTape::parse(&bytes).unwrap();
        assert_eq!(tape.raw_slice(0), bytes.as_slice());
        assert_eq!(tape.raw_slice(1), &[0x18, 42]);
    }

    proptest! {
        #[test]
        fn prop_int_roundtrip(x in any::<i64>()) {
            let mut e = CborEncoder::new();
            e.int(x);
            let mut r = CborReader::new(e.as_slice());
            prop_assert_eq!(r.read_int().unwrap(), x);
            prop_assert!(r.finish().is_ok());
        }

        #[test]
        fn prop_float_roundtrip(bits in any::<u64>()) {
            let f = f64::from_bits(bits);
            let mut e = CborEncoder::new();
            e.float(f);
            let mut r = CborReader::new(e.as_slice());
            let back = r.read_float().unwrap();
            prop_assert!(r.finish().is_ok());
            if f.is_nan() {
                prop_assert!(back.is_nan());
            } else {
                prop_assert_eq!(back.to_bits(), f.to_bits());
            }
        }
    }
}
