//! Content-defined chunking (FastCDC gear rolling hash) + single-frame
//! deterministic Zstandard compression for compilation proof evidence, with
//! strict decompression-bomb and index-amplification defenses.

use std::collections::BTreeMap;
use std::io::{Cursor, Read};

use hi_base::FastHashMap;
use hi_cert::ReflCert;
use hi_hash::{CborEncoder, CborReader, Hash};

use crate::error::ManifestError;
use crate::manifest::{Entry, expect_key};

/// Backend pass translation-validation certificate stored in `Validation`.
pub type BackendValidation = ReflCert;

/// Minimum FastCDC chunk size in bytes.
pub const CHUNK_MIN: usize = 256;
/// Number of low zero bits in the FastCDC gear hash that trigger a boundary.
pub const CHUNK_BITS: u32 = 10;
/// Maximum FastCDC chunk size in bytes (16 KiB).
pub const CHUNK_MAX: usize = 16_384;
/// Upper bound on total unpacked evidence size (4 GiB) to block decompression bombs.
pub const EVIDENCE_MAX: u64 = 1u64 << 32;

/// Deterministic Zstd compression level used for evidence packing.
const ZSTD_LEVEL: i32 = 3;

/// Deterministic xorshift64 FastCDC gear table seeded with `0x9E37_79B9_7F4A_7C15`.
const GEAR: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0;
    while i < 256 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        table[i] = x;
        i += 1;
    }
    table
};

/// Unpacked proof material of a single compilation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Validation {
    /// Content address of the elaborated CORE module consumed by the first pass.
    pub start: Hash,
    /// Certificate chain in pipeline order (CORE/registry, strategy, backend).
    pub entries: Vec<Entry>,
    /// Sealed backend validation certificates in entry order.
    pub backend: Vec<BackendValidation>,
    /// Content-addressed proof payloads referenced by backend `ReflCert` claims.
    pub payloads: BTreeMap<Hash, Vec<u8>>,
    /// Content-addressed transformed CORE modules for `"kernel-readmitted"` /
    /// `"proof-erased"` entries.
    pub modules: BTreeMap<Hash, Vec<u8>>,
    /// Elaborated CORE module bytes whose content address is `manifest.core`.
    pub core: Vec<u8>,
}

/// Wire form of [`Validation`] using deduplicated FastCDC chunks compressed into
/// one deterministic Zstandard frame.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PackedValidation {
    pub start: Hash,
    pub entries: Vec<Entry>,
    pub backend: Vec<BackendValidation>,
    /// Single deterministic Zstandard frame containing the concatenation of
    /// distinct chunks in order of first use.
    pub evidence: Vec<u8>,
    /// Byte length of each distinct chunk in `evidence`.
    pub chunks: Vec<u64>,
    /// Chunk indices reconstructing `Validation::core`.
    pub core: Vec<u64>,
    /// Chunk index lists reconstructing `Validation::modules` in deterministic order.
    pub modules: Vec<Vec<u64>>,
    /// Chunk index lists reconstructing `Validation::payloads` in deterministic order.
    pub payloads: Vec<Vec<u64>>,
}

/// Returns the length of the next FastCDC chunk starting at `data`.
#[inline]
#[must_use]
pub fn next_chunk(data: &[u8]) -> usize {
    let limit = data.len().min(CHUNK_MAX);
    let mask = (1u64 << CHUNK_BITS) - 1;
    let mut h: u64 = 0;
    for (i, &b) in data[..limit].iter().enumerate() {
        h = (h << 1).wrapping_add(GEAR[b as usize]);
        if i >= CHUNK_MIN && (h & mask) == 0 {
            return i + 1;
        }
    }
    limit
}

/// Packs `validation` into a deduplicated, FastCDC-chunked, Zstd-compressed
/// [`PackedValidation`] struct.
pub fn pack_validation_struct(validation: &Validation) -> Result<PackedValidation, ManifestError> {
    let mut index: FastHashMap<Hash, u64> = FastHashMap::default();
    let mut chunks: Vec<u64> = Vec::new();
    let mut store: Vec<u8> = Vec::new();

    let mut pack_item = |mut item: &[u8]| -> Vec<u64> {
        let mut refs = Vec::with_capacity(item.len() / (1 << CHUNK_BITS) + 1);
        while !item.is_empty() {
            let n = next_chunk(item);
            let chunk = &item[..n];
            item = &item[n..];
            let digest = Hash::bytes(chunk);
            let id = match index.get(&digest) {
                Some(&existing) => existing,
                None => {
                    let id = chunks.len() as u64;
                    index.insert(digest, id);
                    chunks.push(n as u64);
                    store.extend_from_slice(chunk);
                    id
                }
            };
            refs.push(id);
        }
        refs
    };

    let core = pack_item(&validation.core);

    let mut modules = Vec::with_capacity(validation.modules.len());
    for (&expected_hash, bytes) in &validation.modules {
        let actual = Hash::bytes(bytes);
        if actual != expected_hash {
            return Err(ManifestError::Evidence(format!(
                "module key {expected_hash} does not match content hash {actual}"
            )));
        }
        modules.push(pack_item(bytes));
    }

    let mut payloads = Vec::with_capacity(validation.payloads.len());
    for (&expected_hash, bytes) in &validation.payloads {
        let actual = Hash::bytes(bytes);
        if actual != expected_hash {
            return Err(ManifestError::Evidence(format!(
                "payload key {expected_hash} does not match content hash {actual}"
            )));
        }
        payloads.push(pack_item(bytes));
    }

    if (store.len() as u64) > EVIDENCE_MAX {
        return Err(ManifestError::Evidence(format!(
            "evidence size {} exceeds maximum {}",
            store.len(),
            EVIDENCE_MAX
        )));
    }

    let evidence = zstd::bulk::compress(&store, ZSTD_LEVEL)
        .map_err(|e| ManifestError::Evidence(format!("zstd compress: {e}")))?;

    Ok(PackedValidation {
        start: validation.start,
        entries: validation.entries.clone(),
        backend: validation.backend.clone(),
        evidence,
        chunks,
        core,
        modules,
        payloads,
    })
}

/// Unpacks a [`PackedValidation`] struct back into [`Validation`], enforcing
/// strict bounds against decompression bombs and chunk-reference amplification.
pub fn unpack_validation_struct(packed: &PackedValidation) -> Result<Validation, ManifestError> {
    let mut total: u64 = 0;
    for &len in &packed.chunks {
        if len == 0 || len > CHUNK_MAX as u64 {
            return Err(ManifestError::Evidence(format!(
                "invalid evidence chunk length {len} (must be 1..={CHUNK_MAX})"
            )));
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| ManifestError::Evidence("evidence size overflow".into()))?;
        if total > EVIDENCE_MAX {
            return Err(ManifestError::Evidence(format!(
                "declared evidence size {total} exceeds limit {EVIDENCE_MAX}"
            )));
        }
    }

    // Stream-decompress with a strict `take(total + 1)` cap so a malicious zstd
    // decompression bomb can never allocate or expand past `total + 1` bytes.
    let decoder = zstd::stream::read::Decoder::new(Cursor::new(&packed.evidence))
        .map_err(|e| ManifestError::Evidence(format!("zstd init: {e}")))?;
    let mut limited = decoder.take(total.saturating_add(1));
    let initial_cap = usize::try_from(total.min(1 << 20)).unwrap_or(1 << 20);
    let mut store = Vec::with_capacity(initial_cap);
    limited
        .read_to_end(&mut store)
        .map_err(|e| ManifestError::Evidence(format!("zstd decompress: {e}")))?;

    if (store.len() as u64) > total {
        return Err(ManifestError::Evidence(format!(
            "zstd evidence decompression bomb: output exceeds declared {total} bytes"
        )));
    }
    if (store.len() as u64) != total {
        return Err(ManifestError::Evidence(format!(
            "evidence holds {} bytes, chunks declare {total}",
            store.len()
        )));
    }

    let mut chunks: Vec<&[u8]> = Vec::with_capacity(packed.chunks.len());
    let mut offset = 0usize;
    for &len in &packed.chunks {
        let len = len as usize;
        chunks.push(&store[offset..offset + len]);
        offset += len;
    }

    let mut total_reconstructed: u64 = 0;
    let mut reconstruct = |refs: &[u64]| -> Result<Vec<u8>, ManifestError> {
        let mut item_size: u64 = 0;
        for &idx in refs {
            let chunk = usize::try_from(idx)
                .ok()
                .and_then(|i| chunks.get(i))
                .ok_or_else(|| {
                    ManifestError::Evidence(format!(
                        "evidence chunk index {idx} out of range ({} chunks)",
                        chunks.len()
                    ))
                })?;
            item_size = item_size
                .checked_add(chunk.len() as u64)
                .ok_or_else(|| ManifestError::Evidence("reconstructed item size overflow".into()))?;
            total_reconstructed = total_reconstructed
                .checked_add(chunk.len() as u64)
                .ok_or_else(|| {
                    ManifestError::Evidence("total reconstructed evidence size overflow".into())
                })?;
            if total_reconstructed > EVIDENCE_MAX {
                return Err(ManifestError::Evidence(format!(
                    "reconstructed evidence size {total_reconstructed} exceeds limit {EVIDENCE_MAX}"
                )));
            }
        }
        let cap = usize::try_from(item_size)
            .map_err(|_| ManifestError::Evidence("reconstructed item exceeds address space".into()))?;
        let mut out = Vec::with_capacity(cap);
        for &idx in refs {
            out.extend_from_slice(chunks[idx as usize]);
        }
        Ok(out)
    };

    let core = reconstruct(&packed.core)?;

    let mut modules = BTreeMap::new();
    for refs in &packed.modules {
        let item = reconstruct(refs)?;
        modules.insert(Hash::bytes(&item), item);
    }

    let mut payloads = BTreeMap::new();
    for refs in &packed.payloads {
        let item = reconstruct(refs)?;
        payloads.insert(Hash::bytes(&item), item);
    }

    Ok(Validation {
        start: packed.start,
        entries: packed.entries.clone(),
        backend: packed.backend.clone(),
        payloads,
        modules,
        core,
    })
}

impl PackedValidation {
    /// Writes `PackedValidation` in strict RFC 8949 §4.2.1 canonical CBOR key order:
    /// `"Core"` (4), `"Start"` (5), `"Chunks"` (6), `"Backend"` (7), `"Entries"` (7),
    /// `"Modules"` (7), `"Evidence"` (8), `"Payloads"` (8).
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        enc.map(8);

        enc.text("Core");
        enc.array(self.core.len());
        for &idx in &self.core {
            enc.uint(idx);
        }

        enc.text("Start");
        enc.hash(&self.start);

        enc.text("Chunks");
        enc.array(self.chunks.len());
        for &len in &self.chunks {
            enc.uint(len);
        }

        enc.text("Backend");
        enc.array(self.backend.len());
        for cert in &self.backend {
            cert.write_cbor(enc);
        }

        enc.text("Entries");
        enc.array(self.entries.len());
        for entry in &self.entries {
            entry.write_cbor(enc);
        }

        enc.text("Modules");
        enc.array(self.modules.len());
        for refs in &self.modules {
            enc.array(refs.len());
            for &idx in refs {
                enc.uint(idx);
            }
        }

        enc.text("Evidence");
        enc.bytes(&self.evidence);

        enc.text("Payloads");
        enc.array(self.payloads.len());
        for refs in &self.payloads {
            enc.array(refs.len());
            for &idx in refs {
                enc.uint(idx);
            }
        }
    }

    /// Encodes `PackedValidation` into canonical CBOR bytes.
    #[must_use]
    pub fn encode_cbor(&self) -> Vec<u8> {
        let mut enc = CborEncoder::with_capacity(256 + self.evidence.len());
        self.write_cbor(&mut enc);
        enc.into_vec()
    }

    /// Decodes a canonical CBOR `PackedValidation` from `data`.
    pub fn decode_cbor(data: &[u8]) -> Result<Self, ManifestError> {
        let mut r = CborReader::new(data);
        let packed = Self::decode_cbor_reader(&mut r)?;
        r.finish()?;
        Ok(packed)
    }

    /// Decodes a canonical CBOR `PackedValidation` from `r`.
    pub fn decode_cbor_reader(r: &mut CborReader<'_>) -> Result<Self, ManifestError> {
        let len = r.read_map_len()?;
        if len != 8 {
            return Err(ManifestError::Schema(format!(
                "PackedValidation: expected 8 fields, got {len}"
            )));
        }

        expect_key(r, "PackedValidation", "Core")?;
        let core = read_uint_vec_or_null(r)?;

        expect_key(r, "PackedValidation", "Start")?;
        let start = r.read_hash()?;

        expect_key(r, "PackedValidation", "Chunks")?;
        let chunks = read_uint_vec_or_null(r)?;

        expect_key(r, "PackedValidation", "Backend")?;
        let backend = if r.is_null() {
            r.read_null()?;
            Vec::new()
        } else {
            let n = r.read_array_len()?;
            let mut out = Vec::with_capacity(n.min(4096));
            for _ in 0..n {
                out.push(ReflCert::decode_cbor_reader(r)?);
            }
            out
        };

        expect_key(r, "PackedValidation", "Entries")?;
        let entries = if r.is_null() {
            r.read_null()?;
            Vec::new()
        } else {
            let n = r.read_array_len()?;
            let mut out = Vec::with_capacity(n.min(4096));
            for _ in 0..n {
                out.push(Entry::decode_cbor_reader(r)?);
            }
            out
        };

        expect_key(r, "PackedValidation", "Modules")?;
        let modules = read_nested_uint_vecs_or_null(r)?;

        expect_key(r, "PackedValidation", "Evidence")?;
        let evidence = r.read_bytes()?.to_vec();

        expect_key(r, "PackedValidation", "Payloads")?;
        let payloads = read_nested_uint_vecs_or_null(r)?;

        Ok(Self {
            start,
            entries,
            backend,
            evidence,
            chunks,
            core,
            modules,
            payloads,
        })
    }
}

fn read_uint_vec_or_null(r: &mut CborReader<'_>) -> Result<Vec<u64>, ManifestError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(Vec::new());
    }
    let n = r.read_array_len()?;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        out.push(r.read_uint()?);
    }
    Ok(out)
}

fn read_nested_uint_vecs_or_null(r: &mut CborReader<'_>) -> Result<Vec<Vec<u64>>, ManifestError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(Vec::new());
    }
    let n = r.read_array_len()?;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        out.push(read_uint_vec_or_null(r)?);
    }
    Ok(out)
}

/// Packs `validation` via FastCDC + single-frame deterministic Zstd and encodes
/// it into canonical CBOR bytes.
pub fn pack_validation(validation: &Validation) -> Result<Vec<u8>, ManifestError> {
    let packed = pack_validation_struct(validation)?;
    Ok(packed.encode_cbor())
}

/// Decodes and unpacks FastCDC + Zstd `Validation` evidence bytes.
pub fn unpack_validation(data: &[u8]) -> Result<Validation, ManifestError> {
    let packed = PackedValidation::decode_cbor(data)?;
    unpack_validation_struct(&packed)
}
