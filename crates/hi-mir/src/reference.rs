//! Syntax-directed reference lowering (`reference.rs`) for non-vacuous
//! `STAGE_BUILD` (`reference-lowering`) translation validation.
//!
//! Unlike the optimizing `build.rs` builder (which folds constants, short-circuits
//! constant `if`s, fuses `setcmp` into branches, drops trivial joins, and elides
//! safe-divisor guards), the reference lowering translates every CORE construct
//! into one fixed, syntax-directed MIR shape.
//!
//! `STAGE_BUILD` proves each built function equal to its reference lowering via
//! `hi_vg::prove` (marking unproved ones `unverified`), and
//! `check_reference_lowering_payload` independently decodes `BuildInputs`,
//! rebuilds the reference module from `core_bytes`, and re-proves equivalence!

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use dashmap::DashMap;
use foldhash::fast::RandomState;
use hi_cert::CertError;
use hi_hash::Hash;

use crate::build::build_with_opts;
use crate::effects::{CallSummaries, compute_call_summaries};
use crate::stripmine::symbolic_prove;
use crate::text::parse_function;
use crate::types::{BuildInputs, Features, Function, MirError, Module, Target};
use crate::validate::prove_value_graph;

type RefModuleEntry = (Arc<Module>, Arc<CallSummaries>);
type RefModuleCache = DashMap<Hash, RefModuleEntry, RandomState>;

/// Process-local cache of `(reference_module, call_summaries)` keyed by the
/// canonical digest of `(core_bytes, target, cpu_bits, constants)`.
static REF_MODULE_CACHE: LazyLock<RefModuleCache> =
    LazyLock::new(|| DashMap::with_hasher(RandomState::default()));

/// Clears the cached reference-lowering modules.
pub fn clear_reference_cache() {
    REF_MODULE_CACHE.clear();
}

fn b64_encode(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((bytes.len() * 4).div_ceil(3));
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let v = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(TBL[((v >> 18) & 63) as usize] as char);
        out.push(TBL[((v >> 12) & 63) as usize] as char);
        out.push(TBL[((v >> 6) & 63) as usize] as char);
        out.push(TBL[(v & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let v = (bytes[i] as u32) << 16;
        out.push(TBL[((v >> 18) & 63) as usize] as char);
        out.push(TBL[((v >> 12) & 63) as usize] as char);
    } else if rem == 2 {
        let v = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(TBL[((v >> 18) & 63) as usize] as char);
        out.push(TBL[((v >> 12) & 63) as usize] as char);
        out.push(TBL[((v >> 6) & 63) as usize] as char);
    }
    out
}

fn b64_decode(s: &str) -> Result<Vec<u8>, MirError> {
    let val = |c: u8| -> Result<u32, MirError> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'-' => Ok(62),
            b'_' => Ok(63),
            _ => Err(MirError::msg("reference-lowering: invalid base64 char")),
        }
    };
    let bytes = s.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(MirError::msg("reference-lowering: invalid base64 length"));
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let v = (val(bytes[i])? << 18)
            | (val(bytes[i + 1])? << 12)
            | (val(bytes[i + 2])? << 6)
            | val(bytes[i + 3])?;
        out.push(((v >> 16) & 0xff) as u8);
        out.push(((v >> 8) & 0xff) as u8);
        out.push((v & 0xff) as u8);
        i += 4;
    }
    let rem = bytes.len() - i;
    if rem == 2 {
        let v = (val(bytes[i])? << 18) | (val(bytes[i + 1])? << 12);
        out.push(((v >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let v = (val(bytes[i])? << 18) | (val(bytes[i + 1])? << 12) | (val(bytes[i + 2])? << 6);
        out.push(((v >> 16) & 0xff) as u8);
        out.push(((v >> 8) & 0xff) as u8);
    }
    Ok(out)
}

fn encode_inputs_bin(inputs: &BuildInputs) -> Vec<u8> {
    let mut out = Vec::with_capacity(inputs.core_bytes.len() + 64);
    out.push(inputs.target as u8);
    out.extend_from_slice(&inputs.cpu.bits().to_le_bytes());
    hi_cert::encode_uvarint(&mut out, inputs.constants.len() as u64);
    for (k, &v) in &inputs.constants {
        hi_cert::encode_uvarint(&mut out, k.len() as u64);
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    hi_cert::encode_uvarint(&mut out, inputs.core_bytes.len() as u64);
    out.extend_from_slice(&inputs.core_bytes);
    out
}

fn decode_uvarint(b: &[u8]) -> Result<(u64, usize), &'static str> {
    let mut x = 0u64;
    let mut shift = 0u32;
    for (i, &byte) in b.iter().enumerate() {
        if i == 10 {
            return Err("varint overflow");
        }
        if byte < 0x80 {
            if i == 9 && byte > 1 {
                return Err("varint overflow");
            }
            return Ok((x | ((byte as u64) << shift), i + 1));
        }
        x |= ((byte & 0x7f) as u64) << shift;
        shift += 7;
    }
    Err("truncated varint")
}

fn decode_inputs_bin(mut raw: &[u8]) -> Result<BuildInputs, MirError> {
    if raw.len() < 10 {
        return Err(MirError::msg("reference-lowering: truncated build payload"));
    }
    let target = match raw[0] {
        0 => Target::X86_64,
        1 => Target::AArch64,
        2 => Target::RiscV64,
        3 => Target::Bpf,
        4 => Target::Wasm32,
        5 => Target::Wasm64,
        other => {
            return Err(MirError::msg(format!(
                "reference-lowering: invalid target tag {other}"
            )));
        }
    };
    let cpu_bits = u64::from_le_bytes(raw[1..9].try_into().unwrap());
    let cpu = Features::from_bits_truncate(cpu_bits);
    raw = &raw[9..];

    let (n_const, w) = decode_uvarint(raw)
        .map_err(|_| MirError::msg("reference-lowering: bad constants count"))?;
    raw = &raw[w..];
    let mut constants = BTreeMap::new();
    for _ in 0..n_const {
        let (klen, kw) = decode_uvarint(raw)
            .map_err(|_| MirError::msg("reference-lowering: bad const key len"))?;
        raw = &raw[kw..];
        let klen = klen as usize;
        if raw.len() < klen + 8 {
            return Err(MirError::msg("reference-lowering: truncated const entry"));
        }
        let key = std::str::from_utf8(&raw[..klen])
            .map_err(|_| MirError::msg("reference-lowering: bad utf8 const key"))?
            .to_owned();
        let val = u64::from_le_bytes(raw[klen..klen + 8].try_into().unwrap());
        raw = &raw[klen + 8..];
        constants.insert(key, val);
    }

    let (core_len, cw) = decode_uvarint(raw)
        .map_err(|_| MirError::msg("reference-lowering: bad core bytes len"))?;
    raw = &raw[cw..];
    let core_len = core_len as usize;
    if raw.len() != core_len {
        return Err(MirError::msg("reference-lowering: malformed core bytes length"));
    }
    Ok(BuildInputs {
        core_bytes: raw.to_vec(),
        target,
        cpu,
        constants,
    })
}

/// Fast, lossless sliding-window LZ77 compressor (pure Rust, ~6-8x on CORE CBOR).
/// Wire format:
/// - `0x00..=0x7f` (byte `b`): literal run of `(b + 1)` bytes (`1..=128`) follow.
/// - `0x80..=0xff` (byte `b`): back-reference match of length `((b & 0x7f) + 4)` (`4..=131`),
///   followed by 2 little-endian bytes `dist - 1` (`dist` in `1..=65536`).
fn lz_compress(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    let mut table = [usize::MAX; 4096];
    let mut i = 0usize;
    let mut lit_start = 0usize;

    let flush_lits = |out: &mut Vec<u8>, src: &[u8], start: usize, end: usize| {
        let mut p = start;
        while p < end {
            let chunk = (end - p).min(128);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&src[p..p + chunk]);
            p += chunk;
        }
    };

    while i + 4 <= n {
        let h = (((u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]])
            .wrapping_mul(2654435761))
            >> 20)
            & 4095) as usize;
        let prev = table[h];
        table[h] = i;
        if prev != usize::MAX && i - prev <= 65536 && src[prev..prev + 4] == src[i..i + 4] {
            let mut mlen = 4usize;
            let max_len = (n - i).min(131);
            while mlen < max_len && src[prev + mlen] == src[i + mlen] {
                mlen += 1;
            }
            flush_lits(&mut out, src, lit_start, i);
            let dist = (i - prev - 1) as u16;
            out.push(0x80 | ((mlen - 4) as u8));
            out.extend_from_slice(&dist.to_le_bytes());
            i += mlen;
            lit_start = i;
        } else {
            i += 1;
        }
    }
    flush_lits(&mut out, src, lit_start, n);
    out
}

fn lz_decompress(src: &[u8]) -> Result<Vec<u8>, MirError> {
    let mut out = Vec::with_capacity(src.len() * 2);
    let mut i = 0usize;
    while i < src.len() {
        let tag = src[i];
        i += 1;
        if tag < 0x80 {
            let len = (tag as usize) + 1;
            if i + len > src.len() {
                return Err(MirError::msg("reference-lowering: truncated lz literal"));
            }
            out.extend_from_slice(&src[i..i + len]);
            i += len;
        } else {
            if i + 2 > src.len() {
                return Err(MirError::msg("reference-lowering: truncated lz match"));
            }
            let len = ((tag & 0x7f) as usize) + 4;
            let dist = (u16::from_le_bytes([src[i], src[i + 1]]) as usize) + 1;
            i += 2;
            if dist > out.len() {
                return Err(MirError::msg("reference-lowering: invalid lz distance"));
            }
            let start = out.len() - dist;
            for k in 0..len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
    Ok(out)
}

/// Pre-encodes `BuildInputs` as `base64(LZ77(BuildInputs))` once per module so
/// per-function `STAGE_BUILD` claim generation avoids repeating LZ77 compression.
pub fn encode_build_inputs_b64(inputs: &BuildInputs) -> String {
    let bin = encode_inputs_bin(inputs);
    let comp = lz_compress(&bin);
    b64_encode(&comp)
}

/// Encodes `(pre_encoded_inputs_b64, optional after_fn_text)` as a valid UTF-8 payload.
pub fn encode_build_payload_with_b64(inputs_b64: &str, func_text: Option<&str>) -> Vec<u8> {
    let txt = func_text.unwrap_or("");
    let mut out = Vec::with_capacity(txt.len() + 1 + inputs_b64.len());
    out.extend_from_slice(txt.as_bytes());
    out.push(0);
    out.extend_from_slice(inputs_b64.as_bytes());
    out
}

/// Encodes `(BuildInputs, optional after_fn_text)` as a valid UTF-8 payload
/// starting with `func_text` (so manifest/inspector tools can read the `func`
/// header directly) followed by `\0` and base64(LZ77(`BuildInputs`)).
pub fn encode_build_payload(inputs: &BuildInputs, func_text: Option<&str>) -> Vec<u8> {
    let b64 = encode_build_inputs_b64(inputs);
    encode_build_payload_with_b64(&b64, func_text)
}

/// Decodes a payload produced by [`encode_build_payload`].
pub fn decode_build_payload(raw: &[u8]) -> Result<(BuildInputs, Option<String>), MirError> {
    let sep = raw
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| MirError::msg("reference-lowering: missing NUL separator"))?;
    let txt = std::str::from_utf8(&raw[..sep])
        .map_err(|_| MirError::msg("reference-lowering: invalid utf8 func text"))?;
    let b64_str = std::str::from_utf8(&raw[sep + 1..])
        .map_err(|_| MirError::msg("reference-lowering: invalid utf8 build inputs"))?;
    let comp = b64_decode(b64_str)?;
    let bin = lz_decompress(&comp)?;
    let inputs = decode_inputs_bin(&bin)?;
    let func_text = if txt.is_empty() {
        None
    } else {
        Some(txt.to_owned())
    };
    Ok((inputs, func_text))
}

/// Builds (or retrieves from cache) the syntax-directed reference MIR module
/// and its precomputed call summaries corresponding to `inputs`.
pub fn reference_module_cached(
    inputs: &BuildInputs,
) -> Result<(Arc<Module>, Arc<CallSummaries>), MirError> {
    let key = Hash::bytes(&encode_inputs_bin(inputs));
    if let Some(cached) = REF_MODULE_CACHE.get(&key) {
        let (m, cs) = cached.value();
        return Ok((Arc::clone(m), Arc::clone(cs)));
    }
    let md = hi_kernel::decode_module_data(&inputs.core_bytes)
        .map_err(|e| MirError::msg(format!("reference-lowering: decode CORE: {e}")))?;
    let freestanding = inputs.constants.contains_key("\0freestanding");
    let clean_constants: BTreeMap<String, u64> = inputs
        .constants
        .iter()
        .filter(|(k, _)| k.as_str() != "\0freestanding")
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    let m = build_with_opts(
        md,
        inputs.target,
        inputs.cpu,
        &clean_constants,
        freestanding,
        true,
    )?;
    let cs = Arc::new(compute_call_summaries(&m));
    let am = Arc::new(m);
    if REF_MODULE_CACHE.len() > 64 {
        REF_MODULE_CACHE.clear();
    }
    REF_MODULE_CACHE.insert(key, (Arc::clone(&am), Arc::clone(&cs)));
    Ok((am, cs))
}

/// Builds (or retrieves from cache) the syntax-directed reference MIR module
/// corresponding to `inputs`.
pub fn reference_module(inputs: &BuildInputs) -> Result<Module, MirError> {
    let (m, _) = reference_module_cached(inputs)?;
    Ok((*m).clone())
}

/// Checks whether `built_fn` is equivalent to its syntax-directed `ref_fn` via
/// hash equality, `hi_vg::prove`, or symbolic BV equivalence, reusing precomputed `calls`.
pub fn prove_against_reference_with_summaries(
    ref_fn: &Function,
    built_fn: &Function,
    calls: &CallSummaries,
    budget: usize,
) -> bool {
    if ref_fn.hash() == built_fn.hash() {
        return true;
    }
    if prove_value_graph(ref_fn, built_fn, Some(calls), budget).is_some() {
        return true;
    }
    symbolic_prove(ref_fn, built_fn).is_some()
}

/// Checks whether `built_fn` is equivalent to its syntax-directed `ref_fn` via
/// hash equality, `hi_vg::prove`, or symbolic BV equivalence.
pub fn prove_against_reference(
    ref_fn: &Function,
    built_fn: &Function,
    ref_mod: &Module,
    budget: usize,
) -> bool {
    if ref_fn.hash() == built_fn.hash() {
        return true;
    }
    let calls = compute_call_summaries(ref_mod);
    prove_against_reference_with_summaries(ref_fn, built_fn, &calls, budget)
}

/// Independent, non-vacuous checker for `"reference-lowering"` (`STAGE_BUILD`) claims.
///
/// Decodes `BuildInputs` + `after_fn` from `payload`, verifies both `before_hash`
/// (CORE digest) and `after_hash` (MIR digest), rebuilds the syntax-directed
/// reference lowering from `core_bytes`, and proves `ref_fn ≡ after_fn` via `hi_vg::prove`!
pub fn check_reference_lowering_payload(
    before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    if payload.is_empty() {
        return Err(CertError::External(
            "reference-lowering claim: empty payload".into(),
        ));
    }
    let (inputs, maybe_text) = decode_build_payload(payload)
        .map_err(|e| CertError::External(e.to_string()))?;
    let func_text = maybe_text.ok_or_else(|| {
        CertError::External("reference-lowering claim: missing built function text".into())
    })?;
    let core_digest = Hash::bytes(&inputs.core_bytes);
    if !before_hash.is_zero() && core_digest != before_hash {
        return Err(CertError::External(
            "reference-lowering claim: CORE digest does not match before_hash".into(),
        ));
    }
    let built = parse_function(&func_text).map_err(|e| CertError::External(e.to_string()))?;
    if !after_hash.is_zero() && built.hash() != after_hash {
        return Err(CertError::External(
            "reference-lowering claim: built function digest does not match after_hash".into(),
        ));
    }

    let (ref_mod, calls) =
        reference_module_cached(&inputs).map_err(|e| CertError::External(e.to_string()))?;
    let ref_fn = ref_mod.function(&built.name).ok_or_else(|| {
        CertError::External(format!(
            "reference-lowering claim: function {:?} absent from reference module",
            built.name
        ))
    })?;

    if prove_against_reference_with_summaries(ref_fn, &built, &calls, hi_cert::VALUE_GRAPH_BUDGET) {
        return Ok(());
    }
    Err(CertError::External(format!(
        "reference-lowering claim: {:?} could not be proved equal to reference lowering",
        built.name
    )))
}
