//! WebAssembly manifest custom-section writer (`wasm32-wasi`,
//! `wasm32-wasi-threads`, `wasm64-wasi`), verified via `wasmparser` and
//! encoded cleanly via `wasm-encoder`.

use std::borrow::Cow;

use hi_manifest::WASM_MANIFEST_SECTION;
use wasm_encoder::{CustomSection, Section as _};
use wasmparser::Validator;

use crate::error::CodegenError;

/// Appends the canonical CBOR `"hilang.manifest"` custom section (section id `0`)
/// to a valid WebAssembly module using `wasm-encoder`.
///
/// The input module is validated with `wasmparser::Validator` (supporting
/// Wasm32, Wasm32+threads, and Wasm64 memory64). When `manifest_bytes` is empty,
/// returns the module unchanged.
pub fn emit_wasm_with_manifest(
    wasm_bytes: &[u8],
    manifest_bytes: &[u8],
) -> Result<Vec<u8>, CodegenError> {
    if wasm_bytes.len() < 8 || !wasm_bytes.starts_with(b"\x00asm") {
        return Err(CodegenError::wasm(
            "input is not a valid WebAssembly binary (missing \\0asm magic)",
        ));
    }

    let mut features = wasmparser::WasmFeatures::default();
    features.set(wasmparser::WasmFeatures::MEMORY64, true);
    features.set(wasmparser::WasmFeatures::THREADS, true);
    features.set(wasmparser::WasmFeatures::TAIL_CALL, true);
    Validator::new_with_features(features)
        .validate_all(wasm_bytes)
        .map_err(|e| CodegenError::wasm(format!("invalid WebAssembly module: {e}")))?;

    let mut out = wasm_bytes.to_vec();
    if manifest_bytes.is_empty() {
        return Ok(out);
    }

    let section = CustomSection {
        name: Cow::Borrowed(WASM_MANIFEST_SECTION),
        data: Cow::Borrowed(manifest_bytes),
    };
    section.append_to(&mut out);
    Ok(out)
}
