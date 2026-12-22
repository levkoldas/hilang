//! Embedded HILANG standard library (`std/*.hi`), `DashMap` caching, and manifest hashing.
//!
//! Embeds all 89 `std/*.hi` modules at compile time via `include_dir!`, resolves
//! `std::<stem>` sources, caches elaborated & kernel-admitted stdlib modules in a
//! process-wide `DashMap`, and computes the deterministic `manifest_hash`.

use std::sync::{Arc, OnceLock};

use dashmap::DashMap;
use hi_base::{IrKind, Module};
use hi_hash::{CborEncoder, Hash};
use hi_kernel::ast::{Decl, KernelError, ModuleData, signature_of};
use hi_kernel::{decode_module_data, encode_module_data};
use hi_syntax::{Macro, module_macros, parse};
use include_dir::{Dir, include_dir};
use parking_lot::Mutex;
use rayon::prelude::*;

/// Prefix of every standard library module path.
pub const STD_PREFIX: &str = "std::";
/// Auto-opened standard prelude module path.
pub const PRELUDE_PATH: &str = "std::prelude";

static STD_DIR: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/../../std");

/// One checked standard library module summary.
#[derive(Debug, Clone)]
pub struct StdModuleInfo {
    pub path: String,
    pub source: Hash,
    pub core: Hash,
    pub obligations: usize,
    pub certificates: usize,
    pub decls: Vec<StdDeclInfo>,
}

/// One declaration exported by a standard library module.
#[derive(Debug, Clone)]
pub struct StdDeclInfo {
    pub module: String,
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub statement: String,
    pub hash: Hash,
}

impl StdDeclInfo {
    pub fn is_law(&self) -> bool {
        self.kind == "theorem" || self.kind == "lemma"
    }
}

/// Lists all embedded `std::*` module paths in sorted order.
pub fn std_module_paths() -> Vec<String> {
    let mut paths: Vec<String> = STD_DIR
        .files()
        .filter_map(|f| {
            let name = f.path().file_name()?.to_str()?;
            let stem = name.strip_suffix(".hi")?;
            Some(format!("{STD_PREFIX}{stem}"))
        })
        .collect();
    paths.sort_unstable();
    paths
}

/// Looks up the embedded source bytes of `std::<stem>`.
pub fn std_source(path: &str) -> Option<&'static [u8]> {
    let stem = path.strip_prefix(STD_PREFIX)?;
    if stem.contains('/') || stem.contains('\\') || stem.contains("::") {
        return None;
    }
    let filename = format!("{stem}.hi");
    STD_DIR.get_file(&filename).map(|f| f.contents())
}

#[derive(Clone)]
struct CachedStd {
    module: Module,
    data: ModuleData,
    source_hash: Hash,
}

fn std_cache() -> &'static DashMap<String, CachedStd> {
    static CACHE: OnceLock<DashMap<String, CachedStd>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

fn std_locks() -> &'static DashMap<String, Arc<Mutex<()>>> {
    static LOCKS: OnceLock<DashMap<String, Arc<Mutex<()>>>> = OnceLock::new();
    LOCKS.get_or_init(DashMap::new)
}

/// Clears the in-process stdlib memory cache (used by benchmarks/tests measuring disk-cache hits).
pub fn clear_std_memory_cache() {
    std_cache().clear();
}

fn std_cache_key(path: &str, src_hash: Hash) -> Hash {
    hi_query::tool_key("std-module", &[path.as_bytes(), src_hash.as_bytes()])
}

fn load_std_from_disk(path: &str, src_hash: Hash) -> Option<(Module, ModuleData)> {
    let store = hi_query::tool_store().ok()?;
    let key = std_cache_key(path, src_hash);
    let obj_hash = store.get_ref_checked(key).ok()??;
    let bytes = store.get_checked(obj_hash).ok()??;
    let module = Module {
        ir: IrKind::Core,
        data: bytes.to_vec(),
        hash: obj_hash,
    };
    let data = hi_kernel::check_and_decode(&module).ok()?;
    Some((module, data))
}

fn store_std_to_disk(path: &str, src_hash: Hash, module: &Module) {
    let Ok(store) = hi_query::tool_store() else {
        return;
    };
    let key = std_cache_key(path, src_hash);
    if let Ok(h) = store.put(&module.data) {
        let _ = store.set_ref(key, h);
    }
}

fn std_macro_cache() -> &'static DashMap<String, Vec<Macro>> {
    static CACHE: OnceLock<DashMap<String, Vec<Macro>>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

fn sealed_import_cache() -> &'static DashMap<Hash, ModuleData> {
    static CACHE: OnceLock<DashMap<Hash, ModuleData>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

/// Returns the cached sealed import for source hash `h`, if any.
pub fn get_sealed_import(h: &Hash) -> Option<ModuleData> {
    sealed_import_cache().get(h).map(|r| r.value().clone())
}

/// Caches a sealed, kernel-checked import under its source hash `h`.
pub fn store_sealed_import(h: Hash, md: ModuleData) {
    sealed_import_cache().insert(h, md);
}

/// Returns the macros exported by a standard library module (cached).
pub fn std_macros(path: &str) -> Result<Vec<Macro>, KernelError> {
    if let Some(cached) = std_macro_cache().get(path) {
        return Ok(cached.value().clone());
    }
    let src = std_source(path)
        .ok_or_else(|| KernelError::msg(format!("the standard library has no module {path}")))?;
    let ms = source_macros(src)?;
    std_macro_cache().insert(path.to_string(), ms.clone());
    Ok(ms)
}

/// Extracts macros exported by raw HILANG source bytes (fast-path skips parsing if `"macro"` absent).
pub fn source_macros(src: &[u8]) -> Result<Vec<Macro>, KernelError> {
    if !src.windows(5).any(|w| w == b"macro") {
        return Ok(Vec::new());
    }
    let file = parse(src, Hash::bytes(src))
        .map_err(|e| KernelError::msg(format!("syntax error: {e}")))?;
    Ok(module_macros(&file))
}

/// Loads, elaborates, and kernel-admits standard library module `path` (e.g. `"std::list"`),
/// caching the admitted result process-wide in a `DashMap`.
pub fn std_module(path: &str) -> Result<(Module, ModuleData, Hash), KernelError> {
    load_std(path, &[])
}

pub(crate) fn load_std(
    path: &str,
    stack: &[String],
) -> Result<(Module, ModuleData, Hash), KernelError> {
    if let Some(entry) = std_cache().get(path) {
        let c = entry.value();
        return Ok((c.module.clone(), c.data.clone(), c.source_hash));
    }
    if stack.iter().any(|s| s == path) {
        return Err(KernelError::msg(format!(
            "import cycle: {path} imports itself through {}",
            stack.join(" → ")
        )));
    }
    let src = std_source(path)
        .ok_or_else(|| KernelError::msg(format!("the standard library has no module {path}")))?;
    let src_hash = Hash::bytes(src);

    // Fast path: check disk cache (with full kernel admission via `check_and_decode`)
    // without holding any single-flight lock.
    if let Some((module, data)) = load_std_from_disk(path, src_hash) {
        let entry = CachedStd {
            module: module.clone(),
            data: data.clone(),
            source_hash: src_hash,
        };
        std_cache().insert(path.to_string(), entry);
        return Ok((module, data, src_hash));
    }

    // Single-flight lock per stdlib path prevents redundant concurrent elaboration.
    // Non-Rayon threads block cleanly (stdlib imports form a strict DAG, so lock order
    // is acyclic). Rayon worker threads only `try_lock` and never block or `yield_now`
    // while holding a mutex, preventing both thread-pool starvation and work-stealing
    // re-entrancy deadlocks.
    let lock = std_locks()
        .entry(path.to_string())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone();
    let _guard = if rayon::current_thread_index().is_some() {
        lock.try_lock()
    } else {
        Some(lock.lock())
    };

    if let Some(entry) = std_cache().get(path) {
        let c = entry.value();
        return Ok((c.module.clone(), c.data.clone(), c.source_hash));
    }

    if let Some((module, data)) = load_std_from_disk(path, src_hash) {
        let entry = CachedStd {
            module: module.clone(),
            data: data.clone(),
            source_hash: src_hash,
        };
        std_cache().insert(path.to_string(), entry);
        return Ok((module, data, src_hash));
    }

    // `elaborate_internal` runs `certify_admission_with_solver` to a fixed point
    // where `hi_kernel::check_module_with` succeeds with zero new obligations/metrics,
    // so the returned `Module` is already kernel-admitted and needs no second full check.
    let module = crate::elaborator::elaborate_internal(
        src,
        src_hash,
        None,
        stack,
        crate::Options::default(),
    )?;
    let data = decode_module_data(&module.data)?;
    store_std_to_disk(path, src_hash, &module);
    let entry = CachedStd {
        module: module.clone(),
        data: data.clone(),
        source_hash: src_hash,
    };
    std_cache().insert(path.to_string(), entry);
    Ok((module, data, src_hash))
}

/// Elaborates and kernel-checks every embedded standard library module in parallel via `rayon`,
/// returning summaries in deterministic sorted path order.
pub fn std_modules() -> Result<Vec<StdModuleInfo>, KernelError> {
    // Warm std::prelude (and its transitive base modules) once before fanning out
    // across all 89 modules in parallel.
    let _ = std_module(PRELUDE_PATH)?;
    let paths = std_module_paths();
    let results: Vec<Result<StdModuleInfo, KernelError>> = paths
        .par_iter()
        .map(|path| {
            let (m, md, src) = std_module(path)
                .map_err(|e| KernelError::msg(format!("stdlib: {path}: {e}")))?;
            let mut decls = Vec::new();
            for d in &md.decls {
                if d.name.is_empty() || d.name.contains("::") || d.kind == "import" {
                    continue;
                }
                decls.push(describe_decl(path, d));
            }
            Ok(StdModuleInfo {
                path: path.clone(),
                source: src,
                core: m.hash,
                obligations: md.obligations.len(),
                certificates: md.certificates.len(),
                decls,
            })
        })
        .collect();
    results.into_iter().collect()
}

fn describe_decl(path: &str, d: &Decl) -> StdDeclInfo {
    let kind = if d.kind == "data" && d.has_modifier("class") {
        "class".to_string()
    } else if d.kind == "data" && d.has_modifier("structure") {
        "structure".to_string()
    } else if d.kind == "fn" && d.has_modifier("instance") {
        "instance".to_string()
    } else {
        d.kind.clone()
    };
    let statement = if (kind == "theorem" || kind == "lemma")
        && let Some(res) = d.result.as_deref()
    {
        res.to_string()
    } else {
        String::new()
    };
    let single = ModuleData {
        version: 1,
        module: path.to_string(),
        decls: vec![d.clone()],
        ..ModuleData::default()
    };
    let decl_hash = Hash::bytes(&encode_module_data(&single));
    StdDeclInfo {
        module: path.to_string(),
        name: format!("{path}::{}", d.name),
        kind,
        signature: signature_of(d).to_string(),
        statement,
        hash: decl_hash,
    }
}

/// Content-addresses the entire standard library by its module paths and kernel-admitted CORE hashes.
pub fn manifest_hash() -> Result<Hash, KernelError> {
    let mods = std_modules()?;
    Ok(Hash::from_cbor(|e: &mut CborEncoder| {
        e.array(mods.len());
        for m in &mods {
            // Canonical CBOR key order: "core" (len 4) < "module" (len 6).
            e.map(2);
            e.text("core");
            e.bytes(m.core.as_bytes());
            e.text("module");
            e.text(&m.path);
        }
    }))
}
