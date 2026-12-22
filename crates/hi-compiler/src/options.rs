//! Compilation options, target/CPU resolution, canonical config hashing, and
//! deterministic module resolution (disk + in-memory `--worker` map).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use hi_build::pkgs::PkgRoot;
use hi_build::pkgs::Workspace;
use hi_domains::DOMAIN_EMITS;
use hi_hash::{CborEncoder, Hash};
use hi_kernel::ast::KernelError;
use hi_mir::{Features, Target};
use parking_lot::Mutex;

use crate::diag::{CompileError, Locator, error_diag};

/// Toolchain version string embedded in DWARF producer and reports.
pub const VERSION: &str = "hilang-2.0.0";

/// Default emit mode when `Options::emit` is empty.
pub const DEFAULT_EMIT: &str = "obj";
/// Default external solver mode when `Options::solver` is empty.
pub const DEFAULT_SOLVER: &str = "both";
/// Default backend when `Options::backend` is empty.
pub const DEFAULT_BACKEND: &str = "custom";
/// Default optimization level (`0..=4`).
pub const DEFAULT_OPT: u8 = 4;

const VALID_EMIT: &[&str] = &["elf", "obj", "asm", "llvm", "check"];
const VALID_SOLVER: &[&str] = &["z3", "cvc5", "both", "kernel"];
const VALID_IMAGE: &[&str] = &["bin", "hex"];
const VALID_BACKEND: &[&str] = &["custom", "llvm"];

/// A foreign C relocatable object (`.o`) or static archive (`.a`) passed via `--link`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignObject {
    pub name: String,
    pub data: Vec<u8>,
}

/// Complete compilation configuration matching `hic` and `hibuild` worker flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// Target triple; empty selects the host Linux triple (or freestanding host triple).
    pub target: String,
    /// Target CPU profile (e.g. `"native"`, `"x86-64-v3"`, `"armv8.1-a,+lse"`).
    pub target_cpu: String,
    /// Artifact emit mode: `"elf"`, `"obj"`, `"asm"`, `"llvm"`, `"check"`, or any of
    /// the 44 domain emits in [`hi_domains::DOMAIN_EMITS`].
    pub emit: String,
    /// Codegen backend: `"custom"` (default) or `"llvm"`.
    pub backend: String,
    /// Optimization level `0..=4` (default `4`).
    pub opt: u8,
    /// Proof-obligation solver cross-check mode: `"z3"`, `"cvc5"`, `"both"`, or `"kernel"`.
    pub solver: String,
    /// Release-grade strict verification: forbids unverified passes, refused changes,
    /// unproved machine code, and missing/unknown requested external solvers.
    pub strict: bool,
    /// Backend optimization stages to disable for per-pass A/B ablation.
    pub disable_passes: Vec<String>,
    /// Freestanding bare-metal compilation (`*-unknown-none-elf`).
    pub freestanding: bool,
    /// Firmware image format (`""`, `"bin"`, or `"hex"`).
    pub image: String,
    /// Explicit freestanding arena size in bytes (`None` computes from allocation bound or default).
    pub arena_bytes: Option<u64>,
    /// Emit deterministic compilation decision trace (`I.EXPLAIN` + `Report::explain_trace`).
    pub explain: bool,
    /// Synthesize and kernel-verify a deterministic LLM strategy proposal certificate.
    pub llm_strategy: bool,
    /// Directories searched for imported modules (`a::b` -> `a/b.hi`).
    pub module_paths: Vec<PathBuf>,
    /// Compile as a separate-compilation library object (requires `emit == "obj"`).
    pub library: bool,
    /// Compile each imported module separately in parallel and link all objects.
    pub separate: bool,
    /// Foreign C `.o` objects and `.a` archives linked into a hosted executable.
    pub link_inputs: Vec<ForeignObject>,
    /// Instrument native code for profile-guided optimization.
    pub profile_generate: bool,
    /// Path to a profile file produced by an instrumented build.
    pub profile_use: Option<PathBuf>,
    /// Optional on-disk content-addressed query/proof cache directory.
    pub cache_dir: Option<PathBuf>,
    /// Logical source file path (used for diagnostics; never alters build output).
    pub source_path: Option<PathBuf>,
    /// Optional JSON in-toto / SLSA v1.1 provenance statement embedded in manifest.
    pub provenance: Option<Vec<u8>>,
    /// In-memory module map for hermetic `--worker` builds (keyed by `"a::b"` or `"a/b.hi"`).
    pub files: BTreeMap<String, Vec<u8>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            target: String::new(),
            target_cpu: String::new(),
            emit: DEFAULT_EMIT.to_owned(),
            backend: DEFAULT_BACKEND.to_owned(),
            opt: DEFAULT_OPT,
            solver: DEFAULT_SOLVER.to_owned(),
            strict: false,
            disable_passes: Vec::new(),
            freestanding: false,
            image: String::new(),
            arena_bytes: None,
            explain: false,
            llm_strategy: false,
            module_paths: Vec::new(),
            library: false,
            separate: false,
            link_inputs: Vec::new(),
            profile_generate: false,
            profile_use: None,
            cache_dir: None,
            source_path: None,
            provenance: None,
            files: BTreeMap::new(),
        }
    }
}

/// Lists every supported `--emit` mode (core artifacts + all 44 domain emits).
#[must_use]
pub fn emit_modes() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(VALID_EMIT.len() + DOMAIN_EMITS.len());
    out.extend_from_slice(VALID_EMIT);
    out.extend_from_slice(DOMAIN_EMITS);
    out
}

/// Returns the default target triple of the current Linux host.
pub fn host_triple(freestanding: bool) -> Result<String, CompileError> {
    let arch = host_arch().ok_or_else(|| {
        CompileError::simple(
            "E.OPTIONS",
            format!(
                "no default target for a {}/{} host: name one with --target",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        )
    })?;
    if freestanding {
        Ok(format!("{arch}-unknown-none-elf"))
    } else {
        Ok(format!("{arch}-unknown-linux-gnu"))
    }
}

fn host_arch() -> Option<&'static str> {
    if std::env::consts::OS != "linux" {
        return None;
    }
    match std::env::consts::ARCH {
        "x86_64" => Some("x86_64"),
        "aarch64" => Some("aarch64"),
        "riscv64" => Some("riscv64"),
        _ => None,
    }
}

fn example_cpu(arch: Target) -> &'static str {
    match arch {
        Target::X86_64 => "x86-64-v3",
        Target::AArch64 => "armv8.1-a",
        Target::RiscV64 => "rva22u64",
        _ => "",
    }
}

/// Resolves a target triple (defaulting to the host triple) and its CPU feature set.
pub fn resolve_target(
    triple: &str,
    cpu_spec: &str,
    freestanding: bool,
) -> Result<(String, Features), CompileError> {
    let triple = if triple.is_empty() {
        host_triple(freestanding)?
    } else {
        triple.to_owned()
    };
    if !hi_codegen::is_supported(&triple) {
        return Err(CompileError::simple(
            "E.OPTIONS",
            format!(
                "unsupported target {triple:?} (supported: {})",
                hi_codegen::supported_triples().join(", ")
            ),
        ));
    }
    let features = resolve_cpu(&triple, cpu_spec)?;
    Ok((triple, features))
}

fn resolve_cpu(triple: &str, spec: &str) -> Result<Features, CompileError> {
    let arch = hi_mir::parse_target(triple)
        .map_err(|e| CompileError::simple("E.OPTIONS", e.to_string()))?;
    if !hi_mir::has_cpu(arch) {
        if !spec.is_empty() {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!("--target-cpu does not apply to {triple}: the triple fixes its instruction set"),
            ));
        }
        return Ok(hi_mir::fixed_features(triple));
    }

    let spec = if spec.is_empty() { "native" } else { spec };
    let is_host_linux = host_arch() == Some(arch.as_str()) && triple.ends_with("-linux-gnu");
    if spec == "native" && !is_host_linux {
        return Err(CompileError::simple(
            "E.OPTIONS",
            format!(
                "target {triple} is not this machine, so it has no native CPU: name it with --target-cpu (for example {})",
                example_cpu(arch)
            ),
        ));
    }
    hi_mir::parse_cpu(
        arch,
        spec,
        Some(|| {
            if !is_host_linux {
                return Err(hi_mir::MirError::msg(format!(
                    "target {triple} is not this machine, so it has no native CPU: name it with --target-cpu (for example {})",
                    example_cpu(arch)
                )));
            }
            hi_mir::native_features(arch)
        }),
    )
    .map_err(|e| CompileError::simple("E.OPTIONS", e.to_string()))
}

/// Parses a positive byte size string with optional binary `K`/`M`/`G` suffix (e.g. `"65536"`, `"16M"`).
pub fn parse_bytes(s: &str) -> Result<u64, CompileError> {
    let (digits, shift) = if let Some(d) = s.strip_suffix('K') {
        (d, 10u32)
    } else if let Some(d) = s.strip_suffix('M') {
        (d, 20u32)
    } else if let Some(d) = s.strip_suffix('G') {
        (d, 30u32)
    } else {
        (s, 0u32)
    };
    let n: u64 = digits.parse().map_err(|_| {
        CompileError::simple(
            "E.OPTIONS",
            format!("arena size {s:?}: not a positive decimal size with an optional K, M or G"),
        )
    })?;
    if n == 0 {
        return Err(CompileError::simple(
            "E.OPTIONS",
            format!("arena size {s:?}: must be greater than zero"),
        ));
    }
    if n > (u64::MAX >> shift) {
        return Err(CompileError::simple(
            "E.OPTIONS",
            format!("arena size {s:?}: too large"),
        ));
    }
    Ok(n << shift)
}

/// Validated, normalized internal pipeline configuration derived from [`Options`].
#[derive(Debug, Clone)]
pub(crate) struct Config {
    pub target: String,
    pub target_arch: Target,
    pub cpu: Features,
    pub emit: String,
    pub backend: String,
    pub opt: u8,
    pub solver: String,
    pub strict: bool,
    pub disable_passes: Vec<String>,
    pub freestanding: bool,
    pub image: String,
    pub arena_bytes: u64,
    pub explain: bool,
    pub llm_strategy: bool,
    pub module_paths: Vec<PathBuf>,
    pub library: bool,
    pub separate: bool,
    pub link_inputs: Vec<ForeignObject>,
    pub profile_generate: bool,
    pub profile_counts: Option<BTreeMap<String, Vec<u64>>>,
    pub profile_raw: Vec<u8>,
    pub cache_dir: Option<PathBuf>,
    pub files: BTreeMap<String, Vec<u8>>,
    pub packages: BTreeMap<String, PkgRoot>,
    pub workspace: Option<Arc<Workspace>>,
}

impl Config {
    pub(crate) fn from_options(o: &Options) -> Result<Self, CompileError> {
        Self::from_options_with_packages(o, None)
    }

    pub(crate) fn from_options_with_packages(
        o: &Options,
        explicit_packages: Option<BTreeMap<String, PkgRoot>>,
    ) -> Result<Self, CompileError> {
        if o.profile_generate && o.profile_use.is_some() {
            return Err(CompileError::simple(
                "E.OPTIONS",
                "a build either generates a profile or uses one",
            ));
        }

        let (profile_counts, profile_raw) = if let Some(path) = &o.profile_use {
            let raw = std::fs::read(path).map_err(|e| {
                CompileError::simple("E.OPTIONS", format!("profile {}: {e}", path.display()))
            })?;
            let counts = parse_profile_bytes(&raw)?;
            (Some(counts), raw)
        } else {
            (None, Vec::new())
        };

        let (target, cpu) = resolve_target(&o.target, &o.target_cpu, o.freestanding)?;
        let target_arch = hi_mir::parse_target(&target)
            .map_err(|e| CompileError::simple("E.OPTIONS", e.to_string()))?;

        let freestanding = if hi_codegen::is_freestanding(&target) {
            true
        } else if o.freestanding {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!("freestanding compilation requires a *-unknown-none-elf target, got {target:?}"),
            ));
        } else {
            false
        };

        let emit = match o.emit.as_str() {
            "" => DEFAULT_EMIT.to_owned(),
            "object" => "obj".to_owned(),
            other => other.to_owned(),
        };
        if !VALID_EMIT.contains(&emit.as_str()) && !hi_domains::is_domain_emit(&emit) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!(
                    "unsupported emit mode {emit:?} (supported: {})",
                    emit_modes().join(", ")
                ),
            ));
        }

        let backend = if o.backend.is_empty() {
            DEFAULT_BACKEND.to_owned()
        } else {
            o.backend.clone()
        };
        if !VALID_BACKEND.contains(&backend.as_str()) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!(
                    "unsupported backend {backend:?} (supported: {})",
                    VALID_BACKEND.join(", ")
                ),
            ));
        }

        let solver = if o.solver.is_empty() {
            DEFAULT_SOLVER.to_owned()
        } else {
            o.solver.clone()
        };
        if !VALID_SOLVER.contains(&solver.as_str()) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!(
                    "unsupported solver {solver:?} (supported: {})",
                    VALID_SOLVER.join(", ")
                ),
            ));
        }

        if o.opt > 4 {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!("opt level {} out of range (0..=4)", o.opt),
            ));
        }

        if !o.image.is_empty() && !VALID_IMAGE.contains(&o.image.as_str()) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!(
                    "unsupported image format {:?} (supported: {})",
                    o.image,
                    VALID_IMAGE.join(", ")
                ),
            ));
        }

        let arena_bytes = match o.arena_bytes {
            Some(n) => {
                if !freestanding {
                    return Err(CompileError::simple(
                        "E.OPTIONS",
                        format!("an arena size applies to a freestanding target, not {target:?}"),
                    ));
                }
                if n == 0 {
                    return Err(CompileError::simple(
                        "E.OPTIONS",
                        "arena size must be greater than zero",
                    ));
                }
                n
            }
            None => 0,
        };

        if o.library && emit != "obj" {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!("a library is compiled to an object (--emit=obj), not {emit:?}"),
            ));
        }
        if (o.library || o.separate) && backend != "custom" {
            return Err(CompileError::simple(
                "E.OPTIONS",
                "separate compilation needs the custom backend",
            ));
        }
        if !o.image.is_empty() && emit != "elf" && emit != "obj" {
            return Err(CompileError::simple(
                "E.OPTIONS",
                format!(
                    "image format {:?} requires emit mode \"elf\" or \"obj\", got {emit:?}",
                    o.image
                ),
            ));
        }
        if !o.link_inputs.is_empty() && (emit != "elf" || backend != "custom" || freestanding) {
            return Err(CompileError::simple(
                "E.OPTIONS",
                "C objects and archives (--link) link into a hosted executable of the custom backend (--emit=elf)",
            ));
        }

        let (packages, workspace) = match explicit_packages {
            Some(pkgs) => (pkgs, None),
            None => match discover_workspace(o.source_path.as_deref())? {
                Some(ws) => (ws.graph.roots(), Some(ws)),
                None => (BTreeMap::new(), None),
            },
        };

        Ok(Self {
            target,
            target_arch,
            cpu,
            emit,
            backend,
            opt: o.opt,
            solver,
            strict: o.strict,
            disable_passes: o.disable_passes.clone(),
            freestanding,
            image: o.image.clone(),
            arena_bytes,
            explain: o.explain,
            llm_strategy: o.llm_strategy,
            module_paths: o.module_paths.clone(),
            library: o.library,
            separate: o.separate,
            link_inputs: o.link_inputs.clone(),
            profile_generate: o.profile_generate,
            profile_counts,
            profile_raw,
            cache_dir: o.cache_dir.clone(),
            files: o.files.clone(),
            packages,
            workspace,
        })
    }

    pub(crate) fn is_native_artifact(&self) -> bool {
        matches!(self.emit.as_str(), "elf" | "obj" | "asm" | "llvm") || !self.image.is_empty()
    }

    /// Checks whether two configs share identical front-end settings (for `Program::backend`).
    pub(crate) fn same_frontend(&self, other: &Self) -> bool {
        self.solver == other.solver
            && self.strict == other.strict
            && self.library == other.library
            && self.module_paths == other.module_paths
            && self.files == other.files
            && packages_eq(&self.packages, &other.packages)
    }

    /// Canonical CBOR digest of all build-significant configuration settings.
    /// Deliberately excludes `source_path` and `cache_dir` so relocated builds
    /// produce byte-identical artifacts (Axiom A11).
    pub(crate) fn digest(&self) -> Hash {
        let mut entries: Vec<(&str, Vec<u8>)> = Vec::with_capacity(18);
        let encode_str = |s: &str| {
            let mut e = CborEncoder::new();
            e.text(s);
            e.into_vec()
        };
        let encode_u64 = |n: u64| {
            let mut e = CborEncoder::new();
            e.uint(n);
            e.into_vec()
        };
        let encode_bool = |b: bool| {
            let mut e = CborEncoder::new();
            e.bool(b);
            e.into_vec()
        };
        let encode_hash = |h: Hash| {
            let mut e = CborEncoder::new();
            e.hash(&h);
            e.into_vec()
        };

        entries.push(("target", encode_str(&self.target)));
        entries.push(("cpu", encode_str(&self.cpu.to_string())));
        entries.push(("emit", encode_str(&self.emit)));
        entries.push(("opt", encode_u64(u64::from(self.opt))));
        entries.push(("solver", encode_str(&self.solver)));
        entries.push(("freestanding", encode_bool(self.freestanding)));
        entries.push(("image", encode_str(&self.image)));
        entries.push(("arena", encode_u64(self.arena_bytes)));
        entries.push(("backend", encode_str(&self.backend)));
        entries.push(("explain", encode_bool(self.explain)));
        entries.push(("llm_strategy", encode_bool(self.llm_strategy)));
        entries.push(("profile_generate", encode_bool(self.profile_generate)));
        entries.push(("profile_use", encode_hash(Hash::bytes(&self.profile_raw))));
        entries.push(("library", encode_bool(self.library)));
        entries.push(("separate", encode_bool(self.separate)));

        if !self.disable_passes.is_empty() {
            let mut e = CborEncoder::new();
            e.array(self.disable_passes.len());
            for s in &self.disable_passes {
                e.text(s);
            }
            entries.push(("disable_passes", e.into_vec()));
        }

        if !self.link_inputs.is_empty() {
            let mut concat = Vec::with_capacity(self.link_inputs.len() * 32);
            for f in &self.link_inputs {
                concat.extend_from_slice(Hash::bytes(&f.data).as_bytes());
            }
            entries.push(("link", encode_hash(Hash::bytes(&concat))));
        }

        entries.sort_by(|(a, _), (b, _)| hi_hash::cbor_key_cmp(a, b));
        let mut enc = CborEncoder::with_capacity(256);
        enc.map(entries.len());
        for (k, val_bytes) in entries {
            enc.text(k);
            enc.raw(&val_bytes);
        }
        Hash::bytes(enc.as_slice())
    }
}

fn parse_profile_bytes(raw: &[u8]) -> Result<BTreeMap<String, Vec<u64>>, CompileError> {
    if raw.is_empty() {
        return Ok(BTreeMap::new());
    }
    if let Ok(map) = serde_json::from_slice::<BTreeMap<String, Vec<u64>>>(raw) {
        return Ok(map);
    }
    // Simple line format: `<func> <c0> <c1> ...`
    let text = std::str::from_utf8(raw).map_err(|e| {
        CompileError::simple("E.OPTIONS", format!("profile file is not valid UTF-8/JSON: {e}"))
    })?;
    let mut out: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let mut counts = Vec::new();
        for tok in parts {
            let v: u64 = tok.parse().map_err(|_| {
                CompileError::simple("E.OPTIONS", format!("invalid profile count {tok:?}"))
            })?;
            counts.push(v);
        }
        out.insert(name.to_owned(), counts);
    }
    Ok(out)
}

fn packages_eq(a: &BTreeMap<String, PkgRoot>, b: &BTreeMap<String, PkgRoot>) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|((ka, va), (kb, vb))| {
            ka == kb && va.dir == vb.dir && va.files == vb.files
        })
}

/// Discovers the enclosing `hi.pkg`/`hi.lock` workspace strictly offline for
/// `source_path` and returns its resolved package roots (`pkg -> PkgRoot`).
pub fn discover_workspace_packages(
    source_path: &Path,
) -> Result<Option<BTreeMap<String, PkgRoot>>, CompileError> {
    Ok(discover_workspace(Some(source_path))?.map(|ws| ws.graph.roots()))
}

pub(crate) fn discover_workspace(
    source_path: Option<&Path>,
) -> Result<Option<Arc<Workspace>>, CompileError> {
    let Some(path) = source_path else {
        return Ok(None);
    };
    let s = path.to_string_lossy();
    if s.is_empty() || s.starts_with('<') || s.starts_with('@') {
        return Ok(None);
    }
    hi_build::pkgs::discover(path).map_err(|e| CompileError::simple("E.PACKAGES", e.to_string()))
}

/// Enforces workspace package namespace ownership and import visibility (§7.1)
/// for a parsed workspace source file, emitting `E.PACKAGES` on undeclared
/// package imports or reserved package module declarations.
pub(crate) fn check_workspace_file(
    ws: &Workspace,
    file: &hi_syntax::File,
    source_path: Option<&Path>,
    src: &[u8],
    loc: &Locator,
) -> Result<(), CompileError> {
    let label = source_path
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| loc.primary.clone());
    let mut sources = BTreeMap::new();
    sources.insert(label, src.to_vec());
    if let Err(e) = ws.graph.workspace_imports(&sources) {
        let msg = e.to_string();
        let span = file
            .decls
            .iter()
            .find(|d| {
                d.kind == hi_syntax::DeclKind::Import
                    && msg.contains(&format!("import {}", d.path))
            })
            .map(|d| loc.span(d.span))
            .unwrap_or_default();
        let diag = error_diag("E.PACKAGES", msg.clone(), span, Vec::new());
        return Err(CompileError::new("E.PACKAGES", msg, vec![diag]));
    }
    Ok(())
}

/// Resolves `choice` (`"kernel"`, `"z3"`, `"cvc5"`, `"both"`) to the
/// [`hi_core::SolverMode`] whose external solver binaries are installed on
/// `PATH`, avoiding aborting non-strict builds before `solvers::cross_check`
/// emits `W.SOLVER` (or `E.SOLVER` under `--strict`).
#[must_use]
pub(crate) fn effective_core_solver(choice: &str) -> hi_core::SolverMode {
    match choice {
        "z3" => {
            if hi_solver::available(&["z3"]).is_some() {
                hi_core::SolverMode::Z3
            } else {
                hi_core::SolverMode::Kernel
            }
        }
        "cvc5" => {
            if hi_solver::available(&["cvc5"]).is_some() {
                hi_core::SolverMode::Cvc5
            } else {
                hi_core::SolverMode::Kernel
            }
        }
        "both" => match (
            hi_solver::available(&["z3"]).is_some(),
            hi_solver::available(&["cvc5"]).is_some(),
        ) {
            (true, true) => hi_core::SolverMode::Both,
            (true, false) => hi_core::SolverMode::Z3,
            (false, true) => hi_core::SolverMode::Cvc5,
            (false, false) => hi_core::SolverMode::Kernel,
        },
        _ => hi_core::SolverMode::Kernel,
    }
}

/// Resolves module path `a::b` from `files` (in-memory worker map), `packages`
/// (strictly by leading package name, never falling through to `module_paths`),
/// or `module_paths` directories, recording each loaded source in `locator`.
pub(crate) fn resolve_module(
    mod_path: &str,
    files: &BTreeMap<String, Vec<u8>>,
    packages: &BTreeMap<String, PkgRoot>,
    module_paths: &[PathBuf],
    locator: Option<&Mutex<Locator>>,
) -> Result<Vec<u8>, KernelError> {
    let rel = format!("{}.hi", mod_path.replace("::", "/"));

    // 1. Check in-memory `--worker` map by module path (`a::b`) or relative path (`a/b.hi`).
    if let Some(src) = files.get(mod_path).or_else(|| files.get(&rel)) {
        if let Some(loc) = locator {
            loc.lock().add(rel.clone(), rel, src.clone());
        }
        return Ok(src.clone());
    }

    // 2. Resolve `pkg::...` strictly from package `pkg`'s root (never falling through to `module_paths`).
    let pkg = mod_path.split("::").next().unwrap_or(mod_path);
    if let Some(root) = packages.get(pkg) {
        let (src, diag_name) = root
            .read_file(pkg, &rel)
            .map_err(|e| KernelError::msg(format!("module {mod_path} in package {pkg}: {e}")))?;
        if let Some(loc) = locator {
            loc.lock().add(diag_name, rel, src.clone());
        }
        return Ok(src);
    }

    // 3. Search module-path directories on disk.
    for dir in module_paths {
        let file = dir.join(&rel);
        match std::fs::read(&file) {
            Ok(src) => {
                if let Some(loc) = locator {
                    loc.lock()
                        .add(file.to_string_lossy().into_owned(), rel, src.clone());
                }
                return Ok(src);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(KernelError::msg(format!(
                    "reading module {mod_path} ({}): {e}",
                    file.display()
                )));
            }
        }
    }

    let searched: Vec<String> = module_paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    Err(KernelError::msg(format!(
        "module {mod_path} not found on the module path ({})",
        searched.join(", ")
    )))
}

/// Returns whether a module resolver should be wired for the given `files`,
/// `packages`, and `module_paths`.
#[must_use]
pub(crate) fn has_module_resolver(
    files: &BTreeMap<String, Vec<u8>>,
    packages: &BTreeMap<String, PkgRoot>,
    module_paths: &[PathBuf],
) -> bool {
    !files.is_empty() || !packages.is_empty() || !module_paths.is_empty()
}

/// Helper to check whether `path` has a `.hi` extension.
#[must_use]
pub(crate) fn strip_hi_ext(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "module".to_owned())
}
