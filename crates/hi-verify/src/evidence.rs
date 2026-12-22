//! Tree-bound evidence records (`dist/evidence/<suite>.json`) for heavy
//! benchmark and A/B ablation suites.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::error::{Case, CaseStatus, VerifyError};

/// Directory relative to the repository root where evidence JSON records live.
pub const EVIDENCE_DIR: &str = "dist/evidence";

/// Recorded outcome of a heavy suite (`perf` or `ab`) bound to a SHA-256 content
/// hash of the repository's inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRecord {
    pub suite: String,
    pub inputs: String,
    pub passed: bool,
    pub cases: usize,
    pub skipped: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed: Vec<String>,
    pub summary: String,
}

impl EvidenceRecord {
    pub fn validate(&self, suite: &str) -> Result<(), VerifyError> {
        if self.suite != suite
            || self.inputs.is_empty()
            || self.cases < 1
            || self.cases < self.skipped
            || (self.cases - self.skipped) < self.failed.len()
            || self.passed != self.failed.is_empty()
        {
            return Err(VerifyError::msg(format!(
                "{suite} evidence has inconsistent suite, inputs or case totals"
            )));
        }
        if self.passed && (self.cases - self.skipped < 2 || self.summary.trim().is_empty()) {
            return Err(VerifyError::msg(format!(
                "{suite} evidence lacks a measurement or passing gate"
            )));
        }
        Ok(())
    }
}

const TREE_INPUT_ROOTS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "Makefile",
    "crates",
    "std",
    "testdata",
    "benchmarks",
];

const GENERATED_SUFFIXES: &[&str] = &[
    ".exe",
    ".test",
    ".out",
    ".elf",
    ".o",
    ".obj",
    ".wasm",
    ".bin",
    ".hex",
    ".img",
    ".hilib",
    ".testlog",
    ".manifest.json",
    ".log",
];

/// Computes a deterministic SHA-256 content hash of the repository inputs under
/// `root` (skipping hidden files/dirs, `*.md`, `target/`, and build outputs).
pub fn tree_inputs(root: &Path) -> Result<String, VerifyError> {
    let mut hasher = Sha256::new();
    for &top in TREE_INPUT_ROOTS {
        let p = root.join(top);
        if !p.exists() {
            continue;
        }
        walk_inputs(root, &p, &mut hasher)?;
    }
    Ok(hex::encode(hasher.finalize()))
}

fn walk_inputs(root: &Path, path: &Path, hasher: &mut Sha256) -> Result<(), VerifyError> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_symlink() {
        return Ok(());
    }
    if meta.is_dir() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.starts_with('.') || name == "target" {
            return Ok(());
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .collect();
        entries.sort();
        for entry in entries {
            walk_inputs(root, &entry, hasher)?;
        }
        return Ok(());
    }
    if !meta.is_file() {
        return Ok(());
    }
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    if !is_tree_input(&rel) {
        return Ok(());
    }
    let data = std::fs::read(path)?;
    hasher.update(rel.as_bytes());
    hasher.update([0u8]);
    hasher.update(data.len().to_string().as_bytes());
    hasher.update([0u8]);
    hasher.update(&data);
    Ok(())
}

fn is_tree_input(rel: &str) -> bool {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    if name.starts_with('.') || name.ends_with(".md") {
        return false;
    }
    if name.starts_with("qemu_") && name.ends_with(".core") {
        return false;
    }
    for &suffix in GENERATED_SUFFIXES {
        if name.ends_with(suffix) {
            return false;
        }
    }
    true
}

/// Active evidence recording session bound to a snapshot of `tree_inputs`.
#[derive(Debug, Clone)]
pub struct EvidenceRun {
    root: PathBuf,
    suite: String,
    inputs: String,
}

/// Starts recording evidence for `suite` if `bench_dir` is `<repo>/benchmarks`
/// of a Cargo workspace or Go module. Returns `Ok(None)` otherwise.
pub fn start_evidence(bench_dir: &Path, suite: &str) -> Result<Option<EvidenceRun>, VerifyError> {
    let abs = std::fs::canonicalize(bench_dir).unwrap_or_else(|_| bench_dir.to_path_buf());
    if abs.file_name().and_then(|n| n.to_str()) != Some("benchmarks") {
        return Ok(None);
    }
    let Some(root) = abs.parent() else {
        return Ok(None);
    };
    if !root.join("Cargo.toml").is_file() && !root.join("go.mod").is_file() {
        return Ok(None);
    }
    let inputs = tree_inputs(root)?;
    Ok(Some(EvidenceRun {
        root: root.to_path_buf(),
        suite: suite.to_owned(),
        inputs,
    }))
}

impl EvidenceRun {
    /// Verifies that the tree did not change during the run and atomically
    /// writes `dist/evidence/<suite>.json`.
    pub fn finish(&self, cases: &[Case]) -> Result<(), VerifyError> {
        let now = tree_inputs(&self.root)?;
        if now != self.inputs {
            return Err(VerifyError::msg(format!(
                "the tree changed while the {} suite ran: its outcome is not recorded",
                self.suite
            )));
        }
        let mut rec = EvidenceRecord {
            suite: self.suite.clone(),
            inputs: self.inputs.clone(),
            passed: false,
            cases: cases.len(),
            skipped: 0,
            failed: Vec::new(),
            summary: String::new(),
        };
        for c in cases {
            if c.mode != self.suite {
                return Err(VerifyError::msg(format!(
                    "{} evidence includes a {:?} case",
                    self.suite, c.mode
                )));
            }
            match c.status {
                CaseStatus::Fail => {
                    let base = Path::new(&c.name)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| c.name.clone());
                    rec.failed.push(format!("{base} [{}]: {}", c.target, c.detail));
                }
                CaseStatus::Skip => rec.skipped += 1,
                CaseStatus::Pass => {
                    if c.target == "gate" {
                        if !rec.summary.is_empty() || c.detail.trim().is_empty() {
                            return Err(VerifyError::msg(format!(
                                "{} evidence has a duplicate or empty gate",
                                self.suite
                            )));
                        }
                        rec.summary = c.detail.clone();
                    }
                }
            }
        }
        rec.passed = rec.failed.is_empty();
        rec.validate(&self.suite)?;
        let mut encoded = serde_json::to_string_pretty(&rec)?;
        encoded.push('\n');
        let out_path = self
            .root
            .join(EVIDENCE_DIR)
            .join(format!("{}.json", self.suite));
        hi_build::write_atomic(&out_path, encoded.as_bytes(), 0o644)
            .map_err(|e| VerifyError::msg(e.to_string()))
    }
}

/// Reads and validates `dist/evidence/<suite>.json` under `root`.
/// Returns `Ok(None)` if no evidence record exists yet.
pub fn read_evidence(root: &Path, suite: &str) -> Result<Option<EvidenceRecord>, VerifyError> {
    let path = root.join(EVIDENCE_DIR).join(format!("{suite}.json"));
    let data = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(VerifyError::Io(e)),
    };
    let rec: EvidenceRecord = serde_json::from_slice(&data)
        .map_err(|e| VerifyError::msg(format!("{EVIDENCE_DIR}/{suite}.json: {e}")))?;
    rec.validate(suite)
        .map_err(|e| VerifyError::msg(format!("{EVIDENCE_DIR}/{suite}.json: {e}")))?;
    Ok(Some(rec))
}
