//! Golden sidecar comparison and update suite (`<source>.golden`).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::cross::{is_bpf_only_error, skip_or_fail};
use crate::error::{Case, Outcome, VerifyError};
use crate::source::{BPF_TRIPLE, Program};

/// Sidecar JSON format holding a program's expected exit status and stdout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct GoldenData {
    exit: i32,
    stdout: String,
}

/// Returns the `.golden` sidecar path corresponding to `source`.
#[must_use]
pub fn golden_path(source: &Path) -> PathBuf {
    let s = source.to_string_lossy();
    if let Some(stem) = s.strip_suffix(".hi") {
        PathBuf::from(format!("{stem}.golden"))
    } else {
        PathBuf::from(format!("{s}.golden"))
    }
}

/// Runs `p` natively (or in the eBPF VM for eBPF-only entries) and compares
/// `{exit, stdout}` against `<source>.golden`. When `update` is true, creates
/// or updates the sidecar from the run.
#[must_use]
pub fn golden(p: &Program, update: bool) -> Vec<Case> {
    let name = p.path.to_string_lossy().into_owned();
    let path = golden_path(&p.path);
    let want = match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !update {
                return Vec::new();
            }
            None
        }
        Err(e) => {
            return vec![Case::fail(name, "golden", "", e.to_string())];
        }
    };

    let mut target = String::new();
    let got = match p.native(&[]) {
        Ok(out) => out,
        Err(err) if is_bpf_only_error(&err) => {
            target = BPF_TRIPLE.to_owned();
            match p.bpf(&[]) {
                Ok(out) => out,
                Err(berr) => return skip_or_fail(name, "golden", &target, &berr),
            }
        }
        Err(err) => return skip_or_fail(name, "golden", "", &err),
    };

    let mut encoded = match serde_json::to_string_pretty(&GoldenData {
        exit: got.exit,
        stdout: got.stdout.clone(),
    }) {
        Ok(s) => s,
        Err(e) => return vec![Case::fail(name, "golden", target, e.to_string())],
    };
    encoded.push('\n');
    let encoded_bytes = encoded.into_bytes();

    if update {
        if want.as_deref() == Some(encoded_bytes.as_slice()) {
            return vec![Case::pass(name, "golden", target, "unchanged")];
        }
        return match hi_build::write_atomic(&path, &encoded_bytes, 0o644) {
            Ok(()) => vec![Case::pass(
                name,
                "golden",
                target,
                format!("updated {}", path.display()),
            )],
            Err(e) => vec![Case::fail(name, "golden", target, e.to_string())],
        };
    }

    let want_bytes = want.unwrap_or_default();
    if want_bytes == encoded_bytes {
        return vec![Case::pass(name, "golden", target, got.describe())];
    }

    match serde_json::from_slice::<GoldenData>(&want_bytes) {
        Ok(w) => {
            if w.exit == got.exit && w.stdout == got.stdout {
                vec![Case::pass(name, "golden", target, got.describe())]
            } else {
                let want_out = Outcome {
                    exit: w.exit,
                    stdout: w.stdout,
                    ..Outcome::default()
                };
                vec![Case::fail(
                    name,
                    "golden",
                    target,
                    format!("{}, golden {}", got.describe(), want_out.describe()),
                )]
            }
        }
        Err(e) => vec![Case::fail(
            name,
            "golden",
            target,
            format!("{}: {e}", path.display()),
        )],
    }
}

/// Reads the expected `{exit, stdout}` outcome from `source`'s `.golden` sidecar.
pub fn read_golden(source: &Path) -> Result<Outcome, VerifyError> {
    let path = golden_path(source);
    let data = std::fs::read(&path)?;
    let g: GoldenData = serde_json::from_slice(&data)
        .map_err(|e| VerifyError::msg(format!("{}: {e}", path.display())))?;
    Ok(Outcome {
        exit: g.exit,
        stdout: g.stdout,
        ..Outcome::default()
    })
}
