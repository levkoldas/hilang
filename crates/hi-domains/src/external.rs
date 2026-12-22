//! External validator runner (`spirv-val`, `p4test`, `proverif`, `verilator`, etc.).
//!
//! When an optional external validator is not installed on `PATH`, the result is
//! [`ExternalStatus::Skipped`] and the pass relies on its in-house validator while
//! recording the skipped status in the manifest artifact.

use std::collections::BTreeMap;
use std::process::Command;

use hi_hash::CborValue;

/// Outcome of running an optional external artifact validator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExternalStatus {
    Passed,
    Failed,
    Skipped,
}

impl ExternalStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }
}

/// Structured record of an external validator invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalResult {
    pub tool: String,
    pub status: ExternalStatus,
    pub detail: String,
}

impl ExternalResult {
    /// Converts the result to a canonical CBOR map for artifact recording.
    pub fn to_cbor(&self) -> CborValue {
        let mut m = BTreeMap::new();
        m.insert(
            "tool".to_string(),
            CborValue::Text(self.tool.clone()),
        );
        m.insert(
            "status".to_string(),
            CborValue::Text(self.status.as_str().to_string()),
        );
        if !self.detail.is_empty() {
            m.insert(
                "detail".to_string(),
                CborValue::Text(self.detail.clone()),
            );
        }
        CborValue::Map(m.into_iter().map(|(k, v)| (CborValue::Text(k), v)).collect())
    }
}

/// Runs `tool` from `PATH` on `data` written to a temporary file named `file_name`
/// with `args` preceding the file path.
pub fn run_external(
    tool: &str,
    file_name: &str,
    data: &[u8],
    args: &[&str],
) -> Result<(ExternalResult, Vec<u8>), String> {
    let Some(exe) = find_on_path(tool) else {
        return Ok((
            ExternalResult {
                tool: tool.to_string(),
                status: ExternalStatus::Skipped,
                detail: format!("{tool} is not on the PATH"),
            },
            Vec::new(),
        ));
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "hilang-{tool}-{}-{}",
        std::process::id(),
        hi_hash::Hash::bytes(data).short_hex()
    ));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| format!("external {tool}: {e}"))?;
    let file_path = tmp_dir.join(file_name);
    let write_res = std::fs::write(&file_path, data);
    if let Err(e) = write_res {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(format!("external {tool}: {e}"));
    }

    let output = Command::new(exe)
        .args(args)
        .arg(&file_path)
        .output();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let output = output.map_err(|e| format!("external {tool}: {e}"))?;
    let mut combined = output.stdout;
    combined.extend_from_slice(&output.stderr);

    if !output.status.success() {
        let detail = output.status.to_string();
        let text = String::from_utf8_lossy(&combined);
        return Err(format!(
            "{tool} rejects the artifact: {detail}\n{text}"
        ));
    }

    Ok((
        ExternalResult {
            tool: tool.to_string(),
            status: ExternalStatus::Passed,
            detail: String::new(),
        },
        combined,
    ))
}

fn find_on_path(tool: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(tool);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
