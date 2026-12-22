//! Shared verification error types, test case records, and execution outcomes.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Unified error type returned by verification harness operations.
#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("no runner for target {triple}: {reason}")]
    NoRunner { triple: String, reason: String },

    #[error("{triple}: no exit in time ({timeout_ms}ms)")]
    Timeout { triple: String, timeout_ms: u64 },

    #[error("not natively runnable: {0}")]
    NotRunnable(String),

    #[error("invalid verification mode {0:?}")]
    InvalidMode(String),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("compiler ({code}): {message}")]
    Compiler { code: String, message: String },

    #[error("parse: {0}")]
    Parse(String),

    #[error("emulator: {0}")]
    Emu(#[from] hi_emu::EmuError),

    #[error("{0}")]
    Message(String),
}

impl VerifyError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }

    #[must_use]
    pub fn is_no_runner(&self) -> bool {
        matches!(self, Self::NoRunner { .. })
    }

    #[must_use]
    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Timeout { .. })
    }

    #[must_use]
    pub fn is_not_runnable(&self) -> bool {
        matches!(self, Self::NotRunnable(_))
    }
}

/// Outcome status of one verification case or domain suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaseStatus {
    Pass,
    Fail,
    Skip,
}

impl CaseStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Skip => "skip",
        }
    }
}

impl fmt::Display for CaseStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of one verification test case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Case {
    pub name: String,
    pub mode: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub target: String,
    pub status: CaseStatus,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

impl Case {
    #[must_use]
    pub fn pass(
        name: impl Into<String>,
        mode: impl Into<String>,
        target: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            mode: mode.into(),
            target: target.into(),
            status: CaseStatus::Pass,
            detail: detail.into(),
        }
    }

    #[must_use]
    pub fn fail(
        name: impl Into<String>,
        mode: impl Into<String>,
        target: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            mode: mode.into(),
            target: target.into(),
            status: CaseStatus::Fail,
            detail: detail.into(),
        }
    }

    #[must_use]
    pub fn skip(
        name: impl Into<String>,
        mode: impl Into<String>,
        target: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            mode: mode.into(),
            target: target.into(),
            status: CaseStatus::Skip,
            detail: detail.into(),
        }
    }
}

/// Observed outcome of executing a compiled program.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Outcome {
    pub exit: i32,
    pub stdout: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub stderr: String,
    /// Terminating signal name, if killed by a signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<String>,
    /// Raw `hilang.profile` bytes emitted by an instrumented run.
    #[serde(skip)]
    pub profile: Option<Vec<u8>>,
}

impl Outcome {
    #[must_use]
    pub fn equal_observable(&self, other: &Self) -> bool {
        self.exit == other.exit && self.stdout == other.stdout && self.stderr == other.stderr
    }

    #[must_use]
    pub fn describe(&self) -> String {
        let mut s = format!("exit {}", self.exit);
        if let Some(sig) = &self.signal
            && !sig.is_empty()
        {
            s.push_str(" (");
            s.push_str(sig);
            s.push(')');
        }
        if !self.stdout.is_empty() {
            s.push_str(&format!(", stdout {:?}", self.stdout));
        }
        if !self.stderr.is_empty() {
            s.push_str(&format!(", stderr {:?}", self.stderr));
        }
        s
    }
}
