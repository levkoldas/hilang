//! Debug Adapter Protocol (DAP) wire types and `Content-Length` JSON-RPC framing.

use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Errors arising from DAP transport framing or protocol operations.
#[derive(Debug, Error)]
pub enum DapError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("framing error: {0}")]
    Framing(String),
    #[error("unexpected EOF")]
    Eof,
    #[error("{0}")]
    Message(String),
}

impl DapError {
    pub fn msg(s: impl Into<String>) -> Self {
        Self::Message(s.into())
    }
}

/// Incoming DAP protocol message (primarily `"request"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolMessage {
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Value>,
}

/// Outgoing DAP response message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: String,
    pub request_seq: i64,
    pub success: bool,
    pub command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

impl Response {
    pub fn ok(seq: i64, request_seq: i64, command: impl Into<String>, body: Option<Value>) -> Self {
        Self {
            seq,
            msg_type: "response".to_owned(),
            request_seq,
            success: true,
            command: command.into(),
            message: None,
            body,
        }
    }

    pub fn err(
        seq: i64,
        request_seq: i64,
        command: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            seq,
            msg_type: "response".to_owned(),
            request_seq,
            success: false,
            command: command.into(),
            message: Some(message.into()),
            body: None,
        }
    }
}

/// Outgoing DAP event message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: String,
    pub event: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

impl Event {
    pub fn new(seq: i64, event: impl Into<String>, body: Option<Value>) -> Self {
        Self {
            seq,
            msg_type: "event".to_owned(),
            event: event.into(),
            body,
        }
    }
}

/// Generic outgoing or incoming wire envelope (used by tests and `DapSession`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireMessage {
    #[serde(default)]
    pub seq: i64,
    #[serde(rename = "type")]
    pub msg_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_seq: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub success: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

/// DAP source descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Source {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Source {
    pub fn from_path(path: impl Into<String>) -> Self {
        let p = path.into();
        let name = std::path::Path::new(&p)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        Self {
            name,
            path: Some(p),
        }
    }

    pub fn path_only(path: impl Into<String>) -> Self {
        Self {
            name: None,
            path: Some(path.into()),
        }
    }
}

/// DAP breakpoint descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Breakpoint {
    pub id: i64,
    pub verified: bool,
    #[serde(default, skip_serializing_if = "is_zero_i64")]
    pub line: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}

/// DAP stack frame descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StackFrame {
    pub id: i64,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    pub line: i64,
    pub column: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presentation_hint: Option<String>,
}

/// DAP scope descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Scope {
    pub name: String,
    pub presentation_hint: String,
    pub variables_reference: i64,
    pub expensive: bool,
}

/// DAP variable descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Variable {
    pub name: String,
    pub value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    pub variables_reference: i64,
}

impl Variable {
    pub fn new(
        name: impl Into<String>,
        value: impl Into<String>,
        ty: impl Into<String>,
    ) -> Self {
        let t = ty.into();
        Self {
            name: name.into(),
            value: value.into(),
            r#type: if t.is_empty() { None } else { Some(t) },
            variables_reference: 0,
        }
    }
}

/// DAP thread descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ThreadInfo {
    pub id: i64,
    pub name: String,
}

/// Internal scope group returned by backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeGroup {
    pub name: String,
    pub hint: String,
    pub vars: Vec<Variable>,
}

/// Arguments of the `launch` request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaunchArgs {
    /// HILANG source file (compiled automatically) or compiled ELF64 executable.
    #[serde(default)]
    pub program: String,
    /// Program command-line arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// Program working directory.
    #[serde(default)]
    pub cwd: String,
    /// Pause at `main` entry before running.
    #[serde(default)]
    pub stop_on_entry: bool,
    /// Module search paths for imported HILANG modules.
    #[serde(default)]
    pub module_path: Vec<String>,
    /// Target triple override (empty selects the host triple).
    #[serde(default)]
    pub target: String,
    /// Optimization level override (`0..=4`); `None` uses the compiler default.
    #[serde(default)]
    pub opt: Option<u8>,
}

/// Arguments of the `attach` request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachArgs {
    /// Process ID of an already-running native process to attach to.
    #[serde(default)]
    pub pid: i64,
    /// Optional HILANG source file or executable path for symbol/source resolution.
    #[serde(default)]
    pub program: String,
    /// Optional working directory for resolving relative paths.
    #[serde(default)]
    pub cwd: String,
    /// Pause immediately on `configurationDone` without resuming execution.
    #[serde(default)]
    pub stop_on_entry: bool,
    /// Module search paths for imported HILANG modules.
    #[serde(default)]
    pub module_path: Vec<String>,
}

/// Access mode for a DAP data breakpoint / hardware watchpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DataBreakpointAccessType {
    Read,
    #[default]
    Write,
    ReadWrite,
}

/// Body of the `dataBreakpointInfo` response.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DataBreakpointInfo {
    #[serde(default)]
    pub data_id: Option<String>,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_types: Option<Vec<DataBreakpointAccessType>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub can_persist: Option<bool>,
}

/// One data breakpoint specification in `setDataBreakpoints`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DataBreakpoint {
    pub data_id: String,
    #[serde(default)]
    pub access_type: Option<DataBreakpointAccessType>,
    #[serde(default)]
    pub condition: String,
    #[serde(default)]
    pub hit_condition: String,
}

/// Body of the `launch` or `attach` response explaining which backend mode is active.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LaunchInfo {
    /// `"native"` or `"interpreter"`.
    pub mode: String,
    pub program: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl LaunchInfo {
    pub fn describe(&self) -> String {
        if self.mode == "native" {
            format!(
                "hidap: debugging {} natively (process {}, target {})\n",
                self.program,
                self.pid.unwrap_or(0),
                self.target.as_deref().unwrap_or("")
            )
        } else {
            format!(
                "hidap: running {} under the reference interpreter: {}\n",
                self.program,
                self.reason.as_deref().unwrap_or("fallback")
            )
        }
    }
}

/// Adapter capabilities returned by `initialize`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    pub supports_configuration_done_request: bool,
    pub supports_function_breakpoints: bool,
    pub supports_conditional_breakpoints: bool,
    pub supports_hit_conditional_breakpoints: bool,
    pub supports_log_points: bool,
    pub supports_set_variable: bool,
    pub supports_evaluate_for_hovers: bool,
    pub supports_terminate_request: bool,
    pub supports_data_breakpoints: bool,
    pub exception_breakpoint_filters: Vec<Value>,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            supports_configuration_done_request: true,
            supports_function_breakpoints: true,
            supports_conditional_breakpoints: true,
            supports_hit_conditional_breakpoints: true,
            supports_log_points: true,
            supports_set_variable: true,
            supports_evaluate_for_hovers: true,
            supports_terminate_request: true,
            supports_data_breakpoints: true,
            exception_breakpoint_filters: Vec::new(),
        }
    }
}

/// Maximum accepted DAP Content-Length payload (64 MiB).
const MAX_CONTENT_LENGTH: usize = 64 * 1024 * 1024;

/// Reads a single `Content-Length`-framed JSON-RPC payload from `reader`.
pub fn read_raw_frame<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, DapError> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    let mut any_header = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(DapError::Eof);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if any_header {
                break;
            }
            continue;
        }
        any_header = true;
        if let Some((name, val)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            let parsed = val.trim().parse::<usize>().map_err(|_| {
                DapError::Framing(format!("invalid Content-Length header: {trimmed:?}"))
            })?;
            if parsed > MAX_CONTENT_LENGTH {
                return Err(DapError::Framing(format!(
                    "Content-Length {parsed} exceeds maximum {MAX_CONTENT_LENGTH}"
                )));
            }
            content_length = Some(parsed);
        }
    }

    let len = content_length
        .ok_or_else(|| DapError::Framing("missing Content-Length header".to_owned()))?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

/// Reads and deserializes one DAP [`ProtocolMessage`] from `reader`.
pub fn read_message<R: BufRead>(reader: &mut R) -> Result<ProtocolMessage, DapError> {
    let raw = read_raw_frame(reader)?;
    Ok(serde_json::from_slice(&raw)?)
}

/// Serializes `value` as JSON and writes it with a DAP `Content-Length` header.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, value: &T) -> Result<(), DapError> {
    let body = serde_json::to_vec(value)?;
    write!(writer, "Content-Length: {}\r\n\r\n", body.len())?;
    writer.write_all(&body)?;
    writer.flush()?;
    Ok(())
}

/// Encodes `body` as a framed DAP `Content-Length` string (convenience helper).
#[must_use]
pub fn frame_bytes(body: &[u8]) -> Vec<u8> {
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut out = Vec::with_capacity(header.len() + body.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(body);
    out
}
