//! Domain pass registration contracts, outcome types, CBOR helpers, and
//! effect-scoping combinators shared by all 40 domain families.

use std::collections::BTreeMap;

use hi_hash::CborValue;
use hi_kernel::ast::{CoreDiagnostic, ModuleData};
use thiserror::Error;

use crate::view::DomainView;

/// Classification of a domain pass (determines pipeline scheduling & manifest status).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DomainClass {
    /// Verifies domain invariants; leaves module unchanged (`Checked`) or fails with `CoreDiagnostic`.
    Check,
    /// Computes structured metrics/reports recorded in manifest `domain_reports` (`Domain`).
    Report,
    /// Rewrites CORE; output is recertified and re-admitted by `hi-kernel` (`Transformed`).
    Transform,
    /// Lowers module to a validated domain artifact (`Domain`); emitted via `--emit`.
    Artifact,
}

impl DomainClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Check => "check",
            Self::Report => "report",
            Self::Transform => "transform",
            Self::Artifact => "artifact",
        }
    }
}

impl std::fmt::Display for DomainClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by a domain pass or emitter.
#[derive(Debug, Error, Clone)]
pub enum DomainError {
    #[error("{0}")]
    Diagnostic(CoreDiagnostic),
    #[error("{0}")]
    Message(String),
}

impl From<CoreDiagnostic> for DomainError {
    fn from(d: CoreDiagnostic) -> Self {
        Self::Diagnostic(d)
    }
}

impl From<String> for DomainError {
    fn from(s: String) -> Self {
        Self::Message(s)
    }
}

impl From<&str> for DomainError {
    fn from(s: &str) -> Self {
        Self::Message(s.to_string())
    }
}

/// Result produced by a domain pass when the module contains relevant constructs.
#[derive(Debug, Clone)]
pub struct DomainOutcome {
    /// Canonical CBOR record of what the pass checked or computed.
    pub artifact: CborValue,
    /// Rewritten CORE module for [`DomainClass::Transform`] passes.
    pub module: Option<ModuleData>,
    /// Manifest `domain_reports` fields for [`DomainClass::Report`] passes.
    pub fields: BTreeMap<String, serde_json::Value>,
}

impl Default for DomainOutcome {
    fn default() -> Self {
        Self {
            artifact: CborValue::Null,
            module: None,
            fields: BTreeMap::new(),
        }
    }
}

impl DomainOutcome {
    pub fn checked(artifact: CborValue) -> Self {
        Self {
            artifact,
            module: None,
            fields: BTreeMap::new(),
        }
    }

    pub fn report(artifact: CborValue, fields: BTreeMap<String, serde_json::Value>) -> Self {
        Self {
            artifact,
            module: None,
            fields,
        }
    }

    pub fn transform(artifact: CborValue, module: ModuleData) -> Self {
        Self {
            artifact,
            module: Some(module),
            fields: BTreeMap::new(),
        }
    }

    pub fn transform_with_fields(
        artifact: CborValue,
        module: ModuleData,
        fields: BTreeMap<String, serde_json::Value>,
    ) -> Self {
        Self {
            artifact,
            module: Some(module),
            fields,
        }
    }
}

/// Signature of a domain pass implementation.
///
/// Returns `Ok(None)` when the module has nothing for this pass (declined),
/// `Ok(Some(outcome))` when the pass ran and succeeded, or `Err(e)` when the
/// module violates the domain's check/extraction rules.
pub type DomainPassFn = fn(&DomainView) -> Result<Option<DomainOutcome>, DomainError>;

/// Signature of a `--emit <name>` domain artifact emitter.
pub type DomainEmitterFn = fn(&DomainView) -> Result<Vec<u8>, DomainError>;

/// One registered domain pass entry.
#[derive(Clone, Copy)]
pub struct DomainPassSpec {
    pub name: &'static str,
    pub class: DomainClass,
    pub run: DomainPassFn,
}

/// One registered `--emit` artifact emitter.
#[derive(Clone, Copy)]
pub struct DomainEmitterSpec {
    pub name: &'static str,
    pub emit: DomainEmitterFn,
}

/// A domain family's pass & emitter table.
pub struct DomainTable {
    pub location: &'static str,
    pub subject: &'static str,
    pub effects: Option<&'static [&'static str]>,
    pub passes: &'static [DomainPassSpec],
    pub emitters: &'static [DomainEmitterSpec],
}

/// Extracts the canonical short domain key from a [`DomainTable`]'s location
/// (e.g., `"crates/hi-domains/src/domains/ml_agents.rs::ppl"` -> `"ppl"`).
pub fn table_short_key(table: &DomainTable) -> &str {
    table
        .location
        .rsplit_once("::")
        .map(|(_, k)| k)
        .or_else(|| table.location.rsplit_once('/').map(|(_, k)| k))
        .unwrap_or(table.location)
}

/// Helper to enforce that a `--emit` artifact has exactly one program to emit.
pub fn require_single(emit: &str, what: &str, n: usize) -> Result<(), DomainError> {
    if n != 1 {
        return Err(DomainError::Message(format!(
            "--emit {emit} needs exactly one {what}, the module has {n}"
        )));
    }
    Ok(())
}

/// Converts a `serde_json::Value` into a canonical [`CborValue`].
pub fn json_to_cbor(v: &serde_json::Value) -> CborValue {
    match v {
        serde_json::Value::Null => CborValue::Null,
        serde_json::Value::Bool(b) => CborValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                CborValue::Uint(u)
            } else if let Some(i) = n.as_i64() {
                if i >= 0 {
                    CborValue::Uint(i as u64)
                } else {
                    CborValue::NegInt(i)
                }
            } else if let Some(f) = n.as_f64() {
                CborValue::Float(f)
            } else {
                CborValue::Null
            }
        }
        serde_json::Value::String(s) => CborValue::Text(s.clone()),
        serde_json::Value::Array(arr) => CborValue::Array(arr.iter().map(json_to_cbor).collect()),
        serde_json::Value::Object(map) => CborValue::Map(
            map.iter()
                .map(|(k, v)| (CborValue::Text(k.clone()), json_to_cbor(v)))
                .collect(),
        ),
    }
}

/// Encodes a [`CborValue`] to strict RFC 8949 §4.2.1 canonical CBOR bytes.
pub fn encode_cbor(v: &CborValue) -> Vec<u8> {
    let mut enc = hi_hash::CborEncoder::new();
    enc.value(v);
    enc.into_vec()
}

/// Builds a [`CborValue::Map`] from `(key, value)` pairs.
pub fn cbor_map(entries: impl IntoIterator<Item = (&'static str, CborValue)>) -> CborValue {
    CborValue::Map(
        entries
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_string()), v))
            .collect(),
    )
}
