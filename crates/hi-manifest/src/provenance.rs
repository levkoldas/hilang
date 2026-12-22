//! In-toto v1 / SLSA v1.1 build provenance validation.

use std::collections::BTreeMap;

use hi_hash::Hash;
use serde::{Deserialize, Serialize};

use crate::error::ManifestError;

/// In-toto v1 statement type URI.
pub const STATEMENT_TYPE: &str = "https://in-toto.io/Statement/v1";
/// SLSA v1.1 provenance predicate type URI.
pub const PREDICATE_TYPE: &str = "https://slsa.dev/provenance/v1";
/// HILANG `hibuild` SLSA build type URI.
pub const BUILD_TYPE: &str = "https://hilang.dev/hibuild/v1";
/// Content digest algorithm key used for HILANG BLAKE2b-256 digests.
pub const DIGEST_ALGORITHM: &str = "blake2b256";

/// In-toto v1 statement carrying SLSA v1.1 build provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    #[serde(rename = "_type")]
    pub statement_type: String,
    #[serde(default)]
    pub subject: Vec<ResourceDescriptor>,
    #[serde(rename = "predicateType")]
    pub predicate_type: String,
    pub predicate: SlsaPredicate,
}

/// SLSA v1.1 provenance predicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlsaPredicate {
    #[serde(rename = "buildDefinition")]
    pub build_definition: BuildDefinition,
    #[serde(rename = "runDetails")]
    pub run_details: RunDetails,
}

/// Resource descriptor naming an artifact by digest or inline content.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ResourceDescriptor {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub digest: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Value>,
}

/// SLSA `buildDefinition` describing the build action and its resolved dependencies.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BuildDefinition {
    #[serde(rename = "buildType")]
    pub build_type: String,
    #[serde(rename = "externalParameters", default)]
    pub external_parameters: serde_json::Map<String, serde_json::Value>,
    #[serde(rename = "internalParameters", default)]
    pub internal_parameters: serde_json::Map<String, serde_json::Value>,
    #[serde(rename = "resolvedDependencies", default)]
    pub resolved_dependencies: Vec<ResourceDescriptor>,
}

/// SLSA `runDetails` identifying the builder and build metadata.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RunDetails {
    #[serde(default)]
    pub builder: Builder,
    #[serde(default)]
    pub metadata: BuildMetadata,
    #[serde(default)]
    pub byproducts: Vec<ResourceDescriptor>,
}

/// SLSA `builder` identity.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Builder {
    #[serde(default)]
    pub id: String,
}

/// SLSA `metadata` record.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct BuildMetadata {
    #[serde(rename = "invocationId", default)]
    pub invocation_id: String,
}

/// Validates a SLSA v1.1 statement's required envelope and build-type fields.
pub fn check_statement(st: &Statement) -> Result<(), ManifestError> {
    if st.statement_type != STATEMENT_TYPE {
        return Err(ManifestError::Provenance(format!(
            "statement type {:?}, want {STATEMENT_TYPE}",
            st.statement_type
        )));
    }
    if st.predicate_type != PREDICATE_TYPE {
        return Err(ManifestError::Provenance(format!(
            "predicate type {:?}, want {PREDICATE_TYPE}",
            st.predicate_type
        )));
    }
    if st.predicate.build_definition.build_type != BUILD_TYPE {
        return Err(ManifestError::Provenance(format!(
            "build type {:?}, want {BUILD_TYPE}",
            st.predicate.build_definition.build_type
        )));
    }
    if st.predicate.run_details.builder.id.is_empty() {
        return Err(ManifestError::Provenance(
            "provenance names no builder".into(),
        ));
    }
    Ok(())
}

/// Parses and validates an embedded JSON SLSA v1.1 provenance statement,
/// verifying:
/// 1. Valid in-toto v1 / SLSA v1.1 `hibuild` schema via [`check_statement`].
/// 2. `subject` is empty (the containing artifact itself is the subject).
/// 3. `resolvedDependencies` contains an entry whose `blake2b256` digest matches
///    `expected_source`.
pub fn verify_embedded_provenance(
    raw_json: &[u8],
    expected_source: Hash,
) -> Result<Statement, ManifestError> {
    let st: Statement = serde_json::from_slice(raw_json)
        .map_err(|e| ManifestError::Provenance(format!("invalid JSON provenance: {e}")))?;
    check_statement(&st)?;
    if !st.subject.is_empty() {
        return Err(ManifestError::Provenance(
            "embedded provenance names subjects; its subject is the artifact itself".into(),
        ));
    }
    let expected_hex = expected_source.to_hex();
    let has_source = st
        .predicate
        .build_definition
        .resolved_dependencies
        .iter()
        .any(|dep| {
            dep.digest
                .get(DIGEST_ALGORITHM)
                .is_some_and(|hex| hex == &expected_hex)
        });
    if !has_source {
        return Err(ManifestError::Provenance(
            "provenance does not list the compiled source among its resolvedDependencies".into(),
        ));
    }
    Ok(st)
}
