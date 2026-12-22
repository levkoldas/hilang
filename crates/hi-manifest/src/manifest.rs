//! Artifact manifest schema, pass chain entries, streaming BLAKE2b-256 chain
//! digest, pipeline translation-validation certificate construction, and strict
//! RFC 8949 §4.2.1 canonical CBOR encoding/decoding.

use std::collections::BTreeMap;

use hi_cert::{Certificate, Claim, ReflCert};
use hi_hash::cbor::encode_head_into;
use hi_hash::{CborEncoder, CborReader, CborValue, Hash, cbor_key_cmp};

use crate::error::ManifestError;

/// Manifest schema version.
pub const MANIFEST_VERSION: u64 = 1;

/// Canonical manifest CBOR map keys.
pub const KEY_VERSION: &str = "version";
pub const KEY_SOURCE: &str = "source";
pub const KEY_CONFIG: &str = "config";
pub const KEY_SURF: &str = "surf";
pub const KEY_CORE: &str = "core";
pub const KEY_INTERFACE: &str = "interface";
pub const KEY_FINAL: &str = "final";
pub const KEY_TARGET: &str = "target";
pub const KEY_TARGET_CPU: &str = "target_cpu";
pub const KEY_EMIT: &str = "emit";
pub const KEY_OPT: &str = "opt";
pub const KEY_SOLVER: &str = "solver";
pub const KEY_FREESTANDING: &str = "freestanding";
pub const KEY_IMAGE: &str = "image";
pub const KEY_PASS_COUNT: &str = "pass_count";
pub const KEY_PASS_TRANSFORMED: &str = "pass_transformed";
pub const KEY_PASS_CHECKED: &str = "pass_checked";
pub const KEY_PASS_DOMAIN: &str = "pass_domain";
pub const KEY_PASS_DECLINED: &str = "pass_declined";
pub const KEY_PASS_UNVERIFIED: &str = "pass_unverified";
pub const KEY_PASS_ORDER: &str = "pass_order";
pub const KEY_CERTIFICATE_CHAIN: &str = "certificate_chain";
pub const KEY_CERTIFICATES: &str = "certificates";
pub const KEY_PASS_DIAGNOSTICS: &str = "pass_diagnostics";
pub const KEY_DOMAIN_REPORTS: &str = "domain_reports";
pub const KEY_TRANSLATION_VALIDATION: &str = "translation_validation";
pub const KEY_VALIDATION: &str = "validation";
pub const KEY_OBLIGATIONS: &str = "obligations";
pub const KEY_PROOFS_ERASED: &str = "proofs_erased";
pub const KEY_STRATEGY: &str = "strategy";
pub const KEY_STRATEGY_CERTIFICATE: &str = "strategy_certificate";
pub const KEY_BACKEND: &str = "backend";
pub const KEY_MACHINE_VALIDATION: &str = "machine_validation";
pub const KEY_GRADES: &str = "grades";
pub const KEY_PROVENANCE: &str = "provenance";
pub const KEY_BACKEND_REPORT: &str = "backend_report";
pub const KEY_SBOM: &str = "sbom";

/// Typed Software Bill of Materials (SBOM) reference embedded in a HILANG
/// artifact manifest (e.g. CycloneDX 1.6 or SPDX 2.3).
///
/// Serialized in strict RFC 8949 §4.2.1 canonical CBOR under [`KEY_SBOM`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SbomRef {
    /// SBOM format identifier (e.g. `"cyclonedx"` or `"spdx"`).
    pub format: String,
    /// Specification version (e.g. `"1.6"` or `"2.3"`).
    pub spec_version: String,
    /// Optional media type (e.g. `"application/vnd.cyclonedx+json"`).
    pub media_type: String,
    /// BLAKE2b-256 content digest of the canonical SBOM document.
    pub digest: Hash,
    /// Optional embedded SBOM document bytes (must hash to `digest` when present).
    pub document: Option<Vec<u8>>,
}

impl SbomRef {
    /// Validates structural invariants and document digest integrity.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.format.is_empty() {
            return Err(ManifestError::Schema("sbom.format must not be empty".into()));
        }
        if self.spec_version.is_empty() {
            return Err(ManifestError::Schema(
                "sbom.spec_version must not be empty".into(),
            ));
        }
        if self.digest.is_zero() {
            return Err(ManifestError::Schema("sbom.digest must not be zero".into()));
        }
        if let Some(doc) = &self.document {
            let actual = Hash::bytes(doc);
            if actual != self.digest {
                return Err(ManifestError::Schema(format!(
                    "sbom.document digest {actual} does not match sbom.digest {}",
                    self.digest
                )));
            }
        }
        Ok(())
    }

    /// Converts this `SbomRef` into a canonical RFC 8949 §4.2.1 [`CborValue::Map`].
    #[must_use]
    pub fn to_cbor_value(&self) -> CborValue {
        let mut entries: Vec<(&str, CborValue)> = Vec::with_capacity(5);
        entries.push(("digest", hash_to_cbor(self.digest)));
        entries.push(("format", CborValue::Text(self.format.clone())));
        if !self.media_type.is_empty() {
            entries.push(("media_type", CborValue::Text(self.media_type.clone())));
        }
        if let Some(doc) = &self.document {
            entries.push(("document", CborValue::Bytes(doc.clone())));
        }
        entries.push(("spec_version", CborValue::Text(self.spec_version.clone())));
        entries.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
        CborValue::Map(
            entries
                .into_iter()
                .map(|(k, v)| (CborValue::Text(k.to_owned()), v))
                .collect(),
        )
    }

    /// Decodes and validates a typed `SbomRef` from a canonical [`CborValue::Map`].
    pub fn from_cbor_value(val: &CborValue) -> Result<Self, ManifestError> {
        let CborValue::Map(pairs) = val else {
            return Err(ManifestError::Schema("sbom must be a CBOR map".into()));
        };
        let mut map: BTreeMap<String, CborValue> = BTreeMap::new();
        for (k, v) in pairs {
            let CborValue::Text(ks) = k else {
                return Err(ManifestError::Schema(
                    "sbom map contains non-text key".into(),
                ));
            };
            if map.insert(ks.clone(), v.clone()).is_some() {
                return Err(ManifestError::Schema(format!(
                    "duplicate sbom key {ks:?}"
                )));
            }
        }
        let format = take_required_text(&mut map, "format")?;
        let spec_version = take_required_text(&mut map, "spec_version")?;
        let digest = take_required_hash(&mut map, "digest")?;
        let media_type = take_optional_text(&mut map, "media_type")?.unwrap_or_default();
        let document = take_optional_bytes(&mut map, "document")?;
        if let Some(unknown) = map.keys().next() {
            return Err(ManifestError::Schema(format!(
                "sbom contains unknown field {unknown:?}"
            )));
        }
        let sbom = Self {
            format,
            spec_version,
            media_type,
            digest,
            document,
        };
        sbom.validate()?;
        Ok(sbom)
    }
}

/// Pass certificate solver prefix and checker identifier (matches §4.3 pass contract).
pub const PASS_CERT_SOLVER_PREFIX: &str = "hilang-pass-relation";
pub const PASS_CERT_CHECKER: &str = "hilang-pass-checker-v2";

/// Record of one pass in a compilation's certificate chain.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Entry {
    pub pass: String,
    pub status: String,
    pub reason: String,
    pub relation: String,
    pub before: Hash,
    pub after: Hash,
    pub artifact: Hash,
    pub hash: Hash,
    pub certificate: Certificate,
}

impl Entry {
    /// Returns `true` when this entry carries a checked relation certificate.
    #[inline]
    #[must_use]
    pub fn is_certified(&self) -> bool {
        !self.relation.is_empty()
    }

    /// Constructs a declined (uncertified) pass entry with its canonical default
    /// certificate digest populated.
    #[must_use]
    pub fn declined(
        pass: impl Into<String>,
        reason: impl Into<String>,
        before: Hash,
        after: Hash,
    ) -> Self {
        let cert = Certificate::default();
        let hash = cert.hash();
        Self {
            pass: pass.into(),
            status: "declined".into(),
            reason: reason.into(),
            relation: String::new(),
            before,
            after,
            artifact: Hash::ZERO,
            hash,
            certificate: cert,
        }
    }

    /// Constructs an unverified (uncertified) backend pass entry.
    #[must_use]
    pub fn unverified(
        pass: impl Into<String>,
        reason: impl Into<String>,
        before: Hash,
        after: Hash,
    ) -> Self {
        let cert = Certificate::default();
        let hash = cert.hash();
        Self {
            pass: pass.into(),
            status: "unverified".into(),
            reason: reason.into(),
            relation: String::new(),
            before,
            after,
            artifact: Hash::ZERO,
            hash,
            certificate: cert,
        }
    }

    /// Constructs a certified pass entry with a freshly issued pass certificate.
    #[must_use]
    pub fn certified(
        pass: impl Into<String>,
        status: impl Into<String>,
        relation: impl Into<String>,
        before: Hash,
        after: Hash,
        artifact: Hash,
    ) -> Self {
        let pass = pass.into();
        let relation = relation.into();
        let certificate = certify_pass_addresses(&pass, &relation, before, after, artifact);
        let hash = certificate.hash();
        Self {
            pass,
            status: status.into(),
            reason: String::new(),
            relation,
            before,
            after,
            artifact,
            hash,
            certificate,
        }
    }

    /// Verifies that `self.hash` addresses `self.certificate` and that
    /// `self.certificate` binds `(pass, relation, before, after, artifact)`.
    pub fn check_certificate(&self) -> Result<(), ManifestError> {
        if self.hash != self.certificate.hash() {
            return Err(ManifestError::CertificateDigestMismatch {
                pass: self.pass.clone(),
            });
        }
        check_pass_addresses(
            &self.pass,
            &self.relation,
            self.before,
            self.after,
            self.artifact,
            &self.certificate,
        )
    }

    /// Writes `Entry` as a strict RFC 8949 §4.2.1 canonical CBOR 9-field map:
    /// `"Hash"` (4), `"Pass"` (4), `"After"` (5), `"Before"` (6), `"Reason"` (6),
    /// `"Status"` (6), `"Artifact"` (8), `"Relation"` (8), `"Certificate"` (11).
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        enc.map(9);
        enc.text("Hash");
        enc.hash(&self.hash);
        enc.text("Pass");
        enc.text(&self.pass);
        enc.text("After");
        enc.hash(&self.after);
        enc.text("Before");
        enc.hash(&self.before);
        enc.text("Reason");
        enc.text(&self.reason);
        enc.text("Status");
        enc.text(&self.status);
        enc.text("Artifact");
        enc.hash(&self.artifact);
        enc.text("Relation");
        enc.text(&self.relation);
        enc.text("Certificate");
        self.certificate.write_cbor(enc);
    }

    /// Decodes a canonical CBOR `Entry` from `r`.
    pub fn decode_cbor_reader(r: &mut CborReader<'_>) -> Result<Self, ManifestError> {
        let len = r.read_map_len()?;
        if len != 9 {
            return Err(ManifestError::Schema(format!(
                "Entry: expected 9 fields, got {len}"
            )));
        }

        expect_key(r, "Entry", "Hash")?;
        let hash = r.read_hash()?;

        expect_key(r, "Entry", "Pass")?;
        let pass = r.read_text()?.to_owned();

        expect_key(r, "Entry", "After")?;
        let after = r.read_hash()?;

        expect_key(r, "Entry", "Before")?;
        let before = r.read_hash()?;

        expect_key(r, "Entry", "Reason")?;
        let reason = r.read_text()?.to_owned();

        expect_key(r, "Entry", "Status")?;
        let status = r.read_text()?.to_owned();

        expect_key(r, "Entry", "Artifact")?;
        let artifact = r.read_hash()?;

        expect_key(r, "Entry", "Relation")?;
        let relation = r.read_text()?.to_owned();

        expect_key(r, "Entry", "Certificate")?;
        let certificate = Certificate::decode_cbor_reader(r)?;

        Ok(Self {
            pass,
            status,
            reason,
            relation,
            before,
            after,
            artifact,
            hash,
            certificate,
        })
    }
}

/// Canonical CBOR pass proof record binding `(pass, after, before, artifact, relation)`.
#[must_use]
pub fn pass_proof_record(
    pass: &str,
    relation: &str,
    before: Hash,
    after: Hash,
    artifact: Hash,
) -> Vec<u8> {
    // RFC 8949 §4.2.1 canonical key order:
    // "pass" (4), "after" (5), "before" (6), "artifact" (8), "relation" (8)
    let mut enc = CborEncoder::with_capacity(160 + pass.len() + relation.len());
    enc.map(5);
    enc.text("pass");
    enc.text(pass);
    enc.text("after");
    enc.hash(&after);
    enc.text("before");
    enc.hash(&before);
    enc.text("artifact");
    enc.hash(&artifact);
    enc.text("relation");
    enc.text(relation);
    enc.into_vec()
}

/// Issues a pass certificate binding `(pass, relation, before, after, artifact)`.
#[must_use]
pub fn certify_pass_addresses(
    pass: &str,
    relation: &str,
    before: Hash,
    after: Hash,
    artifact: Hash,
) -> Certificate {
    let proof = pass_proof_record(pass, relation, before, after, artifact);
    let goal = Hash::bytes(&proof);
    Certificate {
        version: 1,
        source: before,
        goal,
        solver: format!("{PASS_CERT_SOLVER_PREFIX}/{relation}"),
        proof,
        checker: PASS_CERT_CHECKER.to_owned(),
        env_digest: Hash::bytes(PASS_CERT_CHECKER.as_bytes()),
    }
}

/// Verifies that `cert` is the pass certificate for `(pass, relation, before, after, artifact)`.
pub fn check_pass_addresses(
    pass: &str,
    relation: &str,
    before: Hash,
    after: Hash,
    artifact: Hash,
    cert: &Certificate,
) -> Result<(), ManifestError> {
    let proof = pass_proof_record(pass, relation, before, after, artifact);
    let goal = Hash::bytes(&proof);
    cert.verify(goal)?;
    let expected_solver = format!("{PASS_CERT_SOLVER_PREFIX}/{relation}");
    if cert.proof != proof
        || cert.source != before
        || cert.solver != expected_solver
        || cert.checker != PASS_CERT_CHECKER
    {
        return Err(ManifestError::Verification(format!(
            "pass {pass}: certificate does not bind this pass result"
        )));
    }
    Ok(())
}

/// Computes the BLAKE2b-256 content address of a certificate chain by streaming
/// each entry's canonical CBOR encoding directly into BLAKE2b-256 while verifying
/// that every entry's `hash` matches `entry.certificate.hash()`.
pub fn chain_digest(entries: &[Entry]) -> Result<Hash, ManifestError> {
    let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
    let mut head = [0u8; 9];
    let head_len = encode_head_into(&mut head, 4, entries.len() as u64);
    state.update(&head[..head_len]);

    let mut enc = CborEncoder::with_capacity(512);
    for entry in entries {
        if entry.hash != entry.certificate.hash() {
            return Err(ManifestError::CertificateDigestMismatch {
                pass: entry.pass.clone(),
            });
        }
        enc.clear();
        entry.write_cbor(&mut enc);
        state.update(enc.as_slice());
    }

    let digest = state.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_bytes());
    Ok(Hash(out))
}

/// Constructs the unsealed pipeline translation-validation [`ReflCert`]:
/// one claim per certified entry, bound to `source` and `chain`.
#[must_use]
pub fn pipeline_certificate(
    source: Hash,
    start: Hash,
    end: Hash,
    chain: Hash,
    entries: &[Entry],
) -> ReflCert {
    let mut claims = Vec::new();
    let mut solver_certificates = Vec::new();
    for entry in entries {
        if !entry.is_certified() {
            continue;
        }
        claims.push(Claim {
            relation: entry.relation.clone(),
            before: entry.before,
            after: entry.after,
            solver: entry.hash,
            proof: Hash::ZERO,
        });
        solver_certificates.push(entry.hash);
    }

    // Precondition = hash(canonical CBOR of {"chain": chain, "source": source})
    // RFC 8949 §4.2.1 order: "chain" (5) before "source" (6).
    let precondition = Hash::from_cbor(|e| {
        e.map(2);
        e.text("chain");
        e.hash(&chain);
        e.text("source");
        e.hash(&source);
    });

    ReflCert {
        version: 1,
        function: source,
        pass: "pipeline".to_owned(),
        before_ir: start,
        after_ir: end,
        precondition,
        claims,
        solver_certificates,
    }
}

/// Decoded HILANG artifact manifest carrying all standard compiler metadata,
/// cryptographic bindings, packed FastCDC+zstd validation evidence, and
/// extensible CBOR map entries.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub version: u64,
    pub source: Hash,
    pub config: Hash,
    pub surf: Hash,
    pub core: Hash,
    pub interface: Hash,
    pub final_hash: Hash,
    pub target: String,
    pub target_cpu: String,
    pub emit: String,
    pub opt: u64,
    pub solver: String,
    pub freestanding: bool,
    pub image: bool,
    pub pass_count: u64,
    pub pass_transformed: u64,
    pub pass_checked: u64,
    pub pass_domain: u64,
    pub pass_declined: u64,
    pub pass_unverified: u64,
    pub pass_order: Hash,
    pub certificate_chain: Hash,
    pub certificates: Vec<Hash>,
    pub pass_diagnostics: Vec<CborValue>,
    pub domain_reports: BTreeMap<String, CborValue>,
    pub translation_validation: Hash,
    /// Packed FastCDC + zstd `Validation` evidence bytes (canonical CBOR of `PackedValidation`).
    pub validation: Vec<u8>,
    pub obligations: u64,
    pub proofs_erased: u64,
    pub strategy: String,
    pub strategy_certificate: Hash,
    pub backend: String,
    pub machine_validation: Option<String>,
    pub grades: BTreeMap<String, CborValue>,
    /// Embedded JSON in-toto / SLSA v1.1 provenance statement bytes.
    pub provenance: Option<Vec<u8>>,
    pub backend_report: Option<BTreeMap<String, CborValue>>,
    /// Any additional extensible CBOR map fields beyond the typed schema.
    pub extra: BTreeMap<String, CborValue>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self {
            version: MANIFEST_VERSION,
            source: Hash::ZERO,
            config: Hash::ZERO,
            surf: Hash::ZERO,
            core: Hash::ZERO,
            interface: Hash::ZERO,
            final_hash: Hash::ZERO,
            target: String::new(),
            target_cpu: String::new(),
            emit: String::new(),
            opt: 0,
            solver: String::new(),
            freestanding: false,
            image: false,
            pass_count: 0,
            pass_transformed: 0,
            pass_checked: 0,
            pass_domain: 0,
            pass_declined: 0,
            pass_unverified: 0,
            pass_order: Hash::ZERO,
            certificate_chain: Hash::ZERO,
            certificates: Vec::new(),
            pass_diagnostics: Vec::new(),
            domain_reports: BTreeMap::new(),
            translation_validation: Hash::ZERO,
            validation: Vec::new(),
            obligations: 0,
            proofs_erased: 0,
            strategy: String::new(),
            strategy_certificate: Hash::ZERO,
            backend: String::new(),
            machine_validation: None,
            grades: BTreeMap::new(),
            provenance: None,
            backend_report: None,
            extra: BTreeMap::new(),
        }
    }
}

impl Manifest {
    /// Looks up any manifest field (typed or extensible) as a [`CborValue`].
    #[must_use]
    pub fn get_field(&self, key: &str) -> Option<CborValue> {
        match key {
            KEY_VERSION => Some(CborValue::Uint(self.version)),
            KEY_SOURCE => Some(hash_to_cbor(self.source)),
            KEY_CONFIG => Some(hash_to_cbor(self.config)),
            KEY_SURF => Some(hash_to_cbor(self.surf)),
            KEY_CORE => Some(hash_to_cbor(self.core)),
            KEY_INTERFACE => Some(hash_to_cbor(self.interface)),
            KEY_FINAL => Some(hash_to_cbor(self.final_hash)),
            KEY_TARGET => Some(CborValue::Text(self.target.clone())),
            KEY_TARGET_CPU => Some(CborValue::Text(self.target_cpu.clone())),
            KEY_EMIT => Some(CborValue::Text(self.emit.clone())),
            KEY_OPT => Some(CborValue::Uint(self.opt)),
            KEY_SOLVER => Some(CborValue::Text(self.solver.clone())),
            KEY_FREESTANDING => Some(CborValue::Bool(self.freestanding)),
            KEY_IMAGE => Some(CborValue::Bool(self.image)),
            KEY_PASS_COUNT => Some(CborValue::Uint(self.pass_count)),
            KEY_PASS_TRANSFORMED => Some(CborValue::Uint(self.pass_transformed)),
            KEY_PASS_CHECKED => Some(CborValue::Uint(self.pass_checked)),
            KEY_PASS_DOMAIN => Some(CborValue::Uint(self.pass_domain)),
            KEY_PASS_DECLINED => Some(CborValue::Uint(self.pass_declined)),
            KEY_PASS_UNVERIFIED => Some(CborValue::Uint(self.pass_unverified)),
            KEY_PASS_ORDER => Some(hash_to_cbor(self.pass_order)),
            KEY_CERTIFICATE_CHAIN => Some(hash_to_cbor(self.certificate_chain)),
            KEY_CERTIFICATES => Some(CborValue::Array(
                self.certificates.iter().copied().map(hash_to_cbor).collect(),
            )),
            KEY_PASS_DIAGNOSTICS => Some(CborValue::Array(self.pass_diagnostics.clone())),
            KEY_DOMAIN_REPORTS => Some(btree_to_cbor_map(&self.domain_reports)),
            KEY_TRANSLATION_VALIDATION => Some(hash_to_cbor(self.translation_validation)),
            KEY_VALIDATION => Some(CborValue::Bytes(self.validation.clone())),
            KEY_OBLIGATIONS => Some(CborValue::Uint(self.obligations)),
            KEY_PROOFS_ERASED => Some(CborValue::Uint(self.proofs_erased)),
            KEY_STRATEGY => Some(CborValue::Text(self.strategy.clone())),
            KEY_STRATEGY_CERTIFICATE => Some(hash_to_cbor(self.strategy_certificate)),
            KEY_BACKEND => Some(CborValue::Text(self.backend.clone())),
            KEY_MACHINE_VALIDATION => self
                .machine_validation
                .as_ref()
                .map(|s| CborValue::Text(s.clone())),
            KEY_GRADES => Some(btree_to_cbor_map(&self.grades)),
            KEY_PROVENANCE => self.provenance.as_ref().map(|b| CborValue::Bytes(b.clone())),
            KEY_BACKEND_REPORT => self.backend_report.as_ref().map(btree_to_cbor_map),
            other => self.extra.get(other).cloned(),
        }
    }

    /// Converts the manifest into a canonical [`CborValue::Map`] with keys sorted
    /// per RFC 8949 §4.2.1.
    #[must_use]
    pub fn to_cbor_value(&self) -> CborValue {
        let mut entries: Vec<(&str, CborValue)> = Vec::with_capacity(40 + self.extra.len());
        entries.push((KEY_VERSION, CborValue::Uint(self.version)));
        entries.push((KEY_SOURCE, hash_to_cbor(self.source)));
        entries.push((KEY_CONFIG, hash_to_cbor(self.config)));
        entries.push((KEY_SURF, hash_to_cbor(self.surf)));
        entries.push((KEY_CORE, hash_to_cbor(self.core)));
        entries.push((KEY_INTERFACE, hash_to_cbor(self.interface)));
        entries.push((KEY_FINAL, hash_to_cbor(self.final_hash)));
        entries.push((KEY_TARGET, CborValue::Text(self.target.clone())));
        entries.push((KEY_TARGET_CPU, CborValue::Text(self.target_cpu.clone())));
        entries.push((KEY_EMIT, CborValue::Text(self.emit.clone())));
        entries.push((KEY_OPT, CborValue::Uint(self.opt)));
        entries.push((KEY_SOLVER, CborValue::Text(self.solver.clone())));
        entries.push((KEY_FREESTANDING, CborValue::Bool(self.freestanding)));
        entries.push((KEY_IMAGE, CborValue::Bool(self.image)));
        entries.push((KEY_PASS_COUNT, CborValue::Uint(self.pass_count)));
        entries.push((KEY_PASS_TRANSFORMED, CborValue::Uint(self.pass_transformed)));
        entries.push((KEY_PASS_CHECKED, CborValue::Uint(self.pass_checked)));
        entries.push((KEY_PASS_DOMAIN, CborValue::Uint(self.pass_domain)));
        entries.push((KEY_PASS_DECLINED, CborValue::Uint(self.pass_declined)));
        entries.push((KEY_PASS_UNVERIFIED, CborValue::Uint(self.pass_unverified)));
        entries.push((KEY_PASS_ORDER, hash_to_cbor(self.pass_order)));
        entries.push((KEY_CERTIFICATE_CHAIN, hash_to_cbor(self.certificate_chain)));
        entries.push((
            KEY_CERTIFICATES,
            CborValue::Array(self.certificates.iter().copied().map(hash_to_cbor).collect()),
        ));
        entries.push((
            KEY_PASS_DIAGNOSTICS,
            CborValue::Array(self.pass_diagnostics.clone()),
        ));
        entries.push((KEY_DOMAIN_REPORTS, btree_to_cbor_map(&self.domain_reports)));
        entries.push((
            KEY_TRANSLATION_VALIDATION,
            hash_to_cbor(self.translation_validation),
        ));
        entries.push((KEY_VALIDATION, CborValue::Bytes(self.validation.clone())));
        entries.push((KEY_OBLIGATIONS, CborValue::Uint(self.obligations)));
        entries.push((KEY_PROOFS_ERASED, CborValue::Uint(self.proofs_erased)));
        entries.push((KEY_STRATEGY, CborValue::Text(self.strategy.clone())));
        entries.push((
            KEY_STRATEGY_CERTIFICATE,
            hash_to_cbor(self.strategy_certificate),
        ));
        entries.push((KEY_BACKEND, CborValue::Text(self.backend.clone())));
        if let Some(mv) = &self.machine_validation {
            entries.push((KEY_MACHINE_VALIDATION, CborValue::Text(mv.clone())));
        }
        entries.push((KEY_GRADES, btree_to_cbor_map(&self.grades)));
        if let Some(prov) = &self.provenance {
            entries.push((KEY_PROVENANCE, CborValue::Bytes(prov.clone())));
        }
        if let Some(br) = &self.backend_report {
            entries.push((KEY_BACKEND_REPORT, btree_to_cbor_map(br)));
        }
        for (k, v) in &self.extra {
            if !is_known_manifest_key(k) {
                entries.push((k.as_str(), v.clone()));
            }
        }
        entries.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
        CborValue::Map(
            entries
                .into_iter()
                .map(|(k, v)| (CborValue::Text(k.to_owned()), v))
                .collect(),
        )
    }

    /// Reads `changes_refused` (or Go's `ChangesRefused`) from `backend_report`, if present.
    #[must_use]
    pub fn changes_refused(&self) -> u64 {
        let Some(report) = &self.backend_report else {
            return 0;
        };
        for key in ["changes_refused", "ChangesRefused"] {
            if let Some(val) = report.get(key) {
                match val {
                    CborValue::Uint(n) => return *n,
                    CborValue::NegInt(n) if *n > 0 => return *n as u64,
                    _ => {}
                }
            }
        }
        0
    }

    /// Decodes the optional typed SBOM reference (`KEY_SBOM`), if present.
    pub fn sbom(&self) -> Result<Option<SbomRef>, ManifestError> {
        match self.extra.get(KEY_SBOM) {
            None | Some(CborValue::Null) => Ok(None),
            Some(val) => SbomRef::from_cbor_value(val).map(Some),
        }
    }

    /// Sets or clears the optional typed SBOM reference (`KEY_SBOM`) in
    /// canonical CBOR form.
    pub fn set_sbom(&mut self, sbom: Option<SbomRef>) {
        match sbom {
            Some(s) => {
                self.extra.insert(KEY_SBOM.to_owned(), s.to_cbor_value());
            }
            None => {
                self.extra.remove(KEY_SBOM);
            }
        }
    }

    /// Builder helper attaching a typed [`SbomRef`] to this manifest.
    #[must_use]
    pub fn with_sbom(mut self, sbom: SbomRef) -> Self {
        self.set_sbom(Some(sbom));
        self
    }
}

/// Encodes `manifest` as strict RFC 8949 §4.2.1 canonical CBOR bytes.
#[must_use]
pub fn encode_manifest(manifest: &Manifest) -> Vec<u8> {
    let val = manifest.to_cbor_value();
    let mut enc = CborEncoder::with_capacity(512 + manifest.validation.len());
    enc.value(&val);
    enc.into_vec()
}

/// Decodes a strict RFC 8949 §4.2.1 canonical CBOR manifest, enforcing schema
/// types, required core keys, and `version == MANIFEST_VERSION`.
pub fn decode_manifest(raw: &[u8]) -> Result<Manifest, ManifestError> {
    let val = CborValue::decode_canonical(raw)?;
    let CborValue::Map(pairs) = val else {
        return Err(ManifestError::Schema("manifest root is not a CBOR map".into()));
    };

    let mut map: BTreeMap<String, CborValue> = BTreeMap::new();
    for (k, v) in pairs {
        let CborValue::Text(ks) = k else {
            return Err(ManifestError::Schema("manifest map contains non-text key".into()));
        };
        if map.insert(ks.clone(), v).is_some() {
            return Err(ManifestError::Schema(format!(
                "duplicate manifest key {ks:?}"
            )));
        }
    }

    let version = take_required_uint(&mut map, KEY_VERSION)?;
    if version != MANIFEST_VERSION {
        return Err(ManifestError::UnsupportedVersion(version));
    }

    let source = take_required_hash(&mut map, KEY_SOURCE)?;
    let core = take_required_hash(&mut map, KEY_CORE)?;
    let final_hash = take_required_hash(&mut map, KEY_FINAL)?;
    let target = take_required_text(&mut map, KEY_TARGET)?;
    let certificate_chain = take_required_hash(&mut map, KEY_CERTIFICATE_CHAIN)?;
    let translation_validation = take_required_hash(&mut map, KEY_TRANSLATION_VALIDATION)?;

    // Accept either canonical CBOR byte string (Rust `pack_validation` form)
    // or inline canonical CBOR map (`PackedValidation` map form).
    let validation = match map.remove(KEY_VALIDATION) {
        Some(CborValue::Bytes(b)) => b,
        Some(v @ CborValue::Map(_)) => v.encode_canonical(),
        Some(_) => {
            return Err(ManifestError::Schema(format!(
                "{KEY_VALIDATION} must be a byte string or PackedValidation map"
            )));
        }
        None => {
            return Err(ManifestError::Schema(format!(
                "missing required field {KEY_VALIDATION}"
            )));
        }
    };

    let config = take_optional_hash(&mut map, KEY_CONFIG)?.unwrap_or(Hash::ZERO);
    let surf = take_optional_hash(&mut map, KEY_SURF)?.unwrap_or(Hash::ZERO);
    let interface = take_optional_hash(&mut map, KEY_INTERFACE)?.unwrap_or(Hash::ZERO);
    let target_cpu = take_optional_text(&mut map, KEY_TARGET_CPU)?.unwrap_or_default();
    let emit = take_optional_text(&mut map, KEY_EMIT)?.unwrap_or_default();
    let opt = take_optional_uint(&mut map, KEY_OPT)?.unwrap_or(0);
    let solver = take_optional_text(&mut map, KEY_SOLVER)?.unwrap_or_default();
    let freestanding = take_optional_bool(&mut map, KEY_FREESTANDING)?.unwrap_or(false);
    let image = take_optional_bool(&mut map, KEY_IMAGE)?.unwrap_or(false);
    let pass_count = take_optional_uint(&mut map, KEY_PASS_COUNT)?.unwrap_or(0);
    let pass_transformed = take_optional_uint(&mut map, KEY_PASS_TRANSFORMED)?.unwrap_or(0);
    let pass_checked = take_optional_uint(&mut map, KEY_PASS_CHECKED)?.unwrap_or(0);
    let pass_domain = take_optional_uint(&mut map, KEY_PASS_DOMAIN)?.unwrap_or(0);
    let pass_declined = take_optional_uint(&mut map, KEY_PASS_DECLINED)?.unwrap_or(0);
    let pass_unverified = take_optional_uint(&mut map, KEY_PASS_UNVERIFIED)?.unwrap_or(0);
    let pass_order = take_optional_hash(&mut map, KEY_PASS_ORDER)?.unwrap_or(Hash::ZERO);
    let certificates = take_optional_hash_vec(&mut map, KEY_CERTIFICATES)?.unwrap_or_default();
    let pass_diagnostics =
        take_optional_array(&mut map, KEY_PASS_DIAGNOSTICS)?.unwrap_or_default();
    let domain_reports =
        take_optional_string_map(&mut map, KEY_DOMAIN_REPORTS)?.unwrap_or_default();
    let obligations = take_optional_uint(&mut map, KEY_OBLIGATIONS)?.unwrap_or(0);
    let proofs_erased = take_optional_uint(&mut map, KEY_PROOFS_ERASED)?.unwrap_or(0);
    let strategy = take_optional_text(&mut map, KEY_STRATEGY)?.unwrap_or_default();
    let strategy_certificate =
        take_optional_hash(&mut map, KEY_STRATEGY_CERTIFICATE)?.unwrap_or(Hash::ZERO);
    let backend = take_optional_text(&mut map, KEY_BACKEND)?.unwrap_or_default();
    let machine_validation = take_optional_text(&mut map, KEY_MACHINE_VALIDATION)?;
    let grades = take_optional_string_map(&mut map, KEY_GRADES)?.unwrap_or_default();
    let provenance = take_optional_bytes(&mut map, KEY_PROVENANCE)?;
    let backend_report = take_optional_string_map(&mut map, KEY_BACKEND_REPORT)?;

    if let Some(raw_sbom) = map.remove(KEY_SBOM)
        && !matches!(raw_sbom, CborValue::Null)
    {
        let parsed = SbomRef::from_cbor_value(&raw_sbom)?;
        map.insert(KEY_SBOM.to_owned(), parsed.to_cbor_value());
    }

    Ok(Manifest {
        version,
        source,
        config,
        surf,
        core,
        interface,
        final_hash,
        target,
        target_cpu,
        emit,
        opt,
        solver,
        freestanding,
        image,
        pass_count,
        pass_transformed,
        pass_checked,
        pass_domain,
        pass_declined,
        pass_unverified,
        pass_order,
        certificate_chain,
        certificates,
        pass_diagnostics,
        domain_reports,
        translation_validation,
        validation,
        obligations,
        proofs_erased,
        strategy,
        strategy_certificate,
        backend,
        machine_validation,
        grades,
        provenance,
        backend_report,
        extra: map,
    })
}

fn is_known_manifest_key(k: &str) -> bool {
    matches!(
        k,
        KEY_VERSION
            | KEY_SOURCE
            | KEY_CONFIG
            | KEY_SURF
            | KEY_CORE
            | KEY_INTERFACE
            | KEY_FINAL
            | KEY_TARGET
            | KEY_TARGET_CPU
            | KEY_EMIT
            | KEY_OPT
            | KEY_SOLVER
            | KEY_FREESTANDING
            | KEY_IMAGE
            | KEY_PASS_COUNT
            | KEY_PASS_TRANSFORMED
            | KEY_PASS_CHECKED
            | KEY_PASS_DOMAIN
            | KEY_PASS_DECLINED
            | KEY_PASS_UNVERIFIED
            | KEY_PASS_ORDER
            | KEY_CERTIFICATE_CHAIN
            | KEY_CERTIFICATES
            | KEY_PASS_DIAGNOSTICS
            | KEY_DOMAIN_REPORTS
            | KEY_TRANSLATION_VALIDATION
            | KEY_VALIDATION
            | KEY_OBLIGATIONS
            | KEY_PROOFS_ERASED
            | KEY_STRATEGY
            | KEY_STRATEGY_CERTIFICATE
            | KEY_BACKEND
            | KEY_MACHINE_VALIDATION
            | KEY_GRADES
            | KEY_PROVENANCE
            | KEY_BACKEND_REPORT
    )
}

#[inline]
pub(crate) fn expect_key(
    r: &mut CborReader<'_>,
    what: &str,
    expected: &str,
) -> Result<(), ManifestError> {
    let key = r.read_text()?;
    if key != expected {
        return Err(ManifestError::Schema(format!(
            "{what}: expected canonical map key {expected:?}, got {key:?}"
        )));
    }
    Ok(())
}

#[inline]
fn hash_to_cbor(h: Hash) -> CborValue {
    CborValue::Bytes(h.as_bytes().to_vec())
}

fn btree_to_cbor_map(m: &BTreeMap<String, CborValue>) -> CborValue {
    let mut entries: Vec<(&str, CborValue)> =
        m.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    entries.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
    CborValue::Map(
        entries
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_owned()), v))
            .collect(),
    )
}

fn cbor_as_hash(v: CborValue, key: &str) -> Result<Hash, ManifestError> {
    match v {
        CborValue::Bytes(b) if b.len() == 32 => {
            let mut out = [0u8; 32];
            out.copy_from_slice(&b);
            Ok(Hash(out))
        }
        _ => Err(ManifestError::Schema(format!(
            "{key} must be a 32-byte digest"
        ))),
    }
}

fn take_required_uint(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<u64, ManifestError> {
    match map.remove(key) {
        Some(CborValue::Uint(n)) => Ok(n),
        Some(_) => Err(ManifestError::Schema(format!(
            "{key} must be an unsigned integer"
        ))),
        None => Err(ManifestError::Schema(format!(
            "missing required field {key}"
        ))),
    }
}

fn take_optional_uint(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<u64>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Uint(n)) => Ok(Some(n)),
        Some(_) => Err(ManifestError::Schema(format!(
            "{key} must be an unsigned integer"
        ))),
    }
}

fn take_required_text(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<String, ManifestError> {
    match map.remove(key) {
        Some(CborValue::Text(s)) => Ok(s),
        Some(_) => Err(ManifestError::Schema(format!("{key} must be text"))),
        None => Err(ManifestError::Schema(format!(
            "missing required field {key}"
        ))),
    }
}

fn take_optional_text(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<String>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Text(s)) => Ok(Some(s)),
        Some(_) => Err(ManifestError::Schema(format!("{key} must be text"))),
    }
}

fn take_optional_bool(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<bool>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Bool(b)) => Ok(Some(b)),
        Some(_) => Err(ManifestError::Schema(format!("{key} must be a boolean"))),
    }
}

fn take_optional_bytes(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<Vec<u8>>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Bytes(b)) => Ok(Some(b)),
        Some(_) => Err(ManifestError::Schema(format!(
            "{key} must be a byte string"
        ))),
    }
}

fn take_required_hash(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Hash, ManifestError> {
    match map.remove(key) {
        Some(v) => cbor_as_hash(v, key),
        None => Err(ManifestError::Schema(format!(
            "missing required field {key}"
        ))),
    }
}

fn take_optional_hash(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<Hash>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(v) => Ok(Some(cbor_as_hash(v, key)?)),
    }
}

fn take_optional_hash_vec(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<Vec<Hash>>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(cbor_as_hash(item, key)?);
            }
            Ok(Some(out))
        }
        Some(_) => Err(ManifestError::Schema(format!(
            "{key} must be an array of digests"
        ))),
    }
}

fn take_optional_array(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<Vec<CborValue>>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Array(items)) => Ok(Some(items)),
        Some(_) => Err(ManifestError::Schema(format!("{key} must be an array"))),
    }
}

fn take_optional_string_map(
    map: &mut BTreeMap<String, CborValue>,
    key: &str,
) -> Result<Option<BTreeMap<String, CborValue>>, ManifestError> {
    match map.remove(key) {
        None | Some(CborValue::Null) => Ok(None),
        Some(CborValue::Map(entries)) => {
            let mut out = BTreeMap::new();
            for (k, v) in entries {
                let CborValue::Text(ks) = k else {
                    return Err(ManifestError::Schema(format!(
                        "{key} map contains a non-text key"
                    )));
                };
                out.insert(ks, v);
            }
            Ok(Some(out))
        }
        Some(_) => Err(ManifestError::Schema(format!("{key} must be a map"))),
    }
}
