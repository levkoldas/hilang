//! Strict canonical CBOR (RFC 8949 §4.2.1) wire codec and zero-copy content
//! addressing for [`Certificate`], [`Claim`], and [`ReflCert`].
//!
//! All struct maps emit keys in strict RFC 8949 §4.2.1 canonical order
//! (shorter byte length first, then bytewise lexicographical), so every encoded
//! certificate is accepted by [`hi_hash::CborValue::decode_canonical`] and
//! [`hi_hash::CborTape::parse`].

use hi_hash::cbor::encode_head_into;
use hi_hash::{CborEncoder, CborReader, CborValue, Hash};

use crate::{CertError, Certificate, Claim, ReflCert};

/// Fixed CBOR byte-string header for a 32-byte BLAKE2b-256 digest (`0x58 0x20`).
const DIGEST_HEADER: [u8; 2] = [0x58, 0x20];
/// Encoded byte length of a single 32-byte [`Hash`] (`2 + 32 = 34`).
const WIRE_HASH_SIZE: usize = DIGEST_HEADER.len() + 32;

/// Threshold above which [`Certificate::hash`] streams `proof` directly into
/// BLAKE2b-256 without copying it into an intermediate CBOR buffer.
const STREAM_PROOF_THRESHOLD: usize = 1024;

/// Returns the encoded CBOR head size in bytes for argument `n`.
#[inline]
const fn cbor_head_size(n: u64) -> usize {
    if n < 24 {
        1
    } else if n <= u8::MAX as u64 {
        2
    } else if n <= u16::MAX as u64 {
        3
    } else if n <= u32::MAX as u64 {
        5
    } else {
        9
    }
}

/// Returns the encoded CBOR size of a byte or text string of length `len`.
#[inline]
const fn cbor_blob_size(len: usize) -> usize {
    cbor_head_size(len as u64) + len
}

/// Reads and verifies the next canonical map key against `expected`.
#[inline]
fn expect_map_key(r: &mut CborReader<'_>, what: &str, expected: &str) -> Result<(), CertError> {
    let key = r.read_text()?;
    if key != expected {
        return Err(CertError::Wire(format!(
            "{what}: expected canonical map key {expected:?}, got {key:?}"
        )));
    }
    Ok(())
}

// ============================================================================
// Certificate CBOR
// Canonical key order (RFC 8949 §4.2.1):
//   "Goal" (4), "Proof" (5), "Solver" (6), "Source" (6),
//   "Checker" (7), "Version" (7), "EnvDigest" (9)
// ============================================================================

const CERT_MAP_AND_GOAL: &[u8] = b"\xa7\x64Goal\x58\x20";
const CERT_KEY_PROOF: &[u8] = b"\x65Proof";
const CERT_KEY_SOLVER: &[u8] = b"\x66Solver";
const CERT_KEY_SOURCE: &[u8] = b"\x66Source\x58\x20";
const CERT_KEY_CHECKER: &[u8] = b"\x67Checker";
const CERT_KEY_VERSION: &[u8] = b"\x67Version";
const CERT_KEY_ENV_DIGEST: &[u8] = b"\x69EnvDigest\x58\x20";

const CERT_FIXED_SIZE: usize = CERT_MAP_AND_GOAL.len()
    + 32
    + CERT_KEY_PROOF.len()
    + CERT_KEY_SOLVER.len()
    + CERT_KEY_SOURCE.len()
    + 32
    + CERT_KEY_CHECKER.len()
    + CERT_KEY_VERSION.len()
    + CERT_KEY_ENV_DIGEST.len()
    + 32;

impl Certificate {
    /// Returns the exact byte length that [`Self::encode_cbor`] will write.
    #[inline]
    #[must_use]
    pub fn cbor_size(&self) -> usize {
        CERT_FIXED_SIZE
            + cbor_blob_size(self.proof.len())
            + cbor_blob_size(self.solver.len())
            + cbor_blob_size(self.checker.len())
            + cbor_head_size(self.version)
    }

    /// Appends the canonical CBOR encoding of this certificate to `enc`.
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        self.write_proof_prefix(enc);
        enc.raw(&self.proof);
        self.write_proof_suffix(enc);
    }

    #[inline]
    fn write_proof_prefix(&self, enc: &mut CborEncoder) {
        enc.raw(CERT_MAP_AND_GOAL);
        enc.raw(self.goal.as_bytes());
        enc.raw(CERT_KEY_PROOF);
        let mut head = [0u8; 9];
        let head_len = encode_head_into(&mut head, 2, self.proof.len() as u64);
        enc.raw(&head[..head_len]);
    }

    #[inline]
    fn write_proof_suffix(&self, enc: &mut CborEncoder) {
        enc.raw(CERT_KEY_SOLVER);
        enc.text(&self.solver);
        enc.raw(CERT_KEY_SOURCE);
        enc.raw(self.source.as_bytes());
        enc.raw(CERT_KEY_CHECKER);
        enc.text(&self.checker);
        enc.raw(CERT_KEY_VERSION);
        enc.uint(self.version);
        enc.raw(CERT_KEY_ENV_DIGEST);
        enc.raw(self.env_digest.as_bytes());
    }

    /// Encodes this certificate into canonical CBOR (RFC 8949 §4.2.1).
    #[must_use]
    pub fn encode_cbor(&self) -> Vec<u8> {
        let mut enc = CborEncoder::with_capacity(self.cbor_size());
        self.write_cbor(&mut enc);
        enc.into_vec()
    }

    /// Decodes a canonical CBOR [`Certificate`], rejecting trailing bytes,
    /// non-canonical encodings, and out-of-order or missing map keys.
    pub fn decode_cbor(data: &[u8]) -> Result<Self, CertError> {
        let mut r = CborReader::new(data);
        let cert = Self::decode_cbor_reader(&mut r)?;
        r.finish()?;
        Ok(cert)
    }

    /// Decodes a canonical CBOR [`Certificate`] from a streaming reader.
    pub fn decode_cbor_reader(r: &mut CborReader<'_>) -> Result<Self, CertError> {
        let len = r.read_map_len()?;
        if len != 7 {
            return Err(CertError::Wire(format!(
                "Certificate: expected 7-entry map, got {len}"
            )));
        }

        expect_map_key(r, "Certificate", "Goal")?;
        let goal = r.read_hash()?;

        expect_map_key(r, "Certificate", "Proof")?;
        let proof = r.read_bytes()?.to_vec();

        expect_map_key(r, "Certificate", "Solver")?;
        let solver = r.read_text()?.to_owned();

        expect_map_key(r, "Certificate", "Source")?;
        let source = r.read_hash()?;

        expect_map_key(r, "Certificate", "Checker")?;
        let checker = r.read_text()?.to_owned();

        expect_map_key(r, "Certificate", "Version")?;
        let version = r.read_uint()?;

        expect_map_key(r, "Certificate", "EnvDigest")?;
        let env_digest = r.read_hash()?;

        Ok(Self {
            version,
            source,
            goal,
            solver,
            proof,
            checker,
            env_digest,
        })
    }

    /// Computes the BLAKE2b-256 content address of this certificate's canonical
    /// CBOR encoding.
    ///
    /// For large proofs (`> 1024` bytes), streams the proof bytes directly into
    /// BLAKE2b-256 without copying them into an intermediate buffer.
    #[must_use]
    pub fn hash(&self) -> Hash {
        if self.proof.len() <= STREAM_PROOF_THRESHOLD {
            return Hash::from_cbor(|enc| self.write_cbor(enc));
        }
        let framing_size = self.cbor_size() - self.proof.len();
        let mut framing = CborEncoder::with_capacity(framing_size);
        self.write_proof_prefix(&mut framing);
        let split = framing.len();
        self.write_proof_suffix(&mut framing);

        let bytes = framing.as_slice();
        let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
        state.update(&bytes[..split]);
        state.update(&self.proof);
        state.update(&bytes[split..]);
        let digest = state.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_bytes());
        Hash(out)
    }

    /// Converts this certificate to a generic [`CborValue`] map.
    #[must_use]
    pub fn to_cbor_value(&self) -> CborValue {
        CborValue::Map(vec![
            (
                CborValue::Text("Goal".into()),
                CborValue::Bytes(self.goal.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Proof".into()),
                CborValue::Bytes(self.proof.clone()),
            ),
            (
                CborValue::Text("Solver".into()),
                CborValue::Text(self.solver.clone()),
            ),
            (
                CborValue::Text("Source".into()),
                CborValue::Bytes(self.source.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Checker".into()),
                CborValue::Text(self.checker.clone()),
            ),
            (
                CborValue::Text("Version".into()),
                CborValue::Uint(self.version),
            ),
            (
                CborValue::Text("EnvDigest".into()),
                CborValue::Bytes(self.env_digest.as_bytes().to_vec()),
            ),
        ])
    }
}

// ============================================================================
// Claim CBOR
// Canonical key order (RFC 8949 §4.2.1):
//   "After" (5), "Proof" (5), "Before" (6), "Solver" (6), "Relation" (8)
// ============================================================================

const CLAIM_MAP_AND_AFTER: &[u8] = b"\xa5\x65After\x58\x20";
const CLAIM_KEY_PROOF: &[u8] = b"\x65Proof\x58\x20";
const CLAIM_KEY_BEFORE: &[u8] = b"\x66Before\x58\x20";
const CLAIM_KEY_SOLVER: &[u8] = b"\x66Solver\x58\x20";
const CLAIM_KEY_RELATION: &[u8] = b"\x68Relation";

const CLAIM_FIXED_SIZE: usize = CLAIM_MAP_AND_AFTER.len()
    + 32
    + CLAIM_KEY_PROOF.len()
    + 32
    + CLAIM_KEY_BEFORE.len()
    + 32
    + CLAIM_KEY_SOLVER.len()
    + 32
    + CLAIM_KEY_RELATION.len();

impl Claim {
    /// Returns the exact byte length that [`Self::encode_cbor`] will write.
    #[inline]
    #[must_use]
    pub fn cbor_size(&self) -> usize {
        CLAIM_FIXED_SIZE + cbor_blob_size(self.relation.len())
    }

    /// Appends the canonical CBOR encoding of this claim to `enc`.
    #[inline]
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        enc.raw(CLAIM_MAP_AND_AFTER);
        enc.raw(self.after.as_bytes());
        enc.raw(CLAIM_KEY_PROOF);
        enc.raw(self.proof.as_bytes());
        enc.raw(CLAIM_KEY_BEFORE);
        enc.raw(self.before.as_bytes());
        enc.raw(CLAIM_KEY_SOLVER);
        enc.raw(self.solver.as_bytes());
        enc.raw(CLAIM_KEY_RELATION);
        enc.text(&self.relation);
    }

    /// Encodes this claim into canonical CBOR (RFC 8949 §4.2.1).
    #[must_use]
    pub fn encode_cbor(&self) -> Vec<u8> {
        let mut enc = CborEncoder::with_capacity(self.cbor_size());
        self.write_cbor(&mut enc);
        enc.into_vec()
    }

    /// Decodes a canonical CBOR [`Claim`], rejecting trailing bytes.
    pub fn decode_cbor(data: &[u8]) -> Result<Self, CertError> {
        let mut r = CborReader::new(data);
        let claim = Self::decode_cbor_reader(&mut r)?;
        r.finish()?;
        Ok(claim)
    }

    /// Decodes a canonical CBOR [`Claim`] from a streaming reader.
    pub fn decode_cbor_reader(r: &mut CborReader<'_>) -> Result<Self, CertError> {
        let len = r.read_map_len()?;
        if len != 5 {
            return Err(CertError::Wire(format!(
                "Claim: expected 5-entry map, got {len}"
            )));
        }

        expect_map_key(r, "Claim", "After")?;
        let after = r.read_hash()?;

        expect_map_key(r, "Claim", "Proof")?;
        let proof = r.read_hash()?;

        expect_map_key(r, "Claim", "Before")?;
        let before = r.read_hash()?;

        expect_map_key(r, "Claim", "Solver")?;
        let solver = r.read_hash()?;

        expect_map_key(r, "Claim", "Relation")?;
        let relation = r.read_text()?.to_owned();

        Ok(Self {
            relation,
            before,
            after,
            solver,
            proof,
        })
    }

    /// Converts this claim to a generic [`CborValue`] map.
    #[must_use]
    pub fn to_cbor_value(&self) -> CborValue {
        CborValue::Map(vec![
            (
                CborValue::Text("After".into()),
                CborValue::Bytes(self.after.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Proof".into()),
                CborValue::Bytes(self.proof.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Before".into()),
                CborValue::Bytes(self.before.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Solver".into()),
                CborValue::Bytes(self.solver.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Relation".into()),
                CborValue::Text(self.relation.clone()),
            ),
        ])
    }
}

// ============================================================================
// ReflCert CBOR
// Canonical key order (RFC 8949 §4.2.1):
//   "Pass" (4), "Claims" (6), "AfterIR" (7), "Version" (7),
//   "BeforeIR" (8), "Function" (8), "Precondition" (12),
//   "SolverCertificates" (18)
// ============================================================================

const REFL_MAP_AND_PASS: &[u8] = b"\xa8\x64Pass";
const REFL_KEY_CLAIMS: &[u8] = b"\x66Claims";
const REFL_KEY_AFTER_IR: &[u8] = b"\x67AfterIR\x58\x20";
const REFL_KEY_VERSION: &[u8] = b"\x67Version";
const REFL_KEY_BEFORE_IR: &[u8] = b"\x68BeforeIR\x58\x20";
const REFL_KEY_FUNCTION: &[u8] = b"\x68Function\x58\x20";
const REFL_KEY_PRECONDITION: &[u8] = b"\x6cPrecondition\x58\x20";
const REFL_KEY_SOLVER_CERTS: &[u8] = b"\x72SolverCertificates";

const REFL_FIXED_SIZE: usize = REFL_MAP_AND_PASS.len()
    + REFL_KEY_CLAIMS.len()
    + REFL_KEY_AFTER_IR.len()
    + 32
    + REFL_KEY_VERSION.len()
    + REFL_KEY_BEFORE_IR.len()
    + 32
    + REFL_KEY_FUNCTION.len()
    + 32
    + REFL_KEY_PRECONDITION.len()
    + 32
    + REFL_KEY_SOLVER_CERTS.len();

impl ReflCert {
    /// Returns the exact byte length that [`Self::encode_cbor`] will write.
    #[must_use]
    pub fn cbor_size(&self) -> usize {
        let mut size = REFL_FIXED_SIZE
            + cbor_blob_size(self.pass.len())
            + cbor_head_size(self.claims.len() as u64)
            + cbor_head_size(self.version)
            + cbor_head_size(self.solver_certificates.len() as u64)
            + self.solver_certificates.len() * WIRE_HASH_SIZE;
        for c in &self.claims {
            size += c.cbor_size();
        }
        size
    }

    /// Appends the canonical CBOR encoding of this reflection certificate to `enc`.
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        enc.raw(REFL_MAP_AND_PASS);
        enc.text(&self.pass);

        enc.raw(REFL_KEY_CLAIMS);
        enc.array(self.claims.len());
        for c in &self.claims {
            c.write_cbor(enc);
        }

        enc.raw(REFL_KEY_AFTER_IR);
        enc.raw(self.after_ir.as_bytes());

        enc.raw(REFL_KEY_VERSION);
        enc.uint(self.version);

        enc.raw(REFL_KEY_BEFORE_IR);
        enc.raw(self.before_ir.as_bytes());

        enc.raw(REFL_KEY_FUNCTION);
        enc.raw(self.function.as_bytes());

        enc.raw(REFL_KEY_PRECONDITION);
        enc.raw(self.precondition.as_bytes());

        enc.raw(REFL_KEY_SOLVER_CERTS);
        enc.array(self.solver_certificates.len());
        for sc in &self.solver_certificates {
            enc.raw(&DIGEST_HEADER);
            enc.raw(sc.as_bytes());
        }
    }

    /// Encodes this reflection certificate into canonical CBOR (RFC 8949 §4.2.1).
    #[must_use]
    pub fn encode_cbor(&self) -> Vec<u8> {
        let mut enc = CborEncoder::with_capacity(self.cbor_size());
        self.write_cbor(&mut enc);
        enc.into_vec()
    }

    /// Decodes a canonical CBOR [`ReflCert`], rejecting trailing bytes,
    /// non-canonical encodings, and out-of-order or missing map keys.
    pub fn decode_cbor(data: &[u8]) -> Result<Self, CertError> {
        let mut r = CborReader::new(data);
        let cert = Self::decode_cbor_reader(&mut r)?;
        r.finish()?;
        Ok(cert)
    }

    /// Decodes a canonical CBOR [`ReflCert`] from a streaming reader.
    pub fn decode_cbor_reader(r: &mut CborReader<'_>) -> Result<Self, CertError> {
        let len = r.read_map_len()?;
        if len != 8 {
            return Err(CertError::Wire(format!(
                "ReflCert: expected 8-entry map, got {len}"
            )));
        }

        expect_map_key(r, "ReflCert", "Pass")?;
        let pass = r.read_text()?.to_owned();

        expect_map_key(r, "ReflCert", "Claims")?;
        let n_claims = r.read_array_len()?;
        let mut claims = Vec::with_capacity(n_claims.min(4096));
        for _ in 0..n_claims {
            claims.push(Claim::decode_cbor_reader(r)?);
        }

        expect_map_key(r, "ReflCert", "AfterIR")?;
        let after_ir = r.read_hash()?;

        expect_map_key(r, "ReflCert", "Version")?;
        let version = r.read_uint()?;

        expect_map_key(r, "ReflCert", "BeforeIR")?;
        let before_ir = r.read_hash()?;

        expect_map_key(r, "ReflCert", "Function")?;
        let function = r.read_hash()?;

        expect_map_key(r, "ReflCert", "Precondition")?;
        let precondition = r.read_hash()?;

        expect_map_key(r, "ReflCert", "SolverCertificates")?;
        let n_certs = r.read_array_len()?;
        let mut solver_certificates = Vec::with_capacity(n_certs.min(4096));
        for _ in 0..n_certs {
            solver_certificates.push(r.read_hash()?);
        }

        Ok(Self {
            version,
            function,
            pass,
            before_ir,
            after_ir,
            precondition,
            claims,
            solver_certificates,
        })
    }

    /// Computes the BLAKE2b-256 content address of this reflection certificate's
    /// canonical CBOR encoding.
    #[inline]
    #[must_use]
    pub fn hash(&self) -> Hash {
        Hash::from_cbor(|enc| self.write_cbor(enc))
    }

    /// Converts this reflection certificate to a generic [`CborValue`] map.
    #[must_use]
    pub fn to_cbor_value(&self) -> CborValue {
        CborValue::Map(vec![
            (
                CborValue::Text("Pass".into()),
                CborValue::Text(self.pass.clone()),
            ),
            (
                CborValue::Text("Claims".into()),
                CborValue::Array(self.claims.iter().map(Claim::to_cbor_value).collect()),
            ),
            (
                CborValue::Text("AfterIR".into()),
                CborValue::Bytes(self.after_ir.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Version".into()),
                CborValue::Uint(self.version),
            ),
            (
                CborValue::Text("BeforeIR".into()),
                CborValue::Bytes(self.before_ir.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Function".into()),
                CborValue::Bytes(self.function.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("Precondition".into()),
                CborValue::Bytes(self.precondition.as_bytes().to_vec()),
            ),
            (
                CborValue::Text("SolverCertificates".into()),
                CborValue::Array(
                    self.solver_certificates
                        .iter()
                        .map(|h| CborValue::Bytes(h.as_bytes().to_vec()))
                        .collect(),
                ),
            ),
        ])
    }
}
