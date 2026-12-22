//! Proof certificates and translation-validation chains (`hi-cert`) for HILANG.
//!
//! Provides:
//! - [`Certificate`]: kernel-admitted proof record for one obligation, with
//!   strict RFC 8949 §4.2.1 canonical CBOR encoding/decoding and zero-copy
//!   streaming BLAKE2b-256 content addressing.
//! - [`Claim`] & [`ReflCert`]: per-pass translation-validation certificates
//!   whose validity is established by re-checking every claim, never by
//!   trusting a digest alone.
//! - Built-in claim verifiers for `"checked"`, `"fold"`, `"bdd"`, `"ring"`,
//!   `"magic-division"`, `"tensor-equal"`, `"value-graph"`,
//!   `"machine-value-graph"`, and [`PIPELINE_RELATIONS`], plus an extensible
//!   [`CheckerMap`] registry for external checkers.
//! - Process-local `DashMap` memoization for [`ReflCert::seal`],
//!   [`ReflCert::seal_stored`], [`ReflCert::verify`], and
//!   [`ReflCert::verify_stored`], alongside parallel uncached verification via
//!   `rayon` in [`ReflCert::verify_uncached`] with deterministic earliest-claim
//!   error reporting.

pub mod tensor;
pub mod wire;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use dashmap::DashMap;
use foldhash::fast::RandomState;
use hi_base::FastHashMap;
use hi_hash::{CborError, Hash};
use rayon::prelude::*;
use thiserror::Error;

pub use tensor::{MAX_TENSOR_DEPTH, MAX_TENSOR_INDEX, MAX_TENSOR_TERMS, check_tensor_equal};

/// Relation of a check stage's record asserting that the function was not changed.
pub const REL_CHECKED: &str = "checked";

/// Maximum step budget for `"value-graph"` and `"machine-value-graph"` proof replay.
pub const VALUE_GRAPH_BUDGET: usize = 1 << 16;

/// Magic prefix for a digest-bound value-graph proof envelope:
/// `b"HILVG2" || before_ir[32] || after_ir[32] || <HILVG1 proof bytes>`.
pub const BOUND_VG_MAGIC: &[u8; 6] = b"HILVG2";

/// Byte length of the `HILVG2` digest-binding header (`6 + 32 + 32`).
pub const BOUND_VG_HEADER_LEN: usize = BOUND_VG_MAGIC.len() + 32 + 32;

/// Relations of a compilation chain's entries whose own entry certificates are
/// re-checked by the chain verifier.
pub const PIPELINE_RELATIONS: &[&str] = &[
    "identity",
    "kernel-readmitted",
    "proof-erased",
    "backend",
    "validates",
];

/// Built-in payload-bearing relations whose proof payloads are re-checked directly
/// by `hi-cert`.
pub const CHECKED_RELATIONS: &[&str] = &[
    "bdd",
    "ring",
    "magic-division",
    "tensor-equal",
    "fold",
    "value-graph",
    "machine-value-graph",
];

/// Returns `true` if `relation` is a pipeline chain relation.
#[inline]
#[must_use]
pub fn is_pipeline_relation(relation: &str) -> bool {
    PIPELINE_RELATIONS.contains(&relation)
}

/// Returns `true` if `relation` has a built-in payload verifier in `hi-cert`.
#[inline]
#[must_use]
pub fn is_checked_relation(relation: &str) -> bool {
    CHECKED_RELATIONS.contains(&relation)
}

/// Errors produced during certificate validation, claim verification, or wire
/// decoding.
#[derive(Debug, Error)]
pub enum CertError {
    #[error("unsupported certificate version: {0}")]
    UnsupportedVersion(u64),
    #[error("certificate missing solver or checker")]
    MissingSolverOrChecker,
    #[error("certificate goal mismatch: expected {expected}, got {actual}")]
    GoalMismatch { expected: Hash, actual: Hash },
    #[error("empty proof payload")]
    EmptyProof,

    #[error("invalid ReflCert header")]
    InvalidHeader,
    #[error("unnamed ReflCert claim at index {index}")]
    UnnamedClaim { index: usize },
    #[error("claim {index} ({relation}): not a proof: the change is neither proved nor refused")]
    NotProof { index: usize, relation: String },
    #[error("claim {index} (checked): a check changed its function ({before} -> {after})")]
    CheckedChanged {
        index: usize,
        before: Hash,
        after: Hash,
    },
    #[error("claim {index} ({relation}): proof payload {digest} missing")]
    MissingPayload {
        index: usize,
        relation: String,
        digest: Hash,
    },
    #[error("claim {index} ({relation}): {source}")]
    ClaimFailed {
        index: usize,
        relation: String,
        #[source]
        source: Box<CertError>,
    },

    #[error("bad fold claim {text:?}: {reason}")]
    BadFold { text: String, reason: String },
    #[error("magic-division: {0}")]
    MagicDivision(String),
    #[error("invalid proof payload: {0}")]
    InvalidPayload(String),
    #[error("bit-vector decode error: {0}")]
    BvDecode(#[from] hi_bv::DecodeError),
    #[error("sides not equal in ring normal form")]
    RingNotEqual,
    #[error("sides not proved equal")]
    BddNotEqual,
    #[error("tensor-equal: {0}")]
    TensorEqual(String),
    #[error("value-graph verification failed: {0}")]
    ValueGraph(#[from] hi_vg::VerifyError),
    #[error("value-graph {side} IR digest mismatch: proof binds {expected}, claim has {actual}")]
    DigestBindingMismatch {
        side: &'static str,
        expected: Hash,
        actual: Hash,
    },
    #[error("external checker failed: {0}")]
    External(String),

    #[error("cbor wire error: {0}")]
    Cbor(#[from] CborError),
    #[error("cbor decode error: {0}")]
    Wire(String),
}

/// Kernel-admitted proof record for one obligation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Certificate {
    pub version: u64,
    pub source: Hash,
    pub goal: Hash,
    pub solver: String,
    pub proof: Vec<u8>,
    pub checker: String,
    pub env_digest: Hash,
}

impl Certificate {
    /// Checks that this certificate is structurally complete and matches `goal`.
    pub fn verify(&self, goal: Hash) -> Result<(), CertError> {
        if self.version != 1 {
            return Err(CertError::UnsupportedVersion(self.version));
        }
        if self.solver.is_empty() || self.checker.is_empty() {
            return Err(CertError::MissingSolverOrChecker);
        }
        if self.goal != goal {
            return Err(CertError::GoalMismatch {
                expected: goal,
                actual: self.goal,
            });
        }
        if self.proof.is_empty() {
            return Err(CertError::EmptyProof);
        }
        Ok(())
    }
}

/// One equivalence or refinement step in a [`ReflCert`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Claim {
    pub relation: String,
    pub before: Hash,
    pub after: Hash,
    pub solver: Hash,
    /// Content address of the claim's proof payload, or [`Hash::ZERO`] when the
    /// relation has no payload.
    pub proof: Hash,
}

/// Reflection certificate recording the claims that justify one compiler pass's
/// changes.
///
/// Its address ([`Self::hash`]) identifies it; its validity is the re-check of
/// every claim ([`Self::verify`] / [`Self::verify_uncached`]), never a digest
/// of itself.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReflCert {
    pub version: u64,
    pub function: Hash,
    pub pass: String,
    pub before_ir: Hash,
    pub after_ir: Hash,
    pub precondition: Hash,
    pub claims: Vec<Claim>,
    pub solver_certificates: Vec<Hash>,
}

/// Trait for re-checking an external claim payload against its claimed `before`
/// and `after` IR/artifact digests.
pub trait ClaimChecker: Send + Sync {
    fn check(&self, before: Hash, after: Hash, payload: &[u8]) -> Result<(), CertError>;
}

impl<F> ClaimChecker for F
where
    F: Fn(Hash, Hash, &[u8]) -> Result<(), CertError> + Send + Sync,
{
    #[inline]
    fn check(&self, before: Hash, after: Hash, payload: &[u8]) -> Result<(), CertError> {
        self(before, after, payload)
    }
}

/// Thread-safe external claim verification function.
pub type ClaimCheckFn = Arc<dyn Fn(Hash, Hash, &[u8]) -> Result<(), CertError> + Send + Sync>;

/// Registry mapping external claim relation names to their verifiers.
pub type CheckerMap = FastHashMap<String, ClaimCheckFn>;

/// Wraps a closure into a [`ClaimCheckFn`] for insertion into a [`CheckerMap`].
#[inline]
pub fn claim_checker<F>(f: F) -> ClaimCheckFn
where
    F: Fn(Hash, Hash, &[u8]) -> Result<(), CertError> + Send + Sync + 'static,
{
    Arc::new(f)
}

/// Convenience payload loader returning `None` for every digest.
#[inline]
pub fn no_payloads(_: Hash) -> Option<&'static [u8]> {
    None
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ProofKey {
    relation: String,
    before: Hash,
    after: Hash,
    digest: Hash,
}

/// Process-local memoization cache of payloads already re-checked in this
/// process, keyed by `(relation, before, after, proof_digest)`.
///
/// Nothing outside the process stands in for a re-check: a claim is admitted
/// only once this process's checkers have accepted its exact payload, and every
/// lookup still requires presence (and digest validation for raw loaders).
static CHECKED_PAYLOADS: LazyLock<DashMap<ProofKey, (), RandomState>> =
    LazyLock::new(|| DashMap::with_hasher(RandomState::default()));

/// Clears the process-local verified-claim cache.
pub fn clear_claim_cache() {
    CHECKED_PAYLOADS.clear();
}

/// Returns the number of entries currently memoized in the process-local claim
/// cache.
#[must_use]
pub fn cached_claim_count() -> usize {
    CHECKED_PAYLOADS.len()
}

/// Classification of how a claim is checked.
enum ClaimAction<'a> {
    External(&'a ClaimCheckFn),
    BuiltIn,
    Skip,
}

fn classify_claim<'a>(
    index: usize,
    claim: &Claim,
    external: Option<&'a CheckerMap>,
) -> Result<ClaimAction<'a>, CertError> {
    if claim.relation.is_empty() {
        return Err(CertError::UnnamedClaim { index });
    }
    if let Some(ext) = external.and_then(|m| m.get(claim.relation.as_str())) {
        return Ok(ClaimAction::External(ext));
    }
    if is_checked_relation(&claim.relation) {
        return Ok(ClaimAction::BuiltIn);
    }
    if claim.relation == REL_CHECKED {
        if claim.before != claim.after {
            return Err(CertError::CheckedChanged {
                index,
                before: claim.before,
                after: claim.after,
            });
        }
        return Ok(ClaimAction::Skip);
    }
    if is_pipeline_relation(&claim.relation) {
        return Ok(ClaimAction::Skip);
    }
    Err(CertError::NotProof {
        index,
        relation: claim.relation.clone(),
    })
}

fn run_claim_action(
    index: usize,
    claim: &Claim,
    action: ClaimAction<'_>,
    payload: &[u8],
) -> Result<(), CertError> {
    let res = match action {
        ClaimAction::External(ext) => ext(claim.before, claim.after, payload),
        ClaimAction::BuiltIn => check_claim_bound(&claim.relation, claim.before, claim.after, payload),
        ClaimAction::Skip => Ok(()),
    };
    res.map_err(|err| CertError::ClaimFailed {
        index,
        relation: claim.relation.clone(),
        source: Box::new(err),
    })
}

fn verify_one_claim_uncached<B, F>(
    index: usize,
    claim: &Claim,
    load: &F,
    external: Option<&CheckerMap>,
) -> Result<(), CertError>
where
    B: AsRef<[u8]>,
    F: Fn(Hash) -> Option<B>,
{
    let action = classify_claim(index, claim, external)?;
    if matches!(action, ClaimAction::Skip) {
        return Ok(());
    }
    let Some(buf) = load(claim.proof) else {
        return Err(CertError::MissingPayload {
            index,
            relation: claim.relation.clone(),
            digest: claim.proof,
        });
    };
    let payload = buf.as_ref();
    if Hash::bytes(payload) != claim.proof {
        return Err(CertError::MissingPayload {
            index,
            relation: claim.relation.clone(),
            digest: claim.proof,
        });
    }
    run_claim_action(index, claim, action, payload)
}

impl ReflCert {
    fn check_header(&self) -> Result<(), CertError> {
        if self.version != 1 || self.pass.is_empty() {
            return Err(CertError::InvalidHeader);
        }
        Ok(())
    }

    /// Verifies the structure of this `ReflCert` and re-checks every claim,
    /// consulting and populating the process-local verified-claim cache.
    ///
    /// Even on a cache hit, `load(claim.proof)` is still invoked and its
    /// BLAKE2b-256 digest is verified against `claim.proof`.
    pub fn verify<B, F>(&self, load: F, external: Option<&CheckerMap>) -> Result<(), CertError>
    where
        B: AsRef<[u8]>,
        F: Fn(Hash) -> Option<B>,
    {
        self.check_header()?;
        for (index, claim) in self.claims.iter().enumerate() {
            let action = classify_claim(index, claim, external)?;
            if matches!(action, ClaimAction::Skip) {
                continue;
            }
            let key = ProofKey {
                relation: claim.relation.clone(),
                before: claim.before,
                after: claim.after,
                digest: claim.proof,
            };
            let checked = CHECKED_PAYLOADS.contains_key(&key);
            let Some(buf) = load(claim.proof) else {
                return Err(CertError::MissingPayload {
                    index,
                    relation: claim.relation.clone(),
                    digest: claim.proof,
                });
            };
            let payload = buf.as_ref();
            if Hash::bytes(payload) != claim.proof {
                return Err(CertError::MissingPayload {
                    index,
                    relation: claim.relation.clone(),
                    digest: claim.proof,
                });
            }
            if checked {
                continue;
            }
            run_claim_action(index, claim, action, payload)?;
            CHECKED_PAYLOADS.insert(key, ());
        }
        Ok(())
    }

    /// Re-checks every claim from scratch in parallel via `rayon`, completely
    /// bypassing (neither reading nor writing) the process-local claim cache.
    ///
    /// If one or more claims fail, returns the error for the smallest failing
    /// claim index deterministically, regardless of thread scheduling.
    pub fn verify_uncached<B, F>(
        &self,
        load: F,
        external: Option<&CheckerMap>,
    ) -> Result<(), CertError>
    where
        B: AsRef<[u8]>,
        F: Fn(Hash) -> Option<B> + Sync,
    {
        self.check_header()?;
        if self.claims.is_empty() {
            return Ok(());
        }
        let earliest_fail = AtomicUsize::new(usize::MAX);
        let first_err = self
            .claims
            .par_iter()
            .enumerate()
            .filter_map(|(index, claim)| {
                // Safe pruning: `earliest_fail` is only lowered after an earlier
                // index has already produced `Some((j, err))`, so the true
                // minimum failing index can never be skipped.
                if index >= earliest_fail.load(Ordering::Relaxed) {
                    return None;
                }
                match verify_one_claim_uncached(index, claim, &load, external) {
                    Ok(()) => None,
                    Err(err) => {
                        earliest_fail.fetch_min(index, Ordering::Relaxed);
                        Some((index, err))
                    }
                }
            })
            .reduce_with(|a, b| if a.0 <= b.0 { a } else { b });

        match first_err {
            Some((_, err)) => Err(err),
            None => Ok(()),
        }
    }

    /// Verifies the structure and claims of this `ReflCert` against proofs
    /// stored in `store`.
    ///
    /// Because [`hi_query::Store`] admits only BLAKE2b-256 digest-verified
    /// blobs, cached claims require presence in `store` (`store.has`) without
    /// rehashing or copying the payload bytes.
    pub fn verify_stored(
        &self,
        store: &hi_query::Store,
        external: Option<&CheckerMap>,
    ) -> Result<(), CertError> {
        self.check_header()?;
        for (index, claim) in self.claims.iter().enumerate() {
            let action = classify_claim(index, claim, external)?;
            if matches!(action, ClaimAction::Skip) {
                continue;
            }
            let key = ProofKey {
                relation: claim.relation.clone(),
                before: claim.before,
                after: claim.after,
                digest: claim.proof,
            };
            if CHECKED_PAYLOADS.contains_key(&key) {
                if !store.has(claim.proof) {
                    return Err(CertError::MissingPayload {
                        index,
                        relation: claim.relation.clone(),
                        digest: claim.proof,
                    });
                }
                continue;
            }
            let Some(payload) = store.get(claim.proof) else {
                return Err(CertError::MissingPayload {
                    index,
                    relation: claim.relation.clone(),
                    digest: claim.proof,
                });
            };
            run_claim_action(index, claim, action, &payload)?;
            CHECKED_PAYLOADS.insert(key, ());
        }
        Ok(())
    }

    /// Verifies all claims via `load` and returns this certificate's canonical
    /// BLAKE2b-256 content address.
    pub fn seal<B, F>(&self, load: F, external: Option<&CheckerMap>) -> Result<Hash, CertError>
    where
        B: AsRef<[u8]>,
        F: Fn(Hash) -> Option<B>,
    {
        self.verify(load, external)?;
        Ok(self.hash())
    }

    /// [`Self::seal`] for proofs in a content-addressed [`hi_query::Store`].
    ///
    /// Relies on the store's own BLAKE2b-256 admission checks rather than
    /// rehashing bytes read from it.
    pub fn seal_stored(
        &self,
        store: &hi_query::Store,
        external: Option<&CheckerMap>,
    ) -> Result<Hash, CertError> {
        self.verify_stored(store, external)?;
        Ok(self.hash())
    }
}

// ============================================================================
// Built-in Claim Verifiers & Wire Payload Helpers
// ============================================================================

/// Wraps a canonical `HILVG1` value-graph proof payload in a `HILVG2`
/// digest-bound envelope tying the proof cryptographically to `before` and
/// `after` IR digests.
#[must_use]
pub fn encode_bound_value_graph(before: Hash, after: Hash, vg_proof: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(BOUND_VG_HEADER_LEN + vg_proof.len());
    out.extend_from_slice(BOUND_VG_MAGIC);
    out.extend_from_slice(before.as_bytes());
    out.extend_from_slice(after.as_bytes());
    out.extend_from_slice(vg_proof);
    out
}

/// Verifies a `"value-graph"` or `"machine-value-graph"` payload against the
/// claiming step's `(before, after)` IR digests.
///
/// - When `payload` carries the `HILVG2` digest-bound header, strictly enforces
///   that both embedded digests are non-zero and match `(before, after)` before
///   replaying `hi_vg::verify_proof` on the inner `HILVG1` proof.
/// - Standalone `HILVG1` payloads (without a `HILVG2` header) replay
///   `hi_vg::verify_proof` directly for compatibility with unbound payloads.
pub fn verify_value_graph_bound(before: Hash, after: Hash, payload: &[u8]) -> Result<(), CertError> {
    if payload.starts_with(BOUND_VG_MAGIC) {
        if payload.len() < BOUND_VG_HEADER_LEN {
            return Err(CertError::InvalidPayload(
                "truncated HILVG2 bound value-graph header".into(),
            ));
        }
        let mut raw_before = [0u8; 32];
        let mut raw_after = [0u8; 32];
        raw_before.copy_from_slice(&payload[6..38]);
        raw_after.copy_from_slice(&payload[38..70]);
        let embedded_before = Hash(raw_before);
        let embedded_after = Hash(raw_after);
        if embedded_before.is_zero() || embedded_after.is_zero() {
            return Err(CertError::InvalidPayload(
                "HILVG2 bound value-graph header contains zero IR digest".into(),
            ));
        }
        if before != embedded_before {
            return Err(CertError::DigestBindingMismatch {
                side: "before",
                expected: embedded_before,
                actual: before,
            });
        }
        if after != embedded_after {
            return Err(CertError::DigestBindingMismatch {
                side: "after",
                expected: embedded_after,
                actual: after,
            });
        }
        hi_vg::verify_proof(&payload[BOUND_VG_HEADER_LEN..], VALUE_GRAPH_BUDGET)?;
        Ok(())
    } else {
        hi_vg::verify_proof(payload, VALUE_GRAPH_BUDGET)?;
        Ok(())
    }
}

/// Strict verifier for `"value-graph"` / `"machine-value-graph"` claims that
/// unconditionally requires a `HILVG2` digest-bound header matching
/// `(before, after)`.
pub fn require_bound_value_graph(
    before: Hash,
    after: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    if !payload.starts_with(BOUND_VG_MAGIC) {
        return Err(CertError::InvalidPayload(
            "value-graph claim requires HILVG2 digest-bound header".into(),
        ));
    }
    verify_value_graph_bound(before, after, payload)
}

/// Registers [`require_bound_value_graph`] in `map` for both `"value-graph"`
/// and `"machine-value-graph"`, enabling mandatory `HILVG2` digest-binding
/// enforcement during [`ReflCert::verify`] / [`ReflCert::verify_uncached`].
pub fn register_strict_vg_checkers(map: &mut CheckerMap) {
    map.insert(
        "value-graph".to_owned(),
        claim_checker(require_bound_value_graph),
    );
    map.insert(
        "machine-value-graph".to_owned(),
        claim_checker(require_bound_value_graph),
    );
}

/// Re-checks a single built-in claim payload for `relation`, enforcing IR
/// digest binding against `(before, after)` whenever the payload embeds them.
pub fn check_claim_bound(
    relation: &str,
    before: Hash,
    after: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    match relation {
        "value-graph" | "machine-value-graph" => verify_value_graph_bound(before, after, payload),
        _ => check_claim(relation, payload),
    }
}

/// Re-checks a single built-in claim payload for `relation`.
pub fn check_claim(relation: &str, payload: &[u8]) -> Result<(), CertError> {
    match relation {
        "fold" => {
            let text = std::str::from_utf8(payload).map_err(|_| CertError::BadFold {
                text: String::from_utf8_lossy(payload).into_owned(),
                reason: "invalid UTF-8".into(),
            })?;
            check_fold(text)
        }
        "value-graph" | "machine-value-graph" => {
            if payload.starts_with(BOUND_VG_MAGIC) {
                if payload.len() < BOUND_VG_HEADER_LEN {
                    return Err(CertError::InvalidPayload(
                        "truncated HILVG2 bound value-graph header".into(),
                    ));
                }
                let mut raw_before = [0u8; 32];
                let mut raw_after = [0u8; 32];
                raw_before.copy_from_slice(&payload[6..38]);
                raw_after.copy_from_slice(&payload[38..70]);
                if Hash(raw_before).is_zero() || Hash(raw_after).is_zero() {
                    return Err(CertError::InvalidPayload(
                        "HILVG2 bound value-graph header contains zero IR digest".into(),
                    ));
                }
                hi_vg::verify_proof(&payload[BOUND_VG_HEADER_LEN..], VALUE_GRAPH_BUDGET)?;
            } else {
                hi_vg::verify_proof(payload, VALUE_GRAPH_BUDGET)?;
            }
            Ok(())
        }
        "tensor-equal" => check_tensor_equal(payload),
        "magic-division" => check_magic_division(payload),
        "ring" => {
            let [lhs, rhs] = payload_exprs::<2>(payload)?;
            if !hi_bv::ring_equal(&lhs, &rhs) {
                return Err(CertError::RingNotEqual);
            }
            Ok(())
        }
        "bdd" => {
            let [lhs, rhs] = payload_exprs::<2>(payload)?;
            if !hi_bv::prove_equal(&lhs, &rhs, hi_bv::CLAIM_LIMIT) {
                return Err(CertError::BddNotEqual);
            }
            Ok(())
        }
        other => Err(CertError::NotProof {
            index: 0,
            relation: other.to_owned(),
        }),
    }
}

fn check_magic_division(payload: &[u8]) -> Result<(), CertError> {
    let Some((&kind, mut rest)) = payload.split_first() else {
        return Err(CertError::MagicDivision("bad magic-division kind".into()));
    };
    if kind > 1 {
        return Err(CertError::MagicDivision("bad magic-division kind".into()));
    }
    let is_mod = kind == 1;
    let mut triple = [0i64; 3];
    for slot in &mut triple {
        let (v, next) = read_varint(rest)
            .ok_or_else(|| CertError::MagicDivision("truncated magic triple".into()))?;
        *slot = v;
        rest = next;
    }
    let [d, m, s_signed] = triple;
    if s_signed < 0 || !hi_bv::magic_valid(d, m, s_signed as u64) {
        return Err(CertError::MagicDivision(
            "magic-division hypothesis fails".into(),
        ));
    }
    let [rhs] = payload_exprs::<1>(rest)?;
    if !hi_bv::division_matches(is_mod, d, m, s_signed as u64, &rhs, hi_bv::CLAIM_LIMIT) {
        return Err(CertError::MagicDivision(
            "quotient is not the magic-division template".into(),
        ));
    }
    Ok(())
}

/// Re-evaluates a `"fold"` claim of the form `"<op> <a> <b> <result>"`.
pub fn check_fold(text: &str) -> Result<(), CertError> {
    let mut fields = text.split_whitespace();
    let (Some(op), Some(sa), Some(sb), Some(sres), None) = (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
    ) else {
        return Err(CertError::BadFold {
            text: text.to_owned(),
            reason: "expected 4 fields".into(),
        });
    };
    let a = parse_strict_u64(sa, text)?;
    let b = parse_strict_u64(sb, text)?;
    let expected = parse_strict_u64(sres, text)?;
    match hi_bv::eval_op(op, a, b) {
        Some(got) if got == expected => Ok(()),
        _ => Err(CertError::BadFold {
            text: text.to_owned(),
            reason: "does not evaluate".into(),
        }),
    }
}

#[inline]
fn parse_strict_u64(s: &str, full_text: &str) -> Result<u64, CertError> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CertError::BadFold {
            text: full_text.to_owned(),
            reason: format!("invalid unsigned integer {s:?}"),
        });
    }
    s.parse::<u64>().map_err(|e| CertError::BadFold {
        text: full_text.to_owned(),
        reason: e.to_string(),
    })
}

/// Decodes exactly `N` length-prefixed `hi_bv::Expr` payloads with no trailing
/// bytes.
fn payload_exprs<const N: usize>(mut payload: &[u8]) -> Result<[hi_bv::Expr; N], CertError> {
    let mut out: Vec<hi_bv::Expr> = Vec::with_capacity(N);
    for _ in 0..N {
        let (len, rest) = read_uvarint(payload)
            .ok_or_else(|| CertError::InvalidPayload("truncated payload".into()))?;
        let Ok(len) = usize::try_from(len) else {
            return Err(CertError::InvalidPayload("truncated payload".into()));
        };
        if len > rest.len() {
            return Err(CertError::InvalidPayload("truncated payload".into()));
        }
        let (chunk, tail) = rest.split_at(len);
        out.push(hi_bv::decode(chunk)?);
        payload = tail;
    }
    if !payload.is_empty() {
        return Err(CertError::InvalidPayload(
            "trailing bytes in payload".into(),
        ));
    }
    Ok(out
        .try_into()
        .expect("loop pushed exactly N bit-vector expressions"))
}

/// Appends an unsigned LEB128 varint (matching Go `binary.AppendUvarint`).
#[inline]
pub fn encode_uvarint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decodes an unsigned LEB128 varint (matching Go `binary.Uvarint`).
#[inline]
#[must_use]
pub fn read_uvarint(buf: &[u8]) -> Option<(u64, &[u8])> {
    let mut x: u64 = 0;
    let mut s: u32 = 0;
    for (i, &b) in buf.iter().enumerate() {
        if i == 10 {
            return None;
        }
        if b < 0x80 {
            if i == 9 && b > 1 {
                return None;
            }
            return Some((x | ((b as u64) << s), &buf[i + 1..]));
        }
        x |= ((b & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

/// Appends a ZigZag-encoded signed LEB128 varint (matching Go `binary.AppendVarint`).
#[inline]
pub fn encode_varint(out: &mut Vec<u8>, v: i64) {
    let ux = ((v as u64) << 1) ^ ((v >> 63) as u64);
    encode_uvarint(out, ux);
}

/// Decodes a ZigZag-encoded signed LEB128 varint (matching Go `binary.Varint`).
#[inline]
#[must_use]
pub fn read_varint(buf: &[u8]) -> Option<(i64, &[u8])> {
    let (ux, rest) = read_uvarint(buf)?;
    let mut x = (ux >> 1) as i64;
    if ux & 1 != 0 {
        x = !x;
    }
    Some((x, rest))
}

/// Encodes two `hi_bv::Expr`s as length-prefixed payloads for `"bdd"` or `"ring"`
/// claims.
#[must_use]
pub fn encode_bv_pair_payload(lhs: &hi_bv::Expr, rhs: &hi_bv::Expr) -> Vec<u8> {
    let a = hi_bv::encode(lhs);
    let b = hi_bv::encode(rhs);
    let mut out = Vec::with_capacity(a.len() + b.len() + 10);
    encode_uvarint(&mut out, a.len() as u64);
    out.extend_from_slice(&a);
    encode_uvarint(&mut out, b.len() as u64);
    out.extend_from_slice(&b);
    out
}

/// Encodes a `"magic-division"` claim payload: kind (`0 = div`, `1 = mod`),
/// ZigZag varint triple `(d, m, s)`, and length-prefixed `hi_bv::Expr`.
#[must_use]
pub fn encode_magic_division_payload(
    is_mod: bool,
    d: i64,
    m: i64,
    s: i64,
    rhs: &hi_bv::Expr,
) -> Vec<u8> {
    let rhs_bytes = hi_bv::encode(rhs);
    let mut out = Vec::with_capacity(1 + 30 + 10 + rhs_bytes.len());
    out.push(u8::from(is_mod));
    encode_varint(&mut out, d);
    encode_varint(&mut out, m);
    encode_varint(&mut out, s);
    encode_uvarint(&mut out, rhs_bytes.len() as u64);
    out.extend_from_slice(&rhs_bytes);
    out
}
