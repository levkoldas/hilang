//! Strategy proposal encoding and independent kernel verification.
//!
//! A [`StrategyProposal`] is the untrusted scheduling output of strategy
//! synthesis (`"llvm-compatible"` or `"cranelift-style"`). Nothing in it is
//! admitted to the law set: [`check_strategy`] validates its well-formedness,
//! chain-basis binding, target binding, self-hash, and certificate goal.

use hi_cert::Certificate;
use hi_hash::{CborEncoder, CborReader, Hash};

use crate::error::ManifestError;
use crate::manifest::expect_key;

/// Solver identifier recorded on strategy certificates.
pub const STRATEGY_SOLVER: &str = "kernel";
/// Checker identifier recorded on strategy certificates.
pub const STRATEGY_CHECKER: &str = "hilang-llm-strategy-kernel";

/// Allowed compilation strategy names.
pub const STRATEGY_LLVM_COMPATIBLE: &str = "llvm-compatible";
pub const STRATEGY_CRANELIFT_STYLE: &str = "cranelift-style";

/// Untrusted strategy proposal verified by [`check_strategy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrategyProposal {
    pub version: u64,
    pub source: Hash,
    pub basis: Hash,
    pub target: String,
    pub config: Hash,
    pub name: String,
    pub rules: Vec<String>,
    pub hash: Hash,
}

impl StrategyProposal {
    /// Computes the canonical CBOR digest of `self` with `hash = Hash::ZERO`.
    #[must_use]
    pub fn compute_hash(&self) -> Hash {
        let mut without_hash = self.clone();
        without_hash.hash = Hash::ZERO;
        Hash::bytes(&without_hash.encode_cbor())
    }

    /// Returns a copy of `self` with `hash` populated via [`Self::compute_hash`].
    #[must_use]
    pub fn with_computed_hash(mut self) -> Self {
        self.hash = self.compute_hash();
        self
    }

    /// Writes `StrategyProposal` in strict RFC 8949 §4.2.1 canonical CBOR key order:
    /// `"Hash"` (4), `"Name"` (4), `"Basis"` (5), `"Rules"` (5),
    /// `"Config"` (6), `"Source"` (6), `"Target"` (6), `"Version"` (7).
    pub fn write_cbor(&self, enc: &mut CborEncoder) {
        enc.map(8);
        enc.text("Hash");
        enc.hash(&self.hash);
        enc.text("Name");
        enc.text(&self.name);
        enc.text("Basis");
        enc.hash(&self.basis);
        enc.text("Rules");
        enc.array(self.rules.len());
        for rule in &self.rules {
            enc.text(rule);
        }
        enc.text("Config");
        enc.hash(&self.config);
        enc.text("Source");
        enc.hash(&self.source);
        enc.text("Target");
        enc.text(&self.target);
        enc.text("Version");
        enc.uint(self.version);
    }

    /// Encodes `StrategyProposal` into canonical CBOR bytes.
    #[must_use]
    pub fn encode_cbor(&self) -> Vec<u8> {
        let mut enc = CborEncoder::with_capacity(256);
        self.write_cbor(&mut enc);
        enc.into_vec()
    }

    /// Decodes a canonical CBOR `StrategyProposal`.
    pub fn decode_cbor(data: &[u8]) -> Result<Self, ManifestError> {
        let mut r = CborReader::new(data);
        let len = r.read_map_len()?;
        if len != 8 {
            return Err(ManifestError::Strategy(format!(
                "strategy proposal: expected 8 fields, got {len}"
            )));
        }

        expect_key(&mut r, "StrategyProposal", "Hash")?;
        let hash = r.read_hash()?;

        expect_key(&mut r, "StrategyProposal", "Name")?;
        let name = r.read_text()?.to_owned();

        expect_key(&mut r, "StrategyProposal", "Basis")?;
        let basis = r.read_hash()?;

        expect_key(&mut r, "StrategyProposal", "Rules")?;
        let rules = if r.is_null() {
            r.read_null()?;
            Vec::new()
        } else {
            let n = r.read_array_len()?;
            let mut out = Vec::with_capacity(n.min(4096));
            for _ in 0..n {
                out.push(r.read_text()?.to_owned());
            }
            out
        };

        expect_key(&mut r, "StrategyProposal", "Config")?;
        let config = r.read_hash()?;

        expect_key(&mut r, "StrategyProposal", "Source")?;
        let source = r.read_hash()?;

        expect_key(&mut r, "StrategyProposal", "Target")?;
        let target = r.read_text()?.to_owned();

        expect_key(&mut r, "StrategyProposal", "Version")?;
        let version = r.read_uint()?;

        r.finish()?;
        Ok(Self {
            version,
            source,
            basis,
            target,
            config,
            name,
            rules,
            hash,
        })
    }
}

/// Environment digest recorded on strategy certificates (`hash(cbor_bytes("hilang-v1"))`).
#[inline]
#[must_use]
pub fn strategy_env() -> Hash {
    Hash::byte_string(b"hilang-v1")
}

/// Canonical goal digest binding `(proposal, basis, target)`.
#[must_use]
pub fn strategy_goal(proposal: Hash, basis: Hash, target: &str) -> Hash {
    // RFC 8949 §4.2.1 key order: "basis" (5), "target" (6), "strategy" (8).
    Hash::from_cbor(|e| {
        e.map(3);
        e.text("basis");
        e.hash(&basis);
        e.text("target");
        e.text(target);
        e.text("strategy");
        e.hash(&proposal);
    })
}

/// Issues the [`Certificate`] carrying `proposal`.
#[must_use]
pub fn strategy_certificate(proposal: &StrategyProposal) -> Certificate {
    Certificate {
        version: 1,
        source: proposal.source,
        goal: strategy_goal(proposal.hash, proposal.basis, &proposal.target),
        solver: STRATEGY_SOLVER.to_owned(),
        proof: proposal.encode_cbor(),
        checker: STRATEGY_CHECKER.to_owned(),
        env_digest: strategy_env(),
    }
}

/// Verifies a strategy certificate against the registry certificate-chain basis
/// digest `chain` and target triple `target`.
pub fn check_strategy(
    cv: &Certificate,
    chain: Hash,
    target: &str,
) -> Result<StrategyProposal, ManifestError> {
    let p = StrategyProposal::decode_cbor(&cv.proof)?;
    if p.version != 1 {
        return Err(ManifestError::Strategy(format!(
            "strategy proposal: unsupported version {}",
            p.version
        )));
    }
    if p.basis != chain {
        return Err(ManifestError::Strategy(
            "strategy proposal: certificate chain mismatch".into(),
        ));
    }
    if p.target != target {
        return Err(ManifestError::Strategy(format!(
            "strategy proposal: target mismatch ({:?} != {:?})",
            p.target, target
        )));
    }
    if p.name != STRATEGY_LLVM_COMPATIBLE && p.name != STRATEGY_CRANELIFT_STYLE {
        return Err(ManifestError::Strategy(format!(
            "strategy proposal: unknown strategy {:?}",
            p.name
        )));
    }
    if p.rules.is_empty() {
        return Err(ManifestError::Strategy(
            "strategy proposal: empty strategy".into(),
        ));
    }
    if p.hash != p.compute_hash() {
        return Err(ManifestError::Strategy(
            "strategy proposal: kernel hash mismatch".into(),
        ));
    }
    if cv.source != p.source
        || cv.solver != STRATEGY_SOLVER
        || cv.checker != STRATEGY_CHECKER
        || cv.env_digest != strategy_env()
    {
        return Err(ManifestError::Strategy(
            "strategy certificate: header does not match its proposal".into(),
        ));
    }
    cv.verify(strategy_goal(p.hash, p.basis, &p.target))?;
    Ok(p)
}
