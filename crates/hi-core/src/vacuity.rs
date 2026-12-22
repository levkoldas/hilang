//! Theorem hypothesis vacuity checking (`contradicts`, `is_vacuous`, `check_module_vacuity`).
//!
//! Ported from Go `internal/core/vacuity.go`. Vacuity answers are remembered by the
//! content address of the context they decide (both process-locally and in the
//! content-addressed tool store). They are diagnostics, never kernel admissions:
//! `hi-kernel` always re-checks every theorem proof from scratch.

use std::sync::OnceLock;

use dashmap::DashMap;
use hi_hash::Hash;
use hi_kernel::ast::{CoreDiagnostic, KernelError, ModuleData};
use hi_kernel::proofcheck::decl_context;

use crate::prover::certify;

fn contradictions_cache() -> &'static DashMap<Hash, bool> {
    static CACHE: OnceLock<DashMap<Hash, bool>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

fn append_uvarint(dst: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        dst.push((x as u8) | 0x80);
        x >>= 7;
    }
    dst.push(x as u8);
}

/// Content address of a context's hypotheses and integer variables.
pub fn context_key(hyps: &[String], ints: &[String]) -> Hash {
    let mut key = Vec::from(&b"hilang-contradiction-v2\x00"[..]);
    for part in [hyps, ints] {
        append_uvarint(&mut key, part.len() as u64);
        for x in part {
            append_uvarint(&mut key, x.len() as u64);
            key.extend_from_slice(x.as_bytes());
        }
    }
    Hash::bytes(&key)
}

/// Reports whether the in-process prover certifies `false` from `hyps`
/// (with the `Int` range facts of `ints`). Results are cached process-locally
/// and in the per-user tool store keyed by compiler build + context digest.
pub fn contradicts(hyps: &[String], ints: &[String]) -> Result<bool, KernelError> {
    let key = context_key(hyps, ints);
    if let Some(v) = contradictions_cache().get(&key) {
        return Ok(*v.value());
    }

    let store = hi_query::tool_store().ok();
    let mut disk_keys: Option<(Hash, Hash, Hash)> = None;
    if let Some(ref st) = store {
        let ref_key = hi_query::tool_key("core-contradiction", &[key.as_bytes()]);
        let mut yes_buf = Vec::with_capacity(43);
        yes_buf.extend_from_slice(key.as_bytes());
        yes_buf.extend_from_slice(b"contradicts");
        let yes = Hash::bytes(&yes_buf);
        let mut no_buf = Vec::with_capacity(42);
        no_buf.extend_from_slice(key.as_bytes());
        no_buf.extend_from_slice(b"consistent");
        let no = Hash::bytes(&no_buf);
        if let Ok(Some(h)) = st.get_ref_checked(ref_key)
            && (h == yes || h == no)
        {
            let v = h == yes;
            contradictions_cache().insert(key, v);
            return Ok(v);
        }
        disk_keys = Some((ref_key, yes, no));
    }

    let v = certify("false", hyps, ints, Hash::ZERO).is_ok();
    contradictions_cache().insert(key, v);
    if let (Some(st), Some((ref_key, yes, no))) = (store, disk_keys) {
        let answer = if v { yes } else { no };
        let _ = st.set_ref(ref_key, answer);
    }
    Ok(v)
}

/// Reports whether the hypotheses of theorem/lemma `name` in `md` contradict each other.
pub fn is_vacuous(md: &ModuleData, name: &str) -> Result<bool, KernelError> {
    let d = md
        .decls
        .iter()
        .find(|d| (d.kind == "theorem" || d.kind == "lemma") && d.name == name)
        .ok_or_else(|| KernelError::msg(format!("theorem {name} not found in module")))?;
    let ctx = decl_context(d);
    contradicts(&ctx.hyps, &ctx.ints)
}

/// Checks every theorem/lemma in `md` for contradictory (vacuous) hypotheses,
/// returning a warning `CoreDiagnostic` (`W.VACUOUS`) for each vacuous theorem.
pub fn check_module_vacuity(md: &ModuleData) -> Result<Vec<CoreDiagnostic>, KernelError> {
    let mut diags = Vec::new();
    for d in &md.decls {
        if d.kind != "theorem" && d.kind != "lemma" {
            continue;
        }
        let ctx = decl_context(d);
        if ctx.hyps.is_empty() {
            continue;
        }
        if contradicts(&ctx.hyps, &ctx.ints)? {
            diags.push(CoreDiagnostic {
                code: "W.VACUOUS".to_string(),
                message: format!(
                    "{} {} has contradictory hypotheses (vacuously true)",
                    d.kind, d.name
                ),
                span: d.span,
            });
        }
    }
    Ok(diags)
}
