//! HILANG Virtual Manifest Scopes (`Proof`, `EffectRow`, `Grade`, `Region`).
//!
//! Extracts `.note.hilang.manifest` from compiled ELF64/Wasm binaries via
//! `hi_manifest::extract_manifest`, unpacks the embedded elaborated CORE
//! `ModuleData`, and exposes HILANG's first-class verification and resource
//! metadata as virtual DAP scopes alongside `Locals`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hi_base::{Mult, Span};
use hi_hash::{CborValue, Hash};
use hi_kernel::ast::{Decl, ModuleData, Obligation, Term, TermKind};
use hi_manifest::{
    Manifest, ManifestError, decode_manifest, detect_format, extract_manifest, unpack_validation,
};

use crate::protocol::{ScopeGroup, Variable};

/// Decoded HILANG manifest and elaborated CORE module metadata for a binary or session.
#[derive(Debug, Clone)]
pub struct HiModule {
    pub target: String,
    pub source: Hash,
    pub src: Option<Vec<u8>>,
    pub src_path: Option<PathBuf>,
    pub decls: BTreeMap<String, Decl>,
    pub obligations: Vec<Obligation>,
    pub grades: BTreeMap<String, CborValue>,
    pub manifest_core_hash: Hash,
    pub certificate_chain_hash: Hash,
    pub translation_validation_hash: Hash,
    pub proofs_erased: u64,
}

impl HiModule {
    /// Extracts `.note.hilang.manifest` (ELF) or `hilang.manifest` (Wasm) using
    /// `hi_manifest::extract_manifest`. Returns `Ok(None)` if the artifact lacks a
    /// HILANG manifest section.
    pub fn from_artifact(artifact: &[u8], candidates: &[PathBuf]) -> Result<Option<Self>, String> {
        Ok(Self::from_artifact_with_core(artifact, candidates)?.map(|(hi, _)| hi))
    }

    /// Extracts `.note.hilang.manifest` (ELF) or `hilang.manifest` (Wasm) and
    /// returns both the [`HiModule`] metadata and the unpacked elaborated CORE
    /// [`ModuleData`].
    pub fn from_artifact_with_core(
        artifact: &[u8],
        candidates: &[PathBuf],
    ) -> Result<Option<(Self, ModuleData)>, String> {
        if detect_format(artifact).is_none() {
            return Err("manifest extract: artifact is neither ELF nor Wasm".to_owned());
        }
        let extracted = match extract_manifest(artifact) {
            Ok(e) => e,
            Err(ManifestError::MissingSection { .. }) => return Ok(None),
            Err(e) => return Err(format!("manifest extract: {e}")),
        };
        let manifest =
            decode_manifest(&extracted.raw).map_err(|e| format!("manifest decode: {e}"))?;
        let validation = unpack_validation(&manifest.validation)
            .map_err(|e| format!("manifest validation unpack: {e}"))?;
        let core_data = hi_kernel::decode_module_data(&validation.core)
            .map_err(|e| format!("manifest CORE module: {e}"))?;

        let mut hi = Self::from_core_and_manifest(core_data.clone(), &manifest);

        for candidate in candidates {
            match std::fs::read(candidate) {
                Ok(bytes) if Hash::bytes(&bytes) == hi.source => {
                    hi.src = Some(bytes);
                    hi.src_path = Some(candidate.clone());
                    break;
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(format!("reading candidate {}: {e}", candidate.display()));
                }
            }
        }

        Ok(Some((hi, core_data)))
    }

    /// Constructs a [`HiModule`] directly from an in-memory elaborated CORE
    /// [`ModuleData`] and source text (used by the MIR interpreter backend).
    #[must_use]
    pub fn from_core(
        core_data: ModuleData,
        target: impl Into<String>,
        src: Vec<u8>,
        src_path: Option<PathBuf>,
    ) -> Self {
        let mut decls = BTreeMap::new();
        for d in core_data.decls {
            if !d.name.is_empty() {
                decls.insert(d.name.clone(), d);
            }
        }
        Self {
            target: target.into(),
            source: core_data.source,
            src: Some(src),
            src_path,
            decls,
            obligations: core_data.obligations,
            grades: BTreeMap::new(),
            manifest_core_hash: Hash::ZERO,
            certificate_chain_hash: Hash::ZERO,
            translation_validation_hash: Hash::ZERO,
            proofs_erased: core_data.proofs_erased,
        }
    }

    fn from_core_and_manifest(core_data: ModuleData, manifest: &Manifest) -> Self {
        let mut decls = BTreeMap::new();
        for d in core_data.decls {
            if !d.name.is_empty() {
                decls.insert(d.name.clone(), d);
            }
        }
        Self {
            target: manifest.target.clone(),
            source: core_data.source,
            src: None,
            src_path: None,
            decls,
            obligations: core_data.obligations,
            grades: manifest.grades.clone(),
            manifest_core_hash: manifest.core,
            certificate_chain_hash: manifest.certificate_chain,
            translation_validation_hash: manifest.translation_validation,
            proofs_erased: manifest.proofs_erased,
        }
    }

    /// Returns the declaration named `name`, if present.
    #[must_use]
    pub fn decl(&self, name: &str) -> Option<&Decl> {
        self.decls.get(name)
    }

    /// Computes the byte offset of a 1-based `(line, col)` in `self.src`.
    #[must_use]
    pub fn offset(&self, line: usize, col: usize) -> Option<u32> {
        let src = self.src.as_deref()?;
        if line < 1 {
            return None;
        }
        let mut cur_line = 1usize;
        let mut line_start = 0usize;
        for (i, &b) in src.iter().enumerate() {
            if cur_line == line {
                break;
            }
            if b == b'\n' {
                cur_line += 1;
                line_start = i + 1;
            }
        }
        if cur_line != line {
            return None;
        }
        Some((line_start + col.saturating_sub(1)) as u32)
    }

    /// Returns the 1-based line number of byte offset `off` in `self.src`.
    #[must_use]
    pub fn line_of(&self, off: u32) -> usize {
        match self.src.as_deref() {
            Some(src) => hi_compiler::line_col(src, off as usize).0 as usize,
            None => 0,
        }
    }

    /// Lists erased (multiplicity `0`) ghost parameters of declaration `decl`.
    #[must_use]
    pub fn ghosts(&self, decl: &Decl) -> Vec<Variable> {
        decl.params
            .iter()
            .filter(|b| b.mult == Mult::Erased)
            .map(|b| {
                Variable::new(
                    b.name.clone(),
                    "erased (multiplicity 0)",
                    term_type_text(b.ty.as_deref()),
                )
            })
            .collect()
    }

    /// Returns the elaborated type string of parameter `name` in `decl`.
    #[must_use]
    pub fn param_type(decl: Option<&Decl>, name: &str) -> String {
        let Some(d) = decl else {
            return String::new();
        };
        for b in &d.params {
            if b.name == name {
                return term_type_text(b.ty.as_deref());
            }
        }
        String::new()
    }

    /// Builds the virtual `Proof` scope: declaration contracts, proof obligations
    /// with discharge status & certificate hashes, and manifest proof chain hashes.
    #[must_use]
    pub fn proof_vars(&self, decl: Option<&Decl>) -> Vec<Variable> {
        let mut out = Vec::new();
        if let Some(d) = decl {
            for (i, c) in d.contracts.iter().enumerate() {
                let text = c
                    .formula
                    .as_ref()
                    .map_or_else(|| c.text.clone(), ToString::to_string);
                out.push(Variable::new(
                    format!("{}#{i}", c.kind),
                    text,
                    "Contract",
                ));
            }
            for o in &self.obligations {
                if !span_within(o.span, d.span) {
                    continue;
                }
                let mut status = if o.discharged {
                    if o.solver.is_empty() {
                        "discharged".to_owned()
                    } else {
                        format!("discharged by {}", o.solver)
                    }
                } else {
                    "open".to_owned()
                };
                if !o.cert_hash.is_zero() {
                    status.push_str(&format!(" (cert {})", short_hash(o.cert_hash)));
                }
                let mut name = format!("{}#{}", o.kind, o.id);
                if self.src.is_some() && o.span.file == self.source {
                    name.push_str(&format!(" (line {})", self.line_of(o.span.lo)));
                }
                out.push(Variable::new(
                    name,
                    format!("{} — {status}", o.goal),
                    "Obligation",
                ));
            }
        }
        if !self.certificate_chain_hash.is_zero() {
            out.push(Variable::new(
                "manifest.certificate_chain",
                self.certificate_chain_hash.to_string(),
                "Hash",
            ));
        }
        if !self.translation_validation_hash.is_zero() {
            out.push(Variable::new(
                "manifest.translation_validation",
                self.translation_validation_hash.to_string(),
                "Hash",
            ));
        }
        if self.proofs_erased > 0 {
            out.push(Variable::new(
                "manifest.proofs_erased",
                self.proofs_erased.to_string(),
                "Nat",
            ));
        }
        out
    }

    /// Builds the virtual `EffectRow` scope for `decl`.
    #[must_use]
    pub fn effect_vars(decl: Option<&Decl>) -> Vec<Variable> {
        let Some(d) = decl else {
            return Vec::new();
        };
        let mut out = vec![Variable::new("row", d.effect.to_string(), "EffectRow")];
        for label in &d.effect.labels {
            out.push(Variable::new(label.clone(), "in the row", "Effect"));
        }
        if !d.effect.tail.is_empty() {
            out.push(Variable::new(
                d.effect.tail.clone(),
                "row variable",
                "EffectRow",
            ));
        }
        out
    }

    /// Builds the virtual `Grade` scope: declaration grade + manifest program grade bounds.
    #[must_use]
    pub fn grade_vars(&self, decl: Option<&Decl>) -> Vec<Variable> {
        let mut out = Vec::new();
        if let Some(d) = decl {
            out.push(Variable::new("grade", d.grade.to_string(), "Grade"));
        }
        for (k, v) in &self.grades {
            out.push(Variable::new(
                format!("program.{k}"),
                format_cbor_value(v),
                "Grade",
            ));
        }
        out
    }

    /// Builds the virtual `Region` scope: lexical `NewRegion` scopes active at `(line, col)`.
    #[must_use]
    pub fn region_vars(&self, decl: Option<&Decl>, line: usize, col: usize) -> Vec<Variable> {
        let Some(d) = decl else {
            return Vec::new();
        };
        if d.span.file != self.source {
            return Vec::new();
        }
        let Some(off) = self.offset(line, col) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        if let Some(body) = d.body.as_deref() {
            self.collect_regions(body, off, &mut out);
        }
        out
    }

    fn collect_regions(&self, term: &Term, off: u32, out: &mut Vec<Variable>) {
        if term.kind == TermKind::NewRegion
            && term.span.file == self.source
            && off >= term.span.lo
            && off < term.span.hi
        {
            let lo_line = self.line_of(term.span.lo);
            let hi_line = self.line_of(term.span.hi);
            for b in &term.binds {
                out.push(Variable::new(
                    b.name.clone(),
                    format!("active (lines {lo_line}–{hi_line})"),
                    "Region",
                ));
            }
        }
        for arg in &term.args {
            self.collect_regions(arg, off, out);
        }
        for case in &term.cases {
            if let Some(body) = case.body.as_deref() {
                self.collect_regions(body, off, out);
            }
        }
    }

    /// Produces the four HILANG virtual scopes (`Proof`, `EffectRow`, `Grade`, `Region`)
    /// for declaration `decl_name` stopped at `(line, col)`.
    #[must_use]
    pub fn virtual_scopes(
        &self,
        decl_name: &str,
        line: usize,
        col: usize,
    ) -> Vec<ScopeGroup> {
        let d = self.decl(decl_name);
        vec![
            ScopeGroup {
                name: "Proof".to_owned(),
                hint: "virtual".to_owned(),
                vars: self.proof_vars(d),
            },
            ScopeGroup {
                name: "EffectRow".to_owned(),
                hint: "virtual".to_owned(),
                vars: Self::effect_vars(d),
            },
            ScopeGroup {
                name: "Grade".to_owned(),
                hint: "virtual".to_owned(),
                vars: self.grade_vars(d),
            },
            ScopeGroup {
                name: "Region".to_owned(),
                hint: "virtual".to_owned(),
                vars: self.region_vars(d, line, col),
            },
        ]
    }
}

/// Returns empty placeholder virtual scopes when a binary lacks a HILANG manifest.
#[must_use]
pub fn empty_virtual_scopes() -> Vec<ScopeGroup> {
    vec![
        ScopeGroup {
            name: "Proof".to_owned(),
            hint: "virtual".to_owned(),
            vars: Vec::new(),
        },
        ScopeGroup {
            name: "EffectRow".to_owned(),
            hint: "virtual".to_owned(),
            vars: Vec::new(),
        },
        ScopeGroup {
            name: "Grade".to_owned(),
            hint: "virtual".to_owned(),
            vars: Vec::new(),
        },
        ScopeGroup {
            name: "Region".to_owned(),
            hint: "virtual".to_owned(),
            vars: Vec::new(),
        },
    ]
}

fn span_within(inner: Span, outer: Span) -> bool {
    inner.file == outer.file && inner.lo >= outer.lo && inner.lo <= outer.hi
}

fn term_type_text(t: Option<&Term>) -> String {
    t.map_or_else(String::new, ToString::to_string)
}

fn short_hash(h: Hash) -> String {
    let s = h.to_string();
    s.chars().take(16).collect()
}

fn format_cbor_value(v: &CborValue) -> String {
    match v {
        CborValue::Uint(n) => n.to_string(),
        CborValue::NegInt(n) => n.to_string(),
        CborValue::Float(x) => x.to_string(),
        CborValue::Bool(b) => b.to_string(),
        CborValue::Null => "null".to_owned(),
        CborValue::Text(s) => s.clone(),
        CborValue::Bytes(b) => hex_prefix(b),
        CborValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(format_cbor_value).collect();
            format!("[{}]", parts.join(", "))
        }
        CborValue::Map(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, val)| format!("{}: {}", format_cbor_value(k), format_cbor_value(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn hex_prefix(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2 + 2);
    s.push_str("0x");
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Canonicalizes `path` via `fs::canonicalize`, falling back to `std::path::absolute`.
#[must_use]
pub fn canonical_path_string(path: &Path) -> String {
    std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .map_or_else(
            |_| path.to_string_lossy().into_owned(),
            |p| p.to_string_lossy().into_owned(),
        )
}

/// Checks if two filesystem paths refer to the same canonical or absolute location.
#[must_use]
pub fn same_path(a: &Path, b: &Path) -> bool {
    let ca = std::fs::canonicalize(a)
        .or_else(|_| std::path::absolute(a))
        .ok();
    let cb = std::fs::canonicalize(b)
        .or_else(|_| std::path::absolute(b))
        .ok();
    matches!((ca, cb), (Some(x), Some(y)) if x == y)
}
