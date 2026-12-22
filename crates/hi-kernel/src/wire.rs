//! Canonical RFC 8949 §4.2.1 CBOR encoder and strict streaming decoder for CORE `ModuleData`.
//!
//! Wire keys match the canonical Go/Rust HILANG schema byte-for-byte (shorter text keys first,
//! then bytewise lexicographical). Decoding rejects non-canonical integers/floats, indefinite
//! lengths, unsorted/duplicate/unknown keys, invalid discriminants, half-laws, and trailing bytes.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use hi_base::{GradeOp, Mult, NodeId, Span};
use hi_hash::{CborEncoder, CborReader, Hash, cbor_key_cmp};

use crate::ast::{
    Binding, Case, Certificate, Clause, CompOp, Contract, CoreDiagnostic, Ctor, Decl, Field,
    Formula, Grade, KernelError, LinExpr, LogicOp, ModuleData, Obligation, Op, Pattern,
    PatternKind, Proof, ProofKind, Row, Term, TermKind,
};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Encodes `ModuleData` into its canonical RFC 8949 CBOR byte payload.
pub fn encode_module_data(md: &ModuleData) -> Vec<u8> {
    let mut enc = CborEncoder::with_capacity(1024);
    enc_module(&mut enc, md);
    enc.into_vec()
}

/// Decodes a canonical CBOR `ModuleData` payload strictly.
pub fn decode_module_data(data: &[u8]) -> Result<ModuleData, KernelError> {
    let mut r = CborReader::new(data);
    let md = dec_module(&mut r)?;
    r.finish()?;
    Ok(md)
}

/// Encodes a `Certificate` into its canonical CBOR bytes.
pub fn encode_certificate(c: &Certificate) -> Vec<u8> {
    let mut enc = CborEncoder::with_capacity(256);
    enc_certificate(&mut enc, Some(c));
    enc.into_vec()
}

/// Content address (BLAKE2b-256) of the canonical CBOR encoding of `c`.
pub fn certificate_hash(c: &Certificate) -> Hash {
    Hash::from_cbor(|e| enc_certificate(e, Some(c)))
}

// ---------------------------------------------------------------------------
// Canonical Encoder (all fixed map keys are pre-sorted in RFC 8949 order)
// ---------------------------------------------------------------------------

fn enc_module(e: &mut CborEncoder, md: &ModuleData) {
    // 5: decls, spans; 6: erased, module, source; 7: version;
    // 11: diagnostics, obligations; 12: certificates
    e.map(9);
    e.text("decls");
    e.array(md.decls.len());
    for d in &md.decls {
        enc_decl(e, d);
    }
    e.text("spans");
    e.array(md.spans.len());
    for s in &md.spans {
        enc_span(e, s);
    }
    e.text("erased");
    e.uint(md.proofs_erased);
    e.text("module");
    e.text(&md.module);
    e.text("source");
    e.hash(&md.source);
    e.text("version");
    e.uint(md.version);
    e.text("diagnostics");
    e.array(md.diagnostics.len());
    for d in &md.diagnostics {
        e.map(3);
        e.text("code");
        e.text(&d.code);
        e.text("span");
        enc_span(e, &d.span);
        e.text("message");
        e.text(&d.message);
    }
    e.text("obligations");
    e.array(md.obligations.len());
    for o in &md.obligations {
        enc_obligation(e, o);
    }
    e.text("certificates");
    e.array(md.certificates.len());
    for c in &md.certificates {
        enc_certificate(e, Some(c));
    }
}

fn enc_decl(e: &mut CborEncoder, d: &Decl) {
    let has_law = d.law_lhs.is_some() || d.law_rhs.is_some();
    e.map(if has_law { 22 } else { 20 });
    e.text("ops");
    e.array(d.ops.len());
    for o in &d.ops {
        enc_sig(e, &o.name, o.ty.as_deref(), &o.span);
    }
    e.text("body");
    enc_term_opt(e, d.body.as_deref());
    e.text("kind");
    e.text(&d.kind);
    e.text("name");
    e.text(&d.name);
    e.text("span");
    enc_span(e, &d.span);
    e.text("ctors");
    e.array(d.ctors.len());
    for c in &d.ctors {
        enc_sig(e, &c.name, c.ty.as_deref(), &c.span);
    }
    e.text("grade");
    enc_grade_opt(e, Some(&d.grade));
    e.text("proof");
    enc_proof_opt(e, d.proof.as_deref());
    e.text("effect");
    enc_row(e, &d.effect);
    e.text("fields");
    e.array(d.fields.len());
    for f in &d.fields {
        enc_sig(e, &f.name, f.ty.as_deref(), &f.span);
    }
    e.text("metric");
    enc_term_opt(e, d.metric.as_deref());
    e.text("params");
    enc_bindings(e, &d.params);
    e.text("result");
    enc_term_opt(e, d.result.as_deref());
    e.text("solver");
    e.text(&d.solver);
    e.text("clauses");
    e.array(d.clauses.len());
    for c in &d.clauses {
        e.map(4);
        e.text("body");
        enc_term_opt(e, c.body.as_deref());
        e.text("name");
        e.text(&c.name);
        e.text("span");
        enc_span(e, &c.span);
        e.text("patterns");
        e.array(c.patterns.len());
        for p in &c.patterns {
            enc_pattern_opt(e, p.as_ref());
        }
    }
    if has_law {
        e.text("law_lhs");
        enc_term_opt(e, d.law_lhs.as_deref());
        e.text("law_rhs");
        enc_term_opt(e, d.law_rhs.as_deref());
    }
    e.text("contracts");
    e.array(d.contracts.len());
    for c in &d.contracts {
        enc_contract(e, c);
    }
    e.text("modifiers");
    enc_texts(e, &d.modifiers);
    e.text("attributes");
    enc_texts(e, &d.attributes);
    e.text("proof_budget");
    e.uint(d.proof_budget);
    e.text("decrease_proof");
    enc_proof_opt(e, d.decrease_proof.as_deref());
}

fn enc_sig(e: &mut CborEncoder, name: &str, ty: Option<&Term>, span: &Span) {
    e.map(3);
    e.text("name");
    e.text(name);
    e.text("span");
    enc_span(e, span);
    e.text("type");
    enc_term_opt(e, ty);
}

fn enc_contract(e: &mut CborEncoder, c: &Contract) {
    e.map(7);
    e.text("kind");
    e.text(&c.kind);
    e.text("span");
    enc_span(e, &c.span);
    e.text("term");
    enc_term_opt(e, c.term.as_deref());
    e.text("text");
    e.text(&c.text);
    e.text("grade");
    enc_grade_opt(e, c.grade.as_ref());
    e.text("values");
    enc_texts(e, &c.values);
    e.text("formula");
    enc_formula_opt(e, c.formula.as_ref());
}

fn enc_span(e: &mut CborEncoder, s: &Span) {
    e.map(3);
    e.text("hi");
    e.uint(s.hi as u64);
    e.text("lo");
    e.uint(s.lo as u64);
    e.text("file");
    e.hash(&s.file);
}

fn enc_row(e: &mut CborEncoder, r: &Row) {
    e.map(3);
    e.text("tail");
    e.text(&r.tail);
    e.text("closed");
    e.bool(r.closed);
    e.text("labels");
    enc_texts(e, &r.labels);
}

fn enc_texts(e: &mut CborEncoder, values: &[String]) {
    e.array(values.len());
    for s in values {
        e.text(s);
    }
}

fn enc_term_opt(e: &mut CborEncoder, t: Option<&Term>) {
    let Some(t) = t else {
        e.null();
        return;
    };
    e.map(17);
    e.text("id");
    e.uint(t.id.0);
    e.text("args");
    e.array(t.args.len());
    for a in &t.args {
        enc_term_opt(e, Some(a));
    }
    e.text("kind");
    e.uint(t.kind as u64);
    e.text("mult");
    e.uint(t.mult as u64);
    e.text("name");
    e.text(&t.name);
    e.text("span");
    enc_span(e, &t.span);
    e.text("text");
    e.text(&t.text);
    e.text("type");
    enc_term_opt(e, t.ty.as_deref());
    e.text("binds");
    enc_bindings(e, &t.binds);
    e.text("cases");
    e.array(t.cases.len());
    for c in &t.cases {
        e.map(3);
        e.text("body");
        enc_term_opt(e, c.body.as_deref());
        e.text("span");
        enc_span(e, &c.span);
        e.text("pattern");
        enc_pattern_opt(e, c.pattern.as_ref());
    }
    e.text("grade");
    enc_grade_opt(e, Some(&t.grade));
    e.text("proof");
    enc_proof_opt(e, t.proof.as_deref());
    e.text("value");
    e.uint(t.value);
    e.text("effect");
    enc_row(e, &t.effect);
    e.text("formula");
    enc_formula_opt(e, t.formula.as_ref());
    e.text("pattern");
    enc_pattern_opt(e, t.pattern.as_ref());
    e.text("universe");
    e.uint(t.universe as u64);
}

fn enc_bindings(e: &mut CborEncoder, bindings: &[Binding]) {
    e.array(bindings.len());
    for b in bindings {
        e.map(6);
        e.text("mult");
        e.uint(b.mult as u64);
        e.text("name");
        e.text(&b.name);
        e.text("span");
        enc_span(e, &b.span);
        e.text("type");
        enc_term_opt(e, b.ty.as_deref());
        e.text("implicit");
        e.bool(b.implicit);
        e.text("instance");
        e.bool(b.instance);
    }
}

fn enc_pattern_opt(e: &mut CborEncoder, p: Option<&Pattern>) {
    let Some(p) = p else {
        e.null();
        return;
    };
    e.map(6);
    e.text("lit");
    e.text(&p.lit);
    e.text("args");
    e.array(p.args.len());
    for a in &p.args {
        enc_pattern_opt(e, Some(a));
    }
    e.text("kind");
    e.uint(p.kind as u64);
    e.text("name");
    e.text(&p.name);
    e.text("span");
    enc_span(e, &p.span);
    e.text("implicit");
    e.uint(p.implicit as u64);
}

fn enc_grade_opt(e: &mut CborEncoder, g: Option<&Grade>) {
    let Some(g) = g else {
        e.null();
        return;
    };
    e.map(5);
    e.text("op");
    e.uint(g.op as u64);
    e.text("args");
    e.array(g.args.len());
    for a in &g.args {
        enc_grade_opt(e, Some(a));
    }
    e.text("name");
    e.text(&g.name);
    e.text("text");
    e.text(&g.text);
    e.text("value");
    e.uint(g.value);
}

fn enc_lin_opt(e: &mut CborEncoder, l: Option<&LinExpr>) {
    let Some(l) = l else {
        e.null();
        return;
    };
    e.map(3);
    e.text("coeff");
    let mut keys: Vec<&str> = l.coeff.keys().map(String::as_str).collect();
    keys.sort_by(|a, b| cbor_key_cmp(a, b));
    e.map(keys.len());
    for k in keys {
        e.text(k);
        e.int(l.coeff[k]);
    }
    e.text("const");
    e.int(l.const_val);
    e.text("terms");
    e.array(l.terms.len());
    for t in &l.terms {
        enc_term_opt(e, Some(t));
    }
}

fn enc_formula_opt(e: &mut CborEncoder, f: Option<&Formula>) {
    let Some(f) = f else {
        e.null();
        return;
    };
    e.map(8);
    e.text("var");
    e.text(&f.var);
    e.text("args");
    e.array(f.args.len());
    for a in &f.args {
        enc_formula_opt(e, Some(a));
    }
    e.text("comp");
    e.uint(f.comp as u64);
    e.text("kind");
    e.uint(f.kind as u64);
    e.text("left");
    enc_lin_opt(e, f.left.as_ref());
    e.text("span");
    enc_span(e, &f.span);
    e.text("text");
    e.text(&f.text);
    e.text("right");
    enc_lin_opt(e, f.right.as_ref());
}

fn enc_proof_opt(e: &mut CborEncoder, p: Option<&Proof>) {
    let Some(p) = p else {
        e.null();
        return;
    };
    e.map(7);
    e.text("args");
    e.array(p.args.len());
    for a in &p.args {
        enc_proof_opt(e, Some(a));
    }
    e.text("cert");
    enc_certificate(e, p.cert.as_deref());
    e.text("goal");
    e.text(&p.goal);
    e.text("kind");
    e.uint(p.kind as u64);
    e.text("span");
    enc_span(e, &p.span);
    e.text("tactic");
    e.text(&p.tactic);
    e.text("formula");
    e.text(&p.formula);
}

fn enc_certificate(e: &mut CborEncoder, c: Option<&Certificate>) {
    let Some(c) = c else {
        e.null();
        return;
    };
    e.map(7);
    e.text("env");
    e.hash(&c.env_digest);
    e.text("goal");
    e.hash(&c.goal);
    e.text("proof");
    e.bytes(&c.proof);
    e.text("solver");
    e.text(&c.solver);
    e.text("source");
    e.hash(&c.source);
    e.text("checker");
    e.text(&c.checker);
    e.text("version");
    e.uint(c.version);
}

fn enc_obligation(e: &mut CborEncoder, o: &Obligation) {
    e.map(9);
    e.text("id");
    e.uint(o.id);
    e.text("cert");
    e.hash(&o.cert_hash);
    e.text("goal");
    e.text(&o.goal);
    e.text("kind");
    e.text(&o.kind);
    e.text("span");
    enc_span(e, &o.span);
    e.text("solver");
    e.text(&o.solver);
    e.text("formula");
    enc_formula_opt(e, o.formula.as_ref());
    e.text("discharged");
    e.bool(o.discharged);
    e.text("assumptions");
    enc_texts(e, &o.assumptions);
}

// ---------------------------------------------------------------------------
// Strict Streaming Canonical Decoder
// ---------------------------------------------------------------------------

/// Iterates over a CBOR text-keyed map while enforcing strict RFC 8949 key order.
fn read_text_map<'a>(
    r: &mut CborReader<'a>,
    what: &str,
    mut on_entry: impl FnMut(&'a str, &mut CborReader<'a>) -> Result<(), KernelError>,
) -> Result<usize, KernelError> {
    let len = r.read_map_len()?;
    let mut prev: Option<&'a str> = None;
    for _ in 0..len {
        let key = r.read_text()?;
        if let Some(p) = prev
            && cbor_key_cmp(p, key) != Ordering::Less
        {
            return Err(KernelError::wire(format!(
                "{what}: map keys out of canonical order ({p:?} before {key:?})"
            )));
        }
        prev = Some(key);
        on_entry(key, r)?;
    }
    Ok(len)
}

fn dec_texts(r: &mut CborReader<'_>) -> Result<Vec<String>, KernelError> {
    let len = r.read_array_len()?;
    let mut out = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        out.push(r.read_text()?.to_string());
    }
    Ok(out)
}

fn dec_span(r: &mut CborReader<'_>) -> Result<Span, KernelError> {
    let mut s = Span::ZERO;
    let mut seen = 0u8;
    read_text_map(r, "span", |k, r| {
        match k {
            "hi" => {
                s.hi = u32::try_from(r.read_uint()?)
                    .map_err(|_| KernelError::wire("span.hi out of u32 range"))?;
                seen |= 1;
            }
            "lo" => {
                s.lo = u32::try_from(r.read_uint()?)
                    .map_err(|_| KernelError::wire("span.lo out of u32 range"))?;
                seen |= 2;
            }
            "file" => {
                s.file = r.read_hash()?;
                seen |= 4;
            }
            _ => return Err(KernelError::wire(format!("span: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 7 {
        return Err(KernelError::wire("span: missing required field"));
    }
    Ok(s)
}

fn dec_row(r: &mut CborReader<'_>) -> Result<Row, KernelError> {
    let mut row = Row::default();
    let mut seen = 0u8;
    read_text_map(r, "row", |k, r| {
        match k {
            "tail" => {
                row.tail = r.read_text()?.to_string();
                seen |= 1;
            }
            "closed" => {
                row.closed = r.read_bool()?;
                seen |= 2;
            }
            "labels" => {
                row.labels = dec_texts(r)?;
                seen |= 4;
            }
            _ => return Err(KernelError::wire(format!("row: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 7 {
        return Err(KernelError::wire("row: missing required field"));
    }
    Ok(row)
}

fn dec_grade_opt(r: &mut CborReader<'_>) -> Result<Option<Grade>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut g = Grade::default();
    let mut seen = 0u8;
    read_text_map(r, "grade", |k, r| {
        match k {
            "op" => {
                let raw = r.read_uint()?;
                let op = u8::try_from(raw)
                    .ok()
                    .and_then(GradeOp::from_u8)
                    .ok_or_else(|| KernelError::wire(format!("invalid GradeOp {raw}")))?;
                g.op = op;
                seen |= 1;
            }
            "args" => {
                let len = r.read_array_len()?;
                g.args = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let a = dec_grade_opt(r)?
                        .ok_or_else(|| KernelError::wire("null grade argument"))?;
                    g.args.push(a);
                }
                seen |= 2;
            }
            "name" => {
                g.name = r.read_text()?.to_string();
                seen |= 4;
            }
            "text" => {
                g.text = r.read_text()?.to_string();
                seen |= 8;
            }
            "value" => {
                g.value = r.read_uint()?;
                seen |= 16;
            }
            _ => return Err(KernelError::wire(format!("grade: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 31 {
        return Err(KernelError::wire("grade: missing required field"));
    }
    Ok(Some(g))
}

fn dec_lin_opt(r: &mut CborReader<'_>) -> Result<Option<LinExpr>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut l = LinExpr::default();
    let mut seen = 0u8;
    read_text_map(r, "lin_expr", |k, r| {
        match k {
            "coeff" => {
                let mut coeff = BTreeMap::new();
                read_text_map(r, "lin_expr.coeff", |ck, r| {
                    coeff.insert(ck.to_string(), r.read_int()?);
                    Ok(())
                })?;
                l.coeff = coeff;
                seen |= 1;
            }
            "const" => {
                l.const_val = r.read_int()?;
                seen |= 2;
            }
            "terms" => {
                let len = r.read_array_len()?;
                l.terms = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    if let Some(t) = dec_term_opt(r)? {
                        l.terms.push(t);
                    }
                }
                seen |= 4;
            }
            _ => return Err(KernelError::wire(format!("lin_expr: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 7 {
        return Err(KernelError::wire("lin_expr: missing required field"));
    }
    Ok(Some(l))
}

fn dec_formula_opt(r: &mut CborReader<'_>) -> Result<Option<Formula>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut f = Formula::default();
    let mut seen = 0u8;
    read_text_map(r, "formula", |k, r| {
        match k {
            "var" => {
                f.var = r.read_text()?.to_string();
                seen |= 1;
            }
            "args" => {
                let len = r.read_array_len()?;
                f.args = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let a = dec_formula_opt(r)?
                        .ok_or_else(|| KernelError::wire("null formula arg"))?;
                    f.args.push(a);
                }
                seen |= 2;
            }
            "comp" => {
                let v = r.read_uint()?;
                f.comp = CompOp::from_u64(v)
                    .ok_or_else(|| KernelError::wire(format!("invalid CompOp {v}")))?;
                seen |= 4;
            }
            "kind" => {
                let v = r.read_uint()?;
                f.kind = LogicOp::from_u64(v)
                    .ok_or_else(|| KernelError::wire(format!("invalid LogicOp {v}")))?;
                seen |= 8;
            }
            "left" => {
                f.left = dec_lin_opt(r)?;
                seen |= 16;
            }
            "span" => {
                f.span = dec_span(r)?;
                seen |= 32;
            }
            "text" => {
                f.text = r.read_text()?.to_string();
                seen |= 64;
            }
            "right" => {
                f.right = dec_lin_opt(r)?;
                seen |= 128;
            }
            _ => return Err(KernelError::wire(format!("formula: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 255 {
        return Err(KernelError::wire("formula: missing required field"));
    }
    Ok(Some(f))
}

fn dec_certificate_opt(r: &mut CborReader<'_>) -> Result<Option<Certificate>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut c = Certificate::default();
    let mut seen = 0u8;
    read_text_map(r, "certificate", |k, r| {
        match k {
            "env" => {
                c.env_digest = r.read_hash()?;
                seen |= 1;
            }
            "goal" => {
                c.goal = r.read_hash()?;
                seen |= 2;
            }
            "proof" => {
                c.proof = r.read_bytes()?.to_vec();
                seen |= 4;
            }
            "solver" => {
                c.solver = r.read_text()?.to_string();
                seen |= 8;
            }
            "source" => {
                c.source = r.read_hash()?;
                seen |= 16;
            }
            "checker" => {
                c.checker = r.read_text()?.to_string();
                seen |= 32;
            }
            "version" => {
                c.version = r.read_uint()?;
                seen |= 64;
            }
            _ => return Err(KernelError::wire(format!("certificate: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 127 {
        return Err(KernelError::wire("certificate: missing required field"));
    }
    Ok(Some(c))
}

fn dec_proof_opt(r: &mut CborReader<'_>) -> Result<Option<Proof>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut p = Proof::default();
    let mut seen = 0u8;
    read_text_map(r, "proof", |k, r| {
        match k {
            "args" => {
                let len = r.read_array_len()?;
                p.args = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let a = dec_proof_opt(r)?
                        .ok_or_else(|| KernelError::wire("null proof arg"))?;
                    p.args.push(a);
                }
                seen |= 1;
            }
            "cert" => {
                p.cert = dec_certificate_opt(r)?.map(Box::new);
                seen |= 2;
            }
            "goal" => {
                p.goal = r.read_text()?.to_string();
                seen |= 4;
            }
            "kind" => {
                let v = r.read_uint()?;
                p.kind = ProofKind::from_u64(v)
                    .ok_or_else(|| KernelError::wire(format!("invalid ProofKind {v}")))?;
                seen |= 8;
            }
            "span" => {
                p.span = dec_span(r)?;
                seen |= 16;
            }
            "tactic" => {
                p.tactic = r.read_text()?.to_string();
                seen |= 32;
            }
            "formula" => {
                p.formula = r.read_text()?.to_string();
                seen |= 64;
            }
            _ => return Err(KernelError::wire(format!("proof: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 127 {
        return Err(KernelError::wire("proof: missing required field"));
    }
    Ok(Some(p))
}

fn dec_pattern_opt(r: &mut CborReader<'_>) -> Result<Option<Pattern>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut p = Pattern::default();
    let mut seen = 0u8;
    read_text_map(r, "pattern", |k, r| {
        match k {
            "lit" => {
                p.lit = r.read_text()?.to_string();
                seen |= 1;
            }
            "args" => {
                let len = r.read_array_len()?;
                p.args = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let a = dec_pattern_opt(r)?
                        .ok_or_else(|| KernelError::wire("null pattern arg"))?;
                    p.args.push(a);
                }
                seen |= 2;
            }
            "kind" => {
                let v = r.read_uint()?;
                p.kind = PatternKind::from_u64(v)
                    .ok_or_else(|| KernelError::wire(format!("invalid PatternKind {v}")))?;
                seen |= 4;
            }
            "name" => {
                p.name = r.read_text()?.to_string();
                seen |= 8;
            }
            "span" => {
                p.span = dec_span(r)?;
                seen |= 16;
            }
            "implicit" => {
                p.implicit = usize::try_from(r.read_uint()?)
                    .map_err(|_| KernelError::wire("pattern.implicit overflow"))?;
                seen |= 32;
            }
            _ => return Err(KernelError::wire(format!("pattern: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 63 {
        return Err(KernelError::wire("pattern: missing required field"));
    }
    Ok(Some(p))
}

fn dec_bindings(r: &mut CborReader<'_>) -> Result<Vec<Binding>, KernelError> {
    let len = r.read_array_len()?;
    let mut out = Vec::with_capacity(len.min(64));
    for _ in 0..len {
        if r.is_null() {
            r.read_null()?;
            out.push(Binding::default());
            continue;
        }
        let mut b = Binding::default();
        let mut seen = 0u8;
        read_text_map(r, "binding", |k, r| {
            match k {
                "mult" => {
                    let v = r.read_uint()?;
                    b.mult = u8::try_from(v)
                        .ok()
                        .and_then(Mult::from_u8)
                        .ok_or_else(|| KernelError::wire(format!("invalid Mult {v}")))?;
                    seen |= 1;
                }
                "name" => {
                    b.name = r.read_text()?.to_string();
                    seen |= 2;
                }
                "span" => {
                    b.span = dec_span(r)?;
                    seen |= 4;
                }
                "type" => {
                    b.ty = dec_term_opt(r)?.map(Box::new);
                    seen |= 8;
                }
                "implicit" => {
                    b.implicit = r.read_bool()?;
                    seen |= 16;
                }
                "instance" => {
                    b.instance = r.read_bool()?;
                    seen |= 32;
                }
                _ => return Err(KernelError::wire(format!("binding: unknown key {k:?}"))),
            }
            Ok(())
        })?;
        if seen != 63 {
            return Err(KernelError::wire("binding: missing required field"));
        }
        out.push(b);
    }
    Ok(out)
}

fn dec_term_opt(r: &mut CborReader<'_>) -> Result<Option<Term>, KernelError> {
    if r.is_null() {
        r.read_null()?;
        return Ok(None);
    }
    let mut t = Term::default();
    let mut seen = 0u32;
    read_text_map(r, "term", |k, r| {
        match k {
            "id" => {
                t.id = NodeId(r.read_uint()?);
                seen |= 1 << 0;
            }
            "args" => {
                let len = r.read_array_len()?;
                t.args = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let a = dec_term_opt(r)?
                        .ok_or_else(|| KernelError::wire("null term arg"))?;
                    t.args.push(a);
                }
                seen |= 1 << 1;
            }
            "kind" => {
                let v = r.read_uint()?;
                t.kind = TermKind::from_u64(v)
                    .ok_or_else(|| KernelError::wire(format!("invalid TermKind {v}")))?;
                seen |= 1 << 2;
            }
            "mult" => {
                let v = r.read_uint()?;
                t.mult = u8::try_from(v)
                    .ok()
                    .and_then(Mult::from_u8)
                    .ok_or_else(|| KernelError::wire(format!("invalid Mult {v}")))?;
                seen |= 1 << 3;
            }
            "name" => {
                t.name = r.read_text()?.to_string();
                seen |= 1 << 4;
            }
            "span" => {
                t.span = dec_span(r)?;
                seen |= 1 << 5;
            }
            "text" => {
                t.text = r.read_text()?.to_string();
                seen |= 1 << 6;
            }
            "type" => {
                t.ty = dec_term_opt(r)?.map(Box::new);
                seen |= 1 << 7;
            }
            "binds" => {
                t.binds = dec_bindings(r)?;
                seen |= 1 << 8;
            }
            "cases" => {
                let len = r.read_array_len()?;
                t.cases = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let mut c = Case::default();
                    let mut cseen = 0u8;
                    read_text_map(r, "case", |ck, r| {
                        match ck {
                            "body" => {
                                c.body = dec_term_opt(r)?.map(Box::new);
                                cseen |= 1;
                            }
                            "span" => {
                                c.span = dec_span(r)?;
                                cseen |= 2;
                            }
                            "pattern" => {
                                c.pattern = dec_pattern_opt(r)?;
                                cseen |= 4;
                            }
                            _ => return Err(KernelError::wire(format!("case: unknown key {ck:?}"))),
                        }
                        Ok(())
                    })?;
                    if cseen != 7 {
                        return Err(KernelError::wire("case: missing required field"));
                    }
                    t.cases.push(c);
                }
                seen |= 1 << 9;
            }
            "grade" => {
                t.grade = dec_grade_opt(r)?.unwrap_or_default();
                seen |= 1 << 10;
            }
            "proof" => {
                t.proof = dec_proof_opt(r)?.map(Box::new);
                seen |= 1 << 11;
            }
            "value" => {
                t.value = r.read_uint()?;
                seen |= 1 << 12;
            }
            "effect" => {
                t.effect = dec_row(r)?;
                seen |= 1 << 13;
            }
            "formula" => {
                t.formula = dec_formula_opt(r)?;
                seen |= 1 << 14;
            }
            "pattern" => {
                t.pattern = dec_pattern_opt(r)?;
                seen |= 1 << 15;
            }
            "universe" => {
                t.universe = u32::try_from(r.read_uint()?)
                    .map_err(|_| KernelError::wire("term.universe out of u32 range"))?;
                seen |= 1 << 16;
            }
            _ => return Err(KernelError::wire(format!("term: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != (1 << 17) - 1 {
        return Err(KernelError::wire("term: missing required field"));
    }
    Ok(Some(t))
}

fn dec_sig(r: &mut CborReader<'_>) -> Result<(String, Option<Box<Term>>, Span), KernelError> {
    let mut name = String::new();
    let mut ty = None;
    let mut span = Span::ZERO;
    let mut seen = 0u8;
    read_text_map(r, "signature", |k, r| {
        match k {
            "name" => {
                name = r.read_text()?.to_string();
                seen |= 1;
            }
            "span" => {
                span = dec_span(r)?;
                seen |= 2;
            }
            "type" => {
                ty = dec_term_opt(r)?.map(Box::new);
                seen |= 4;
            }
            _ => return Err(KernelError::wire(format!("signature: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 7 {
        return Err(KernelError::wire("signature: missing required field"));
    }
    Ok((name, ty, span))
}

fn dec_contract(r: &mut CborReader<'_>) -> Result<Contract, KernelError> {
    let mut c = Contract::default();
    let mut seen = 0u8;
    read_text_map(r, "contract", |k, r| {
        match k {
            "kind" => {
                c.kind = r.read_text()?.to_string();
                seen |= 1;
            }
            "span" => {
                c.span = dec_span(r)?;
                seen |= 2;
            }
            "term" => {
                c.term = dec_term_opt(r)?.map(Box::new);
                seen |= 4;
            }
            "text" => {
                c.text = r.read_text()?.to_string();
                seen |= 8;
            }
            "grade" => {
                c.grade = dec_grade_opt(r)?;
                seen |= 16;
            }
            "values" => {
                c.values = dec_texts(r)?;
                seen |= 32;
            }
            "formula" => {
                c.formula = dec_formula_opt(r)?;
                seen |= 64;
            }
            _ => return Err(KernelError::wire(format!("contract: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != 127 {
        return Err(KernelError::wire("contract: missing required field"));
    }
    Ok(c)
}

fn dec_decl(r: &mut CborReader<'_>) -> Result<Decl, KernelError> {
    let mut d = Decl::default();
    let mut seen = 0u32;
    let mut law_seen = 0u8;
    read_text_map(r, "decl", |k, r| {
        match k {
            "ops" => {
                let len = r.read_array_len()?;
                d.ops = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let (name, ty, span) = dec_sig(r)?;
                    d.ops.push(Op { name, ty, span });
                }
                seen |= 1 << 0;
            }
            "body" => {
                d.body = dec_term_opt(r)?.map(Box::new);
                seen |= 1 << 1;
            }
            "kind" => {
                d.kind = r.read_text()?.to_string();
                seen |= 1 << 2;
            }
            "name" => {
                d.name = r.read_text()?.to_string();
                seen |= 1 << 3;
            }
            "span" => {
                d.span = dec_span(r)?;
                seen |= 1 << 4;
            }
            "ctors" => {
                let len = r.read_array_len()?;
                d.ctors = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let (name, ty, span) = dec_sig(r)?;
                    d.ctors.push(Ctor { name, ty, span });
                }
                seen |= 1 << 5;
            }
            "grade" => {
                d.grade = dec_grade_opt(r)?.unwrap_or_default();
                seen |= 1 << 6;
            }
            "proof" => {
                d.proof = dec_proof_opt(r)?.map(Box::new);
                seen |= 1 << 7;
            }
            "effect" => {
                d.effect = dec_row(r)?;
                seen |= 1 << 8;
            }
            "fields" => {
                let len = r.read_array_len()?;
                d.fields = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let (name, ty, span) = dec_sig(r)?;
                    d.fields.push(Field { name, ty, span });
                }
                seen |= 1 << 9;
            }
            "metric" => {
                d.metric = dec_term_opt(r)?.map(Box::new);
                seen |= 1 << 10;
            }
            "params" => {
                d.params = dec_bindings(r)?;
                seen |= 1 << 11;
            }
            "result" => {
                d.result = dec_term_opt(r)?.map(Box::new);
                seen |= 1 << 12;
            }
            "solver" => {
                d.solver = r.read_text()?.to_string();
                seen |= 1 << 13;
            }
            "clauses" => {
                let len = r.read_array_len()?;
                d.clauses = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    let mut c = Clause::default();
                    let mut cseen = 0u8;
                    read_text_map(r, "clause", |ck, r| {
                        match ck {
                            "body" => {
                                c.body = dec_term_opt(r)?.map(Box::new);
                                cseen |= 1;
                            }
                            "name" => {
                                c.name = r.read_text()?.to_string();
                                cseen |= 2;
                            }
                            "span" => {
                                c.span = dec_span(r)?;
                                cseen |= 4;
                            }
                            "patterns" => {
                                let plen = r.read_array_len()?;
                                c.patterns = Vec::with_capacity(plen.min(64));
                                for _ in 0..plen {
                                    c.patterns.push(dec_pattern_opt(r)?);
                                }
                                cseen |= 8;
                            }
                            _ => {
                                return Err(KernelError::wire(format!(
                                    "clause: unknown key {ck:?}"
                                )));
                            }
                        }
                        Ok(())
                    })?;
                    if cseen != 15 {
                        return Err(KernelError::wire("clause: missing required field"));
                    }
                    d.clauses.push(c);
                }
                seen |= 1 << 14;
            }
            "law_lhs" => {
                d.law_lhs = dec_term_opt(r)?.map(Box::new);
                law_seen |= 1;
            }
            "law_rhs" => {
                d.law_rhs = dec_term_opt(r)?.map(Box::new);
                law_seen |= 2;
            }
            "contracts" => {
                let len = r.read_array_len()?;
                d.contracts = Vec::with_capacity(len.min(64));
                for _ in 0..len {
                    d.contracts.push(dec_contract(r)?);
                }
                seen |= 1 << 15;
            }
            "modifiers" => {
                d.modifiers = dec_texts(r)?;
                seen |= 1 << 16;
            }
            "attributes" => {
                d.attributes = dec_texts(r)?;
                seen |= 1 << 17;
            }
            "proof_budget" => {
                d.proof_budget = r.read_uint()?;
                seen |= 1 << 18;
            }
            "decrease_proof" => {
                d.decrease_proof = dec_proof_opt(r)?.map(Box::new);
                seen |= 1 << 19;
            }
            _ => return Err(KernelError::wire(format!("decl: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != (1 << 20) - 1 {
        return Err(KernelError::wire("decl: missing required field"));
    }
    if law_seen != 0 && (d.law_lhs.is_none() || d.law_rhs.is_none()) {
        return Err(KernelError::wire(
            "decl: law_lhs and law_rhs must both be non-null when present",
        ));
    }
    Ok(d)
}

fn dec_obligation(r: &mut CborReader<'_>) -> Result<Obligation, KernelError> {
    let mut o = Obligation::default();
    let mut seen = 0u16;
    read_text_map(r, "obligation", |k, r| {
        match k {
            "id" => {
                o.id = r.read_uint()?;
                seen |= 1 << 0;
            }
            "cert" => {
                o.cert_hash = r.read_hash()?;
                seen |= 1 << 1;
            }
            "goal" => {
                o.goal = r.read_text()?.to_string();
                seen |= 1 << 2;
            }
            "kind" => {
                o.kind = r.read_text()?.to_string();
                seen |= 1 << 3;
            }
            "span" => {
                o.span = dec_span(r)?;
                seen |= 1 << 4;
            }
            "solver" => {
                o.solver = r.read_text()?.to_string();
                seen |= 1 << 5;
            }
            "formula" => {
                o.formula = dec_formula_opt(r)?;
                seen |= 1 << 6;
            }
            "discharged" => {
                o.discharged = r.read_bool()?;
                seen |= 1 << 7;
            }
            "assumptions" => {
                o.assumptions = dec_texts(r)?;
                seen |= 1 << 8;
            }
            _ => return Err(KernelError::wire(format!("obligation: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != (1 << 9) - 1 {
        return Err(KernelError::wire("obligation: missing required field"));
    }
    Ok(o)
}

fn dec_module(r: &mut CborReader<'_>) -> Result<ModuleData, KernelError> {
    let mut md = ModuleData::default();
    let mut seen = 0u16;
    read_text_map(r, "module", |k, r| {
        match k {
            "decls" => {
                let len = r.read_array_len()?;
                md.decls = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    md.decls.push(dec_decl(r)?);
                }
                seen |= 1 << 0;
            }
            "spans" => {
                let len = r.read_array_len()?;
                md.spans = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    md.spans.push(dec_span(r)?);
                }
                seen |= 1 << 1;
            }
            "erased" => {
                md.proofs_erased = r.read_uint()?;
                seen |= 1 << 2;
            }
            "module" => {
                md.module = r.read_text()?.to_string();
                seen |= 1 << 3;
            }
            "source" => {
                md.source = r.read_hash()?;
                seen |= 1 << 4;
            }
            "version" => {
                md.version = r.read_uint()?;
                seen |= 1 << 5;
            }
            "diagnostics" => {
                let len = r.read_array_len()?;
                md.diagnostics = Vec::with_capacity(len.min(256));
                for _ in 0..len {
                    let mut d = CoreDiagnostic {
                        code: String::new(),
                        span: Span::ZERO,
                        message: String::new(),
                    };
                    let mut dseen = 0u8;
                    read_text_map(r, "diagnostic", |dk, r| {
                        match dk {
                            "code" => {
                                d.code = r.read_text()?.to_string();
                                dseen |= 1;
                            }
                            "span" => {
                                d.span = dec_span(r)?;
                                dseen |= 2;
                            }
                            "message" => {
                                d.message = r.read_text()?.to_string();
                                dseen |= 4;
                            }
                            _ => {
                                return Err(KernelError::wire(format!(
                                    "diagnostic: unknown key {dk:?}"
                                )));
                            }
                        }
                        Ok(())
                    })?;
                    if dseen != 7 {
                        return Err(KernelError::wire("diagnostic: missing required field"));
                    }
                    md.diagnostics.push(d);
                }
                seen |= 1 << 6;
            }
            "obligations" => {
                let len = r.read_array_len()?;
                md.obligations = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    md.obligations.push(dec_obligation(r)?);
                }
                seen |= 1 << 7;
            }
            "certificates" => {
                let len = r.read_array_len()?;
                md.certificates = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    let c = dec_certificate_opt(r)?
                        .ok_or_else(|| KernelError::wire("null certificate"))?;
                    md.certificates.push(c);
                }
                seen |= 1 << 8;
            }
            _ => return Err(KernelError::wire(format!("module: unknown key {k:?}"))),
        }
        Ok(())
    })?;
    if seen != (1 << 9) - 1 {
        return Err(KernelError::wire("module: missing required field"));
    }
    Ok(md)
}
