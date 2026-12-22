//! Copy-on-write CORE term and module rewriting helpers for domain Transform passes.

use hi_base::Span;
use hi_hash::Hash;
use hi_kernel::ast::{Decl, ModuleData, Row, Term, TermKind};

/// Elaborates HILANG source `src` and returns the requested declarations with all
/// spans relocated to `span`.
pub fn generate_decls(src: &str, span: Span, names: &[&str]) -> Result<Vec<Decl>, String> {
    let bytes = src.as_bytes();
    let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
        .map_err(|e| format!("generated code: {e}"))?;
    let md = hi_kernel::decode_module_data(&m.data)
        .map_err(|e| format!("generated code decode: {e}"))?;
    let mut out = Vec::with_capacity(names.len());
    for &name in names {
        let d = md
            .decls
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| format!("generated code: {name} is missing"))?;
        let mut cloned = d.clone();
        respan_decl(&mut cloned, span);
        out.push(cloned);
    }
    Ok(out)
}

/// Returns `base` if unused in `md`, otherwise `base2`, `base3`, …
pub fn fresh_name(md: &ModuleData, base: &str) -> String {
    let mut candidate = base.to_string();
    let mut k = 2usize;
    while md.decls.iter().any(|d| d.name == candidate) {
        candidate = format!("{base}{k}");
        k += 1;
    }
    candidate
}

/// Builds a typed variable reference to function `d`.
pub fn fn_ref(d: &Decl, span: Span) -> Term {
    let mut result = d.result.as_deref().cloned().unwrap_or_default();
    for p in d.params.iter().rev() {
        result = Term {
            kind: TermKind::Pi,
            binds: vec![p.clone()],
            args: vec![result],
            effect: d.effect.clone(),
            grade: d.grade.clone(),
            ty: Some(Box::new(Term {
                kind: TermKind::Type,
                ..Term::default()
            })),
            ..Term::default()
        };
    }
    Term {
        kind: TermKind::Var,
        name: d.name.clone(),
        ty: Some(Box::new(result)),
        span,
        ..Term::default()
    }
}

/// Builds a call term applying function `d` to `args`.
pub fn call_fn(d: &Decl, span: Span, args: Vec<Term>) -> Term {
    let mut all = Vec::with_capacity(1 + args.len());
    all.push(fn_ref(d, span));
    all.extend(args);
    Term {
        kind: TermKind::App,
        args: all,
        ty: d.result.clone(),
        effect: d.effect.clone(),
        span,
        ..Term::default()
    }
}

/// Replaces every subterm equal to `old` in `t` with `replacement`.
pub fn replace_term(t: &Term, old: &Term, replacement: &Term) -> (Term, bool) {
    if t == old {
        return (replacement.clone(), true);
    }
    let mut out = t.clone();
    let mut changed = false;
    for a in &mut out.args {
        let (r, c) = replace_term(a, old, replacement);
        if c {
            *a = r;
            changed = true;
        }
    }
    for k in &mut out.cases {
        if let Some(body) = k.body.as_deref() {
            let (r, c) = replace_term(body, old, replacement);
            if c {
                k.body = Some(Box::new(r));
                changed = true;
            }
        }
    }
    (out, changed)
}

/// Bottom-up rewriter across every user declaration's body in `md`.
///
/// `f` is invoked on each subterm after its children are rewritten; return
/// `Some(new_term)` to replace it. Returns `(rewritten_module, replacement_count)`.
pub fn rewrite_module(
    md: &ModuleData,
    mut f: impl FnMut(&Term) -> Option<Term>,
) -> (ModuleData, usize) {
    let mut out = md.clone();
    let mut count = 0usize;
    for d in &mut out.decls {
        if d.name.contains("::") {
            continue;
        }
        if let Some(body) = d.body.as_deref() {
            let rewritten = rewrite_term(body, &mut f, &mut count);
            d.body = Some(Box::new(rewritten));
        }
    }
    (out, count)
}

fn rewrite_term(
    t: &Term,
    f: &mut impl FnMut(&Term) -> Option<Term>,
    count: &mut usize,
) -> Term {
    let mut cur = t.clone();
    for a in &mut cur.args {
        *a = rewrite_term(a, f, count);
    }
    for c in &mut cur.cases {
        if let Some(body) = c.body.as_deref() {
            c.body = Some(Box::new(rewrite_term(body, f, count)));
        }
    }
    if let Some(next) = f(&cur) {
        *count += 1;
        next
    } else {
        cur
    }
}

/// Computes the sorted, deduplicated union of two effect rows.
pub fn union_row(a: &Row, b: &Row) -> Row {
    let mut labels = a.labels.clone();
    for l in &b.labels {
        if !labels.iter().any(|x| x == l) {
            labels.push(l.clone());
        }
    }
    labels.sort();
    Row {
        labels,
        tail: a.tail.clone(),
        closed: a.closed && b.closed,
    }
}

fn without_label(r: &Row, label: &str) -> Row {
    Row {
        labels: r
            .labels
            .iter()
            .filter(|l| l.as_str() != label)
            .cloned()
            .collect(),
        tail: r.tail.clone(),
        closed: r.closed,
    }
}

/// Replaces `label` with `with` in every effect row inside `t` and its types.
pub fn replace_label(t: &Term, label: &str, with: &Row) -> (Term, bool) {
    let mut out = t.clone();
    let mut changed = false;
    if out.effect.contains(label) {
        out.effect = union_row(&without_label(&out.effect, label), with);
        changed = true;
    }
    if let Some(ty) = out.ty.as_deref() {
        let (r, c) = replace_label(ty, label, with);
        if c {
            out.ty = Some(Box::new(r));
            changed = true;
        }
    }
    for a in &mut out.args {
        let (r, c) = replace_label(a, label, with);
        if c {
            *a = r;
            changed = true;
        }
    }
    for k in &mut out.cases {
        if let Some(body) = k.body.as_deref() {
            let (r, c) = replace_label(body, label, with);
            if c {
                k.body = Some(Box::new(r));
                changed = true;
            }
        }
    }
    (out, changed)
}

/// Applies [`replace_label`] across every declaration's effect row and body in `md`.
pub fn replace_label_in_module(md: &mut ModuleData, label: &str, with: &Row) {
    for d in &mut md.decls {
        if d.effect.contains(label) {
            d.effect = union_row(&without_label(&d.effect, label), with);
        }
        if let Some(body) = d.body.as_deref() {
            let (r, c) = replace_label(body, label, with);
            if c {
                d.body = Some(Box::new(r));
            }
        }
    }
}

/// Sets every span reachable from `d` to `span`.
pub fn respan_decl(d: &mut Decl, span: Span) {
    d.span = span;
    for p in &mut d.params {
        p.span = span;
        if let Some(ty) = p.ty.as_deref_mut() {
            respan_term(ty, span);
        }
    }
    if let Some(res) = d.result.as_deref_mut() {
        respan_term(res, span);
    }
    if let Some(body) = d.body.as_deref_mut() {
        respan_term(body, span);
    }
    for c in &mut d.contracts {
        c.span = span;
        if let Some(t) = c.term.as_deref_mut() {
            respan_term(t, span);
        }
    }
    for op in &mut d.ops {
        op.span = span;
        if let Some(ty) = op.ty.as_deref_mut() {
            respan_term(ty, span);
        }
    }
    for ctor in &mut d.ctors {
        ctor.span = span;
        if let Some(ty) = ctor.ty.as_deref_mut() {
            respan_term(ty, span);
        }
    }
    for cl in &mut d.clauses {
        cl.span = span;
        if let Some(body) = cl.body.as_deref_mut() {
            respan_term(body, span);
        }
    }
    for f in &mut d.fields {
        f.span = span;
        if let Some(ty) = f.ty.as_deref_mut() {
            respan_term(ty, span);
        }
    }
    if let Some(m) = d.metric.as_deref_mut() {
        respan_term(m, span);
    }
    if let Some(lhs) = d.law_lhs.as_deref_mut() {
        respan_term(lhs, span);
    }
    if let Some(rhs) = d.law_rhs.as_deref_mut() {
        respan_term(rhs, span);
    }
}

/// Sets every span reachable from `t` to `span`.
pub fn respan_term(t: &mut Term, span: Span) {
    t.span = span;
    if let Some(ty) = t.ty.as_deref_mut() {
        respan_term(ty, span);
    }
    for a in &mut t.args {
        respan_term(a, span);
    }
    for b in &mut t.binds {
        b.span = span;
        if let Some(ty) = b.ty.as_deref_mut() {
            respan_term(ty, span);
        }
    }
    for c in &mut t.cases {
        c.span = span;
        if let Some(body) = c.body.as_deref_mut() {
            respan_term(body, span);
        }
    }
}
