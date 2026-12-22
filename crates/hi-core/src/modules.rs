//! Module resolution, hygienic macro import collection, declaration qualification/renaming,
//! and reachability tree-shaking for lazily linked `std::prelude` declarations.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{
    Binding, Case, Clause, Contract, Ctor, Decl, Field, Formula, KernelError, ModuleData, Op,
    Pattern, Proof, ProofKind, Term, TermKind, pattern_names,
};
use hi_kernel::formula::{formula_atoms, monomial_factors, parse_formula, parse_lin_text, split_app};
use hi_kernel::proofcheck::{STEP_LAW, STEP_THEORY, STEP_UNFOLD};
use hi_kernel::check_and_decode;
use hi_syntax::{DeclKind, File, Macro, parse};

use crate::attributes::{ATTR_NO_PRELUDE, ATTR_OPEN, has_syntax_attr};
use crate::prover::{rename_certificate, rename_formula_bound, rename_lin_bound};
use crate::stdlib::{
    PRELUDE_PATH, STD_PREFIX, get_sealed_import, source_macros, std_macros, store_sealed_import,
};

/// Callback returning the raw source bytes of a user module path (e.g. `"util::math"`).
pub type Resolver<'a> = &'a dyn Fn(&str) -> Result<Vec<u8>, KernelError>;

/// Reports whether `f` auto-opens `std::prelude`.
pub fn implicit_prelude(f: &File) -> bool {
    if f.module.starts_with(STD_PREFIX) || has_syntax_attr(&f.attributes, ATTR_NO_PRELUDE) {
        return false;
    }
    !f.decls
        .iter()
        .any(|d| d.kind == DeclKind::Import && d.path == PRELUDE_PATH)
}

/// Collects macros exported by `std::prelude` (if opened) and all explicit imports of `f`.
pub fn imported_macros(
    f: &File,
    resolve: Option<Resolver<'_>>,
) -> Result<DetHashMap<String, Macro>, KernelError> {
    let mut out: DetHashMap<String, Macro> = det_map();
    let mut short_count: DetHashMap<String, usize> = det_map();

    let mut add = |ms: &[Macro], prefixes: &[&str], open: bool| {
        for m in ms {
            for p in prefixes {
                out.insert(format!("{p}::{}", m.decl.name), m.clone());
            }
            if open {
                *short_count.entry(m.decl.name.clone()).or_insert(0) += 1;
                out.insert(m.decl.name.clone(), m.clone());
            }
        }
    };

    if implicit_prelude(f) {
        let ms = std_macros(PRELUDE_PATH)
            .map_err(|e| KernelError::msg(format!("the prelude: {e}")))?;
        add(&ms, &[PRELUDE_PATH], true);
    }

    for d in &f.decls {
        if d.kind != DeclKind::Import {
            continue;
        }
        let ms = if d.path.starts_with(STD_PREFIX) {
            std_macros(&d.path).map_err(|e| KernelError::msg(format!("import {}: {e}", d.path)))?
        } else {
            let res = resolve.ok_or_else(|| {
                KernelError::type_err(
                    d.span,
                    format!("import {}: no module resolver is configured", d.path),
                )
            })?;
            let src = res(&d.path).map_err(|e| {
                KernelError::type_err(d.span, format!("import {}: {e}", d.path))
            })?;
            source_macros(&src)
                .map_err(|e| KernelError::msg(format!("import {}: {e}", d.path)))?
        };
        let mut prefixes = vec![d.path.as_str()];
        if !d.alias.is_empty() {
            prefixes.push(d.alias.as_str());
        }
        add(&ms, &prefixes, has_syntax_attr(&d.attributes, ATTR_OPEN));
    }

    for (name, count) in short_count {
        if count > 1 {
            out.remove(&name);
        }
    }
    Ok(out)
}

/// Elaborates and kernel-checks an imported module, caching sealed imports by source hash.
pub fn checked_import(
    src: &[u8],
    h: Hash,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<ModuleData, KernelError> {
    if let Some(md) = get_sealed_import(&h) {
        return Ok(md);
    }
    let f = parse(src, h).map_err(|e| KernelError::msg(format!("syntax error: {e}")))?;
    let mut pins = Vec::new();
    let mut sealed = true;
    for d in &f.decls {
        if d.kind != DeclKind::Import || d.path.starts_with(STD_PREFIX) {
            continue;
        }
        if d.hash.is_empty() {
            sealed = false;
            break;
        }
        pins.push(d.hash.clone());
    }
    let m = crate::elaborator::elaborate_parsed_internal(f, resolve, stack, opts)?;
    let md = check_and_decode(&m)?;
    for pin in pins {
        let ph = Hash::from_hex(&pin)
            .map_err(|e| KernelError::msg(format!("invalid pin hash {pin:?}: {e}")))?;
        if get_sealed_import(&ph).is_none() {
            sealed = false;
        }
    }
    if sealed {
        store_sealed_import(h, md.clone());
    }
    Ok(md)
}

// ---------------------------------------------------------------------------
// Declaration Qualification & Renaming
// ---------------------------------------------------------------------------

pub fn rename_decl(mut d: Decl, ren: &DetHashMap<String, String>) -> Decl {
    if let Some(n) = ren.get(&d.name) {
        d.name = n.clone();
    }
    let mut bound = det_set();
    for b in &mut d.params {
        if let Some(ty) = b.ty.as_deref() {
            b.ty = Some(Box::new(rename_term(ty, ren, &bound)));
        }
        bound.insert(b.name.clone());
    }
    if let Some(r) = d.result.as_deref() {
        d.result = Some(Box::new(rename_term(r, ren, &bound)));
    }
    if let Some(b) = d.body.as_deref() {
        d.body = Some(Box::new(rename_term(b, ren, &bound)));
    }
    if let Some(m) = d.metric.as_deref() {
        d.metric = Some(Box::new(rename_term(m, ren, &bound)));
    }
    if let Some(l) = d.law_lhs.as_deref() {
        d.law_lhs = Some(Box::new(rename_term(l, ren, &bound)));
    }
    if let Some(r) = d.law_rhs.as_deref() {
        d.law_rhs = Some(Box::new(rename_term(r, ren, &bound)));
    }
    let empty_bound = det_set();
    d.ctors = d
        .ctors
        .into_iter()
        .map(|mut c| {
            if let Some(n) = ren.get(&c.name) {
                c.name = n.clone();
            }
            if let Some(ty) = c.ty.as_deref() {
                c.ty = Some(Box::new(rename_term(ty, ren, &empty_bound)));
            }
            c
        })
        .collect::<Vec<Ctor>>();
    if d.has_modifier("class") || d.has_modifier("instance") {
        d.fields = d
            .fields
            .into_iter()
            .map(|mut f| {
                if let Some(n) = ren.get(&f.name) {
                    f.name = n.clone();
                }
                f
            })
            .collect::<Vec<Field>>();
    }
    d.ops = d
        .ops
        .into_iter()
        .map(|mut op| {
            if let Some(ty) = op.ty.as_deref() {
                op.ty = Some(Box::new(rename_term(ty, ren, &empty_bound)));
            }
            op
        })
        .collect::<Vec<Op>>();
    d.clauses = d
        .clauses
        .into_iter()
        .map(|mut c| {
            let mut scope = bound.clone();
            scope.insert("k".to_string());
            for p in c.patterns.iter().flatten() {
                pattern_names(p, &mut scope);
            }
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(rename_term(body, ren, &scope)));
            }
            c
        })
        .collect::<Vec<Clause>>();
    d.contracts = d
        .contracts
        .into_iter()
        .map(|mut c| {
            if let Some(t) = c.term.as_deref() {
                c.term = Some(Box::new(rename_term(t, ren, &bound)));
            }
            if let Some(ref f) = c.formula {
                c.formula = Some(rename_formula_bound(f, ren, &bound));
            }
            c
        })
        .collect::<Vec<Contract>>();
    if let Some(p) = d.proof.as_deref() {
        d.proof = Some(Box::new(rename_proof(p, ren, &bound)));
    }
    if let Some(p) = d.decrease_proof.as_deref() {
        d.decrease_proof = Some(Box::new(rename_proof(p, ren, &bound)));
    }
    d
}

pub fn rename_term(
    t: &Term,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> Term {
    let mut out = t.clone();
    if let Some(ty) = t.ty.as_deref() {
        out.ty = Some(Box::new(rename_term(ty, ren, bound)));
    }
    match t.kind {
        TermKind::Var | TermKind::Con => {
            if !bound.contains(&t.name)
                && let Some(n) = ren.get(&t.name)
            {
                out.name = n.clone();
            }
        }
        TermKind::Refine => {
            if let Some(ref f) = t.formula {
                let mut inner = bound.clone();
                if !t.name.is_empty() {
                    inner.insert(t.name.clone());
                }
                out.formula = Some(rename_formula_bound(f, ren, &inner));
            }
        }
        TermKind::Assume => {
            if let Some(ref f) = t.formula {
                out.formula = Some(rename_formula_bound(f, ren, bound));
            }
        }
        _ => {
            if let Some(ref f) = t.formula {
                out.formula = Some(rename_formula_bound(f, ren, bound));
            }
        }
    }
    if let Some(p) = t.proof.as_deref() {
        out.proof = Some(Box::new(rename_proof(p, ren, bound)));
    }
    if let Some(ref p) = t.pattern {
        out.pattern = Some(rename_pattern(p, ren));
    }

    if t.kind == TermKind::Let && !t.binds.is_empty() && !t.args.is_empty() {
        let mut inner = bound.clone();
        let mut new_binds = Vec::with_capacity(t.binds.len());
        for b in &t.binds {
            let mut nb = b.clone();
            if let Some(bt) = b.ty.as_deref() {
                nb.ty = Some(Box::new(rename_term(bt, ren, &inner)));
            }
            inner.insert(b.name.clone());
            new_binds.push(nb);
        }
        out.binds = new_binds;
        out.args = Vec::with_capacity(t.args.len());
        out.args.push(rename_term(&t.args[0], ren, bound));
        for a in &t.args[1..] {
            out.args.push(rename_term(a, ren, &inner));
        }
    } else if !t.binds.is_empty() {
        let mut inner = bound.clone();
        let mut new_binds: Vec<Binding> = Vec::with_capacity(t.binds.len());
        for b in &t.binds {
            let mut nb = b.clone();
            if let Some(bt) = b.ty.as_deref() {
                nb.ty = Some(Box::new(rename_term(bt, ren, &inner)));
            }
            inner.insert(b.name.clone());
            new_binds.push(nb);
        }
        out.binds = new_binds;
        out.args = t
            .args
            .iter()
            .map(|a| rename_term(a, ren, &inner))
            .collect();
    } else {
        out.args = t
            .args
            .iter()
            .map(|a| rename_term(a, ren, bound))
            .collect();
    }

    out.cases = t
        .cases
        .iter()
        .map(|c| {
            let mut inner = bound.clone();
            let pat = c.pattern.as_ref().map(|p| {
                pattern_names(p, &mut inner);
                rename_pattern(p, ren)
            });
            Case {
                pattern: pat,
                body: c
                    .body
                    .as_deref()
                    .map(|b| Box::new(rename_term(b, ren, &inner))),
                span: c.span,
            }
        })
        .collect();

    out
}

fn rename_pattern(p: &Pattern, ren: &DetHashMap<String, String>) -> Pattern {
    let mut out = p.clone();
    if p.kind == hi_kernel::ast::PatternKind::Ctor
        && let Some(n) = ren.get(&p.name)
    {
        out.name = n.clone();
    }
    out.args = p.args.iter().map(|a| rename_pattern(a, ren)).collect();
    out
}

fn rename_proof(
    p: &Proof,
    ren: &DetHashMap<String, String>,
    bound: &DetHashSet<String>,
) -> Proof {
    let mut out = p.clone();
    match p.kind {
        ProofKind::Have => {
            if let Ok(l) = parse_lin_text(&p.formula) {
                out.formula = rename_lin_bound(&l, ren, bound).to_string();
            }
        }
        ProofKind::Induction => {}
        _ => {
            if let Some(n) = ren.get(&p.formula) {
                out.formula = n.clone();
            } else if !p.formula.is_empty()
                && let Ok(f) = parse_formula(&p.formula)
            {
                out.formula = rename_formula_bound(&f, ren, bound).to_string();
            }
        }
    }
    if p.kind == ProofKind::Rewrite
        && matches!(p.tactic.as_str(), STEP_UNFOLD | STEP_THEORY | STEP_LAW)
        && !p.goal.is_empty()
    {
        if let Ok(l) = parse_lin_text(&p.goal) {
            out.goal = rename_lin_bound(&l, ren, bound).to_string();
        }
    } else if !p.goal.is_empty()
        && let Ok(f) = parse_formula(&p.goal)
    {
        out.goal = rename_formula_bound(&f, ren, bound).to_string();
    }
    if p.kind != ProofKind::Intro
        && let Some(n) = ren.get(&p.tactic)
    {
        out.tactic = n.clone();
    }
    if let Some(c) = p.cert.as_deref() {
        out.cert = Some(Box::new(rename_certificate(c, ren, bound)));
    }
    out.args = p
        .args
        .iter()
        .map(|a| rename_proof(a, ren, bound))
        .collect();
    out
}

// ---------------------------------------------------------------------------
// Name Collection for Prelude Tree-Shaking (`keep_reached`)
// ---------------------------------------------------------------------------

pub fn decl_names(d: &Decl, out: &mut DetHashSet<String>) {
    for b in &d.params {
        if let Some(ty) = b.ty.as_deref() {
            term_names(ty, out);
        }
    }
    for t in [
        d.result.as_deref(),
        d.body.as_deref(),
        d.metric.as_deref(),
        d.law_lhs.as_deref(),
        d.law_rhs.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        term_names(t, out);
    }
    for c in &d.contracts {
        if let Some(t) = c.term.as_deref() {
            term_names(t, out);
        }
        if let Some(ref f) = c.formula {
            formula_names_all(f, out);
        }
    }
    for c in &d.ctors {
        if let Some(ty) = c.ty.as_deref() {
            term_names(ty, out);
        }
    }
    for op in &d.ops {
        if let Some(ty) = op.ty.as_deref() {
            term_names(ty, out);
        }
    }
    for c in &d.clauses {
        if let Some(b) = c.body.as_deref() {
            term_names(b, out);
        }
        for p in c.patterns.iter().flatten() {
            pattern_names_all(p, out);
        }
    }
    for f in &d.fields {
        if let Some(ty) = f.ty.as_deref() {
            term_names(ty, out);
        }
        if d.has_modifier("class") || d.has_modifier("instance") {
            out.insert(f.name.clone());
        }
    }
    if let Some(p) = d.proof.as_deref() {
        proof_names(p, out);
    }
    if let Some(p) = d.decrease_proof.as_deref() {
        proof_names(p, out);
    }
}

pub fn term_names(t: &Term, out: &mut DetHashSet<String>) {
    if !t.name.is_empty() {
        out.insert(t.name.clone());
    }
    for a in &t.args {
        term_names(a, out);
    }
    for b in &t.binds {
        if let Some(ty) = b.ty.as_deref() {
            term_names(ty, out);
        }
    }
    for c in &t.cases {
        if let Some(ref p) = c.pattern {
            pattern_names_all(p, out);
        }
        if let Some(b) = c.body.as_deref() {
            term_names(b, out);
        }
    }
    if let Some(ref p) = t.pattern {
        pattern_names_all(p, out);
    }
    if let Some(ty) = t.ty.as_deref() {
        term_names(ty, out);
    }
    if let Some(ref f) = t.formula {
        formula_names_all(f, out);
    }
    if let Some(p) = t.proof.as_deref() {
        proof_names(p, out);
    }
}

fn pattern_names_all(p: &Pattern, out: &mut DetHashSet<String>) {
    if !p.name.is_empty() {
        out.insert(p.name.clone());
    }
    for a in &p.args {
        pattern_names_all(a, out);
    }
}

fn formula_names_all(f: &Formula, out: &mut DetHashSet<String>) {
    let mut atoms = det_set();
    formula_atoms(f, &mut atoms);
    for a in atoms {
        for m in monomial_factors(&a) {
            if let Some((head, _)) = split_app(m) {
                out.insert(head.to_string());
            }
            out.insert(m.to_string());
        }
    }
}

fn proof_names(p: &Proof, out: &mut DetHashSet<String>) {
    if p.kind == ProofKind::Have {
        atom_heads(&p.formula, out);
    } else if !p.formula.is_empty() {
        out.insert(p.formula.clone());
    }
    if !p.tactic.is_empty() {
        out.insert(p.tactic.clone());
    }
    for a in &p.args {
        proof_names(a, out);
    }
}

fn atom_heads(key: &str, out: &mut DetHashSet<String>) {
    for m in monomial_factors(key) {
        if let Some((head, args)) = split_app(m) {
            out.insert(head.to_string());
            for a in args {
                if let Ok(l) = parse_lin_text(a) {
                    for k in l.coeff.keys() {
                        atom_heads(k, out);
                    }
                }
            }
        } else {
            out.insert(m.to_string());
        }
    }
}
