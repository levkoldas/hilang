//! Span-relocating code splicing for domain Transform passes that generate
//! verified HILANG declarations from domain descriptions.

use hi_base::{DetHashSet, Mult, Span, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{Binding, CoreDiagnostic, Decl, ModuleData, Term, TermKind};

use crate::rewrite::respan_decl;
use crate::view::diagnostic;

/// Elaborates and kernel-admits generated HILANG source into a [`ModuleData`].
pub fn elaborate(src: &str) -> Result<ModuleData, String> {
    let bytes = src.as_bytes();
    let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
        .map_err(|e| format!("generated code: {e}"))?;
    hi_kernel::check_and_decode(&m).map_err(|e| format!("generated code: {e}"))
}

/// Splices declarations from `gen` into `md`, adding any missing `std::` library
/// declarations and relocating spans of generated declarations to `span`.
///
/// Rejects collisions with existing module declarations via `domain-splice`.
/// Returns the names of newly spliced declarations in order.
pub fn add(
    md: &mut ModuleData,
    gen_mod: ModuleData,
    span: Span,
) -> Result<Vec<String>, CoreDiagnostic> {
    let mut have: DetHashSet<String> = det_set();
    let mut have_names: DetHashSet<String> = det_set();
    for d in &md.decls {
        have.insert(format!("{} {}", d.kind, d.name));
        have_names.insert(d.name.clone());
    }

    let mut added = Vec::new();
    for mut d in gen_mod.decls {
        let key = format!("{} {}", d.kind, d.name);
        if d.name.starts_with(hi_core::STD_PREFIX) {
            if have.insert(key) {
                have_names.insert(d.name.clone());
                md.decls.push(d);
            }
            continue;
        }
        if d.kind == "import" {
            continue;
        }
        if d.kind != "fn" && d.kind != "theorem" {
            if have.insert(key) {
                have_names.insert(d.name.clone());
                md.decls.push(d);
            }
            continue;
        }
        if have.contains(&key) || have_names.contains(&d.name) {
            return Err(diagnostic(
                "domain-splice",
                span,
                format!(
                    "generated declaration {} would redefine one of the module",
                    d.name
                ),
            ));
        }
        respan_decl(&mut d, span);
        let name = d.name.clone();
        have.insert(key);
        have_names.insert(name.clone());
        md.decls.push(d);
        added.push(name);
    }

    // Carry over any certificates/obligations required by generated theorems.
    let mut existing_certs: DetHashSet<Hash> = det_set();
    for c in &md.certificates {
        existing_certs.insert(c.content_hash());
    }
    for c in gen_mod.certificates {
        if existing_certs.insert(c.content_hash()) {
            md.certificates.push(c);
        }
    }
    let next_id = md.obligations.iter().map(|o| o.id).max().unwrap_or(0) + 1;
    for (offset, mut o) in gen_mod.obligations.into_iter().enumerate() {
        o.id = next_id + offset as u64;
        md.obligations.push(o);
    }

    Ok(added)
}

/// Sanitizes an arbitrary declaration/symbol label into a valid CORE identifier suffix.
pub fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("item");
    }
    out
}

/// Attaches `attr` to declaration `decl_name` in `md` when present and safe.
///
/// Declarations with linear parameters that are not already exposed are left
/// untouched so uniqueness inference for in-place allocation contracts is never
/// disturbed.
pub fn attach_attr_if_safe(md: &mut ModuleData, decl_name: &str, attr: &str) -> bool {
    let Some(d) = md.decls.iter_mut().find(|d| d.name == decl_name) else {
        return false;
    };
    let already_exposed = d.name == "main"
        || d.has_modifier("pub")
        || d.has_modifier("export")
        || d.has_modifier("instance")
        || !d.attributes.is_empty();
    let has_linear = d.params.iter().any(|p| p.mult == Mult::Linear);
    if has_linear && !already_exposed {
        return false;
    }
    if d.attributes.iter().any(|a| a == attr) {
        return false;
    }
    d.attributes.push(attr.to_string());
    true
}

fn con_term(name: &str, span: Span) -> Term {
    Term {
        kind: TermKind::Con,
        name: name.to_string(),
        span,
        ..Term::default()
    }
}

fn nonneg_int_lit(val: u64, span: Span) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "int".to_string(),
        text: val.to_string(),
        value: val,
        ty: Some(Box::new(con_term("Int", span))),
        span,
        ..Term::default()
    }
}

/// Builds a kernel-typed CORE `Int` literal term (handling negative values via `0 - |v|`).
pub fn int_const_term(val: i64, span: Span) -> Term {
    let int_ty = con_term("Int", span);
    if val >= 0 {
        nonneg_int_lit(val as u64, span)
    } else if val == i64::MIN {
        let neg_max = Term {
            kind: TermKind::Prim,
            name: "-".to_string(),
            args: vec![nonneg_int_lit(0, span), nonneg_int_lit(i64::MAX as u64, span)],
            ty: Some(Box::new(int_ty.clone())),
            span,
            ..Term::default()
        };
        Term {
            kind: TermKind::Prim,
            name: "-".to_string(),
            args: vec![neg_max, nonneg_int_lit(1, span)],
            ty: Some(Box::new(int_ty)),
            span,
            ..Term::default()
        }
    } else {
        Term {
            kind: TermKind::Prim,
            name: "-".to_string(),
            args: vec![nonneg_int_lit(0, span), nonneg_int_lit((-val) as u64, span)],
            ty: Some(Box::new(int_ty)),
            span,
            ..Term::default()
        }
    }
}

/// Splices a pure total `Int` witness declaration `total fn <name> : Int = <val>`
/// carrying `attributes` into `md` if no declaration with `<name>` already exists.
pub fn splice_int_witness(
    md: &mut ModuleData,
    name: String,
    val: i64,
    attributes: Vec<String>,
    span: Span,
) -> bool {
    if md.decls.iter().any(|d| d.name == name) {
        return false;
    }
    md.decls.push(Decl {
        kind: "fn".to_string(),
        name,
        modifiers: vec!["total".to_string()],
        attributes,
        result: Some(Box::new(con_term("Int", span))),
        body: Some(Box::new(int_const_term(val, span))),
        span,
        ..Decl::default()
    });
    true
}

/// Splices a pure total dispatch function `total fn <name> (<param> : Int) : Int`
/// returning `entries[i].1` when `<param> = entries[i].0` and `default_val` otherwise.
pub fn splice_int_dispatch(
    md: &mut ModuleData,
    name: String,
    param: &str,
    entries: &[(i64, i64)],
    default_val: i64,
    attributes: Vec<String>,
    span: Span,
) -> bool {
    if md.decls.iter().any(|d| d.name == name) {
        return false;
    }
    let int_ty = con_term("Int", span);
    let bool_ty = con_term("Bool", span);
    let mut body = int_const_term(default_val, span);
    for &(key, val) in entries.iter().rev() {
        let pvar = Term {
            kind: TermKind::Var,
            name: param.to_string(),
            ty: Some(Box::new(int_ty.clone())),
            span,
            ..Term::default()
        };
        let cond = Term {
            kind: TermKind::Prim,
            name: "=".to_string(),
            args: vec![pvar, int_const_term(key, span)],
            ty: Some(Box::new(bool_ty.clone())),
            span,
            ..Term::default()
        };
        body = Term {
            kind: TermKind::If,
            args: vec![cond, int_const_term(val, span), body],
            ty: Some(Box::new(int_ty.clone())),
            span,
            ..Term::default()
        };
    }
    md.decls.push(Decl {
        kind: "fn".to_string(),
        name,
        modifiers: vec!["total".to_string()],
        attributes,
        params: vec![Binding::new(param, Mult::Unrestricted, int_ty.clone())],
        result: Some(Box::new(int_ty)),
        body: Some(Box::new(body)),
        span,
        ..Decl::default()
    });
    true
}

/// Splices a pure total guard function `total fn <name> (<param> : Bool) : Int =
/// if <param> then <on_true> else <on_false>`.
pub fn splice_bool_guard(
    md: &mut ModuleData,
    name: String,
    param: &str,
    on_true: i64,
    on_false: i64,
    attributes: Vec<String>,
    span: Span,
) -> bool {
    if md.decls.iter().any(|d| d.name == name) {
        return false;
    }
    let int_ty = con_term("Int", span);
    let bool_ty = con_term("Bool", span);
    let cond = Term {
        kind: TermKind::Var,
        name: param.to_string(),
        ty: Some(Box::new(bool_ty.clone())),
        span,
        ..Term::default()
    };
    let body = Term {
        kind: TermKind::If,
        args: vec![
            cond,
            int_const_term(on_true, span),
            int_const_term(on_false, span),
        ],
        ty: Some(Box::new(int_ty.clone())),
        span,
        ..Term::default()
    };
    md.decls.push(Decl {
        kind: "fn".to_string(),
        name,
        modifiers: vec!["total".to_string()],
        attributes,
        params: vec![Binding::new(param, Mult::Unrestricted, bool_ty)],
        result: Some(Box::new(int_ty)),
        body: Some(Box::new(body)),
        span,
        ..Decl::default()
    });
    true
}
