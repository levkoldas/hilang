//! C22 Closure ABI for cross-object separate compilation and C callbacks.
//!
//! Ported from Go `internal/core/closureabi.go`. Within one module closures are
//! defunctionalized (`Fn%` constructors + `apply%k` dispatch). A closure crossing
//! to code compiled in another object (`extern` / `export`) or a C callback is
//! passed as a pair of machine words `(code, env)`:
//! - Passing a closure out generates `closure%entry%k (a%1 … a%k, env%) = apply%k env% a%1 … a%k`
//!   marked `address-taken`.
//! - Receiving a closure in an `export` function splits it into a wrapper under the
//!   exported name taking `(code, env)` word pairs and the original function renamed `name%ho`;
//!   applying an imported closure calls `call%indirect code args… env` carrying the declared row.

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map};
use hi_kernel::ast::{
    Binding, Decl, Row, Term, TermKind, con, int_type, subst_term, unwrap_computation, var_term,
};
use hi_kernel::effects::row_union;

use crate::attributes::is_foreign;
use crate::lowering::FN_DATA_NAME;

/// Marks a function defined in another object (separate compilation).
pub const MODIFIER_EXTERN: &str = "extern";
/// Marks a function exported for other objects to call.
pub const MODIFIER_EXPORT: &str = "export";
/// Marks a generated function entered via indirect call (`closure%entry%k`).
pub const MODIFIER_ADDRESS_TAKEN: &str = "address-taken";
/// Indirect call builtin: `call%indirect code a1 … ak env` with `head.effect = row`.
pub const CALL_INDIRECT_BUILTIN: &str = "call%indirect";

pub const CLOSURE_ENTRY_PREFIX: &str = "closure%entry%";
pub const HIGHER_ORDER_SUFFIX: &str = "%ho";
pub const CODE_FIELD: &str = "code%";
pub const ENV_FIELD: &str = "env%";

/// Name of the closure ABI trampoline for closures of arity `k`.
pub fn closure_entry_name(k: usize) -> String {
    format!("{CLOSURE_ENTRY_PREFIX}{k}")
}

/// Reports whether `name` is a generated closure ABI entry (`closure%entry%k`).
pub fn is_closure_entry(name: &str) -> bool {
    name.starts_with(CLOSURE_ENTRY_PREFIX)
}

/// Splits a (possibly curried) function type `t` into its non-erased parameter
/// binders, its result type, and the union of its arrow/computation effect rows.
pub fn closure_type(t: &Term) -> Option<(Vec<Binding>, Option<Term>, Row)> {
    let mut cur = unwrap_computation(t);
    if cur.kind != TermKind::Pi {
        return None;
    }
    let mut params = Vec::new();
    let mut row = Row::empty();
    while cur.kind == TermKind::Pi {
        for b in &cur.binds {
            if b.mult != Mult::Erased {
                params.push(b.clone());
            }
        }
        row = row_union(&row, &cur.effect);
        let Some(next) = cur.args.first() else {
            return Some((params, None, row));
        };
        if next.kind == TermKind::Computation {
            row = row_union(&row, &next.effect);
        }
        cur = unwrap_computation(next);
    }
    Some((params, Some(cur.clone()), row))
}

/// Returns `(arity, row)` for a function type `t` taking at least one runtime argument.
pub fn closure_arity(t: &Term) -> Option<(usize, Row)> {
    let (params, _, row) = closure_type(t)?;
    if params.is_empty() {
        None
    } else {
        Some((params.len(), row))
    }
}

/// For each parameter of `d`, returns its closure arity (`0` if not a runtime closure).
pub fn closure_params(d: &Decl) -> Vec<usize> {
    d.params
        .iter()
        .map(|p| {
            if p.mult == Mult::Erased || p.implicit || p.instance {
                return 0;
            }
            p.ty.as_deref()
                .and_then(closure_arity)
                .map_or(0, |(k, _)| k)
        })
        .collect()
}

/// Reports whether `d` passes closures across the C22 closure ABI (`extern` or foreign C fn).
pub fn passes_closures(d: &Decl) -> bool {
    if !d.has_modifier(MODIFIER_EXTERN) && !is_foreign(d) {
        return false;
    }
    closure_params(d).into_iter().any(|k| k > 0)
}

/// Reports whether `d` is an exported function with closure parameters.
pub fn exports_closures(d: &Decl) -> bool {
    d.kind == "fn"
        && d.body.is_some()
        && d.has_modifier(MODIFIER_EXPORT)
        && closure_params(d).into_iter().any(|k| k > 0)
}

/// Builds `call%indirect code% args… env%` with the closure's declared row on the head.
pub fn indirect_call(row: Row, args: Vec<Term>) -> Term {
    let mut head = var_term(CALL_INDIRECT_BUILTIN);
    head.effect = row;
    let mut call_args = Vec::with_capacity(args.len() + 3);
    call_args.push(head);
    call_args.push(var_term(CODE_FIELD));
    call_args.extend(args);
    call_args.push(var_term(ENV_FIELD));
    Term {
        kind: TermKind::App,
        args: call_args,
        ..Term::default()
    }
}

/// Rewrites every exported function with closure parameters into a closure-ABI wrapper
/// (taking `(code, env)` pairs) calling `name%ho`, invoking `register_imported(arity, row)`
/// to allocate each imported closure constructor name in `Fn%`.
pub(crate) fn split_closure_exports(
    md: &mut hi_kernel::ast::ModuleData,
    mut register_imported: impl FnMut(usize, Row) -> String,
) {
    let mut renamed: DetHashMap<String, String> = det_map();
    for d in &md.decls {
        if exports_closures(d) {
            renamed.insert(d.name.clone(), format!("{}{HIGHER_ORDER_SUFFIX}", d.name));
        }
    }
    if renamed.is_empty() {
        return;
    }
    for d in &mut md.decls {
        for (from, to) in &renamed {
            if let Some(body) = d.body.as_deref_mut() {
                *body = subst_term(body, from, &var_term(to));
            }
            for cl in &mut d.clauses {
                if let Some(body) = cl.body.as_deref_mut() {
                    *body = subst_term(body, from, &var_term(to));
                }
            }
        }
    }

    let orig_len = md.decls.len();
    let mut wrappers = Vec::new();
    for inner in md.decls.iter_mut().take(orig_len) {
        let Some(to) = renamed.get(&inner.name).cloned() else {
            continue;
        };
        let mut wrapper_params = Vec::new();
        let mut call_args = vec![var_term(&to)];
        for (pi, p) in inner.params.iter().enumerate() {
            let closure_info = if p.mult != Mult::Erased && !p.implicit && !p.instance {
                p.ty.as_deref().and_then(closure_arity)
            } else {
                None
            };
            let Some((k, row)) = closure_info else {
                wrapper_params.push(p.clone());
                call_args.push(var_term(&p.name));
                continue;
            };
            let code_name = format!("{}%code{pi}", p.name);
            let env_name = format!("{}%env{pi}", p.name);
            wrapper_params.push(Binding::new(code_name.clone(), Mult::Unrestricted, int_type()));
            wrapper_params.push(Binding::new(env_name.clone(), Mult::Unrestricted, int_type()));
            let ctor_name = register_imported(k, row);
            call_args.push(Term {
                kind: TermKind::App,
                args: vec![
                    var_term(ctor_name),
                    var_term(code_name),
                    var_term(env_name),
                ],
                ty: Some(Box::new(con(FN_DATA_NAME))),
                ..Term::default()
            });
        }
        let wrapper = Decl {
            kind: "fn".to_string(),
            name: inner.name.clone(),
            params: wrapper_params,
            result: inner.result.clone(),
            effect: inner.effect.clone(),
            modifiers: inner.modifiers.clone(),
            body: Some(Box::new(Term {
                kind: TermKind::App,
                args: call_args,
                span: inner.span,
                ..Term::default()
            })),
            span: inner.span,
            ..Decl::default()
        };
        inner.name = to;
        inner.modifiers.retain(|m| m != MODIFIER_EXPORT);
        wrappers.push(wrapper);
    }
    md.decls.extend(wrappers);
}

/// Emits `closure%entry%k (a%1 … a%k, env%) = apply%k env% a%1 … a%k` for every arity in `entries`.
pub(crate) fn build_closure_entries(
    entries: &DetHashSet<usize>,
    mut make_apply: impl FnMut(Term, Vec<Term>) -> Term,
) -> Vec<Decl> {
    let mut ks: Vec<usize> = entries.iter().copied().collect();
    ks.sort_unstable();
    let mut out = Vec::with_capacity(ks.len());
    for k in ks {
        let mut params = Vec::with_capacity(k + 1);
        let mut args = Vec::with_capacity(k);
        for i in 0..k {
            let name = format!("a%{}", i + 1);
            params.push(Binding::new(name.clone(), Mult::Unrestricted, int_type()));
            args.push(var_term(name));
        }
        params.push(Binding::new(
            ENV_FIELD.to_string(),
            Mult::Unrestricted,
            con(FN_DATA_NAME),
        ));
        let body = make_apply(var_term(ENV_FIELD), args);
        out.push(Decl {
            kind: "fn".to_string(),
            name: closure_entry_name(k),
            params,
            result: Some(Box::new(int_type())),
            modifiers: vec![MODIFIER_ADDRESS_TAKEN.to_string()],
            body: Some(Box::new(body)),
            span: Span::ZERO,
            ..Decl::default()
        });
    }
    out
}
