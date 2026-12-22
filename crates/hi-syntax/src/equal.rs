//! Span-ignoring structural CST equality (`tree_diff`).

use std::fmt::Debug;

use crate::cst::{
    AttrArg, Attribute, Binder, CapType, Clause, Comment, Contract, CtorDecl, Decl, Expr, Field,
    FieldInit, File, FlowClause, Formula, GradeExpr, Label, MatchCase, OpDecl, Pattern, Proof, Row,
    SessionBranch, SessionType, Tactic, TypeExpr,
};

/// Compares the syntax trees of two parses, ignoring source positions,
/// `file_hash`, `spans`, and raw `source` bytes.
/// Returns a description of the first difference, or `None` when equal.
pub fn tree_diff(a: &File, b: &File) -> Option<String> {
    if a.module != b.module {
        return Some(format!("File.module: {:?} != {:?}", a.module, b.module));
    }
    if let Some(d) = diff_slice(&a.decls, &b.decls, "File.decls", diff_decl) {
        return Some(d);
    }
    if let Some(d) = diff_slice(&a.comments, &b.comments, "File.comments", diff_comment) {
        return Some(d);
    }
    if let Some(d) = diff_slice(&a.proof_notes, &b.proof_notes, "File.proof_notes", diff_eq) {
        return Some(d);
    }
    if let Some(d) = diff_slice(
        &a.attributes,
        &b.attributes,
        "File.attributes",
        diff_attribute,
    ) {
        return Some(d);
    }
    None
}

fn diff_eq<T: PartialEq + Debug>(a: &T, b: &T, path: &str) -> Option<String> {
    if a != b {
        Some(format!("{path}: {a:?} != {b:?}"))
    } else {
        None
    }
}

fn diff_opt<T>(
    a: Option<&T>,
    b: Option<&T>,
    path: &str,
    f: impl Fn(&T, &T, &str) -> Option<String>,
) -> Option<String> {
    match (a, b) {
        (None, None) => None,
        (Some(x), Some(y)) => f(x, y, path),
        _ => Some(format!("{path}: present in one tree only")),
    }
}

fn diff_slice<T>(
    a: &[T],
    b: &[T],
    path: &str,
    f: impl Fn(&T, &T, &str) -> Option<String>,
) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{path}: {} elements != {}", a.len(), b.len()));
    }
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let elem_path = format!("{path}[{i}]");
        if let Some(d) = f(x, y, &elem_path) {
            return Some(d);
        }
    }
    None
}

macro_rules! check {
    ($expr:expr) => {
        if let Some(d) = $expr {
            return Some(d);
        }
    };
}

fn diff_comment(a: &Comment, b: &Comment, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.text, &b.text, &format!("{path}.text")));
    None
}

fn diff_attribute(a: &Attribute, b: &Attribute, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_attr_arg
    ));
    None
}

fn diff_attr_arg(a: &AttrArg, b: &AttrArg, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.values,
        &b.values,
        &format!("{path}.values"),
        diff_eq
    ));
    None
}

fn diff_decl(a: &Decl, b: &Decl, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_eq(&a.path, &b.path, &format!("{path}.path")));
    check!(diff_eq(&a.alias, &b.alias, &format!("{path}.alias")));
    check!(diff_eq(&a.hash, &b.hash, &format!("{path}.hash")));
    check!(diff_slice(
        &a.modifiers,
        &b.modifiers,
        &format!("{path}.modifiers"),
        diff_eq
    ));
    check!(diff_slice(
        &a.type_args,
        &b.type_args,
        &format!("{path}.type_args"),
        diff_type
    ));
    check!(diff_slice(
        &a.extends,
        &b.extends,
        &format!("{path}.extends"),
        diff_type
    ));
    check!(diff_slice(
        &a.binders,
        &b.binders,
        &format!("{path}.binders"),
        diff_binder
    ));
    check!(diff_opt(
        a.result.as_ref(),
        b.result.as_ref(),
        &format!("{path}.result"),
        diff_type
    ));
    check!(diff_opt(
        a.effect.as_ref(),
        b.effect.as_ref(),
        &format!("{path}.effect"),
        diff_row
    ));
    check!(diff_opt(
        a.grade.as_ref(),
        b.grade.as_ref(),
        &format!("{path}.grade"),
        diff_grade
    ));
    check!(diff_slice(
        &a.contracts,
        &b.contracts,
        &format!("{path}.contracts"),
        diff_contract
    ));
    check!(diff_opt(
        a.body.as_ref(),
        b.body.as_ref(),
        &format!("{path}.body"),
        diff_expr
    ));
    check!(diff_opt(
        a.proof.as_ref(),
        b.proof.as_ref(),
        &format!("{path}.proof"),
        diff_proof
    ));
    check!(diff_slice(
        &a.where_decls,
        &b.where_decls,
        &format!("{path}.where_decls"),
        diff_decl
    ));
    check!(diff_slice(
        &a.ops,
        &b.ops,
        &format!("{path}.ops"),
        diff_op_decl
    ));
    check!(diff_slice(
        &a.ctors,
        &b.ctors,
        &format!("{path}.ctors"),
        diff_ctor_decl
    ));
    check!(diff_slice(
        &a.clauses,
        &b.clauses,
        &format!("{path}.clauses"),
        diff_clause
    ));
    check!(diff_slice(
        &a.fields,
        &b.fields,
        &format!("{path}.fields"),
        diff_field
    ));
    check!(diff_slice(
        &a.attributes,
        &b.attributes,
        &format!("{path}.attributes"),
        diff_attribute
    ));
    check!(diff_slice(
        &a.docs,
        &b.docs,
        &format!("{path}.docs"),
        diff_eq
    ));
    check!(diff_slice(
        &a.notes,
        &b.notes,
        &format!("{path}.notes"),
        diff_eq
    ));
    None
}

fn diff_binder(a: &Binder, b: &Binder, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.mult, &b.mult, &format!("{path}.mult")));
    check!(diff_eq(
        &a.mult_given,
        &b.mult_given,
        &format!("{path}.mult_given")
    ));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_opt(
        a.ty.as_ref(),
        b.ty.as_ref(),
        &format!("{path}.ty"),
        diff_type
    ));
    None
}

fn diff_type(a: &TypeExpr, b: &TypeExpr, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_type
    ));
    check!(diff_eq(&a.mult, &b.mult, &format!("{path}.mult")));
    check!(diff_eq(
        &a.universe,
        &b.universe,
        &format!("{path}.universe")
    ));
    check!(diff_opt(
        a.binder.as_deref(),
        b.binder.as_deref(),
        &format!("{path}.binder"),
        diff_binder
    ));
    check!(diff_slice(
        &a.binders,
        &b.binders,
        &format!("{path}.binders"),
        diff_binder
    ));
    check!(diff_opt(
        a.result.as_deref(),
        b.result.as_deref(),
        &format!("{path}.result"),
        diff_type
    ));
    check!(diff_opt(
        a.left.as_deref(),
        b.left.as_deref(),
        &format!("{path}.left"),
        diff_type
    ));
    check!(diff_opt(
        a.right.as_deref(),
        b.right.as_deref(),
        &format!("{path}.right"),
        diff_type
    ));
    check!(diff_opt(
        a.row.as_ref(),
        b.row.as_ref(),
        &format!("{path}.row"),
        diff_row
    ));
    check!(diff_opt(
        a.grade.as_ref(),
        b.grade.as_ref(),
        &format!("{path}.grade"),
        diff_grade
    ));
    check!(diff_opt(
        a.pred.as_ref(),
        b.pred.as_ref(),
        &format!("{path}.pred"),
        diff_formula
    ));
    check!(diff_opt(
        a.cap.as_ref(),
        b.cap.as_ref(),
        &format!("{path}.cap"),
        diff_cap
    ));
    None
}

fn diff_cap(a: &CapType, b: &CapType, path: &str) -> Option<String> {
    check!(diff_eq(
        &a.resource,
        &b.resource,
        &format!("{path}.resource")
    ));
    check!(diff_slice(
        &a.index,
        &b.index,
        &format!("{path}.index"),
        diff_type
    ));
    check!(diff_eq(&a.rights, &b.rights, &format!("{path}.rights")));
    check!(diff_eq(
        &a.has_rights,
        &b.has_rights,
        &format!("{path}.has_rights")
    ));
    check!(diff_eq(&a.role, &b.role, &format!("{path}.role")));
    None
}

fn diff_row(a: &Row, b: &Row, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_eq(&a.tail, &b.tail, &format!("{path}.tail")));
    check!(diff_slice(
        &a.items,
        &b.items,
        &format!("{path}.items"),
        diff_label
    ));
    None
}

fn diff_label(a: &Label, b: &Label, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_type
    ));
    None
}

fn diff_grade(a: &GradeExpr, b: &GradeExpr, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.value, &b.value, &format!("{path}.value")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_grade
    ));
    check!(diff_opt(
        a.term.as_deref(),
        b.term.as_deref(),
        &format!("{path}.term"),
        diff_expr
    ));
    None
}

fn diff_contract(a: &Contract, b: &Contract, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_opt(
        a.pred.as_ref(),
        b.pred.as_ref(),
        &format!("{path}.pred"),
        diff_formula
    ));
    check!(diff_eq(&a.text, &b.text, &format!("{path}.text")));
    check!(diff_opt(
        a.term.as_ref(),
        b.term.as_ref(),
        &format!("{path}.term"),
        diff_expr
    ));
    check!(diff_slice(
        &a.tactics,
        &b.tactics,
        &format!("{path}.tactics"),
        diff_tactic
    ));
    check!(diff_opt(
        a.grade.as_ref(),
        b.grade.as_ref(),
        &format!("{path}.grade"),
        diff_grade
    ));
    check!(diff_slice(
        &a.values,
        &b.values,
        &format!("{path}.values"),
        diff_eq
    ));
    check!(diff_opt(
        a.flow.as_ref(),
        b.flow.as_ref(),
        &format!("{path}.flow"),
        diff_flow_clause
    ));
    None
}

fn diff_flow_clause(a: &FlowClause, b: &FlowClause, path: &str) -> Option<String> {
    check!(diff_eq(&a.source, &b.source, &format!("{path}.source")));
    check!(diff_eq(
        &a.source_label,
        &b.source_label,
        &format!("{path}.source_label")
    ));
    check!(diff_eq(&a.arrow, &b.arrow, &format!("{path}.arrow")));
    check!(diff_eq(&a.sink, &b.sink, &format!("{path}.sink")));
    check!(diff_eq(
        &a.sink_label,
        &b.sink_label,
        &format!("{path}.sink_label")
    ));
    None
}

fn diff_op_decl(a: &OpDecl, b: &OpDecl, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_type(&a.ty, &b.ty, &format!("{path}.ty")));
    None
}

fn diff_ctor_decl(a: &CtorDecl, b: &CtorDecl, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_type(&a.ty, &b.ty, &format!("{path}.ty")));
    None
}

fn diff_clause(a: &Clause, b: &Clause, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.patterns,
        &b.patterns,
        &format!("{path}.patterns"),
        diff_pattern
    ));
    check!(diff_expr(&a.body, &b.body, &format!("{path}.body")));
    None
}

fn diff_field(a: &Field, b: &Field, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_opt(
        a.ty.as_ref(),
        b.ty.as_ref(),
        &format!("{path}.ty"),
        diff_type
    ));
    check!(diff_opt(
        a.session.as_ref(),
        b.session.as_ref(),
        &format!("{path}.session"),
        diff_session
    ));
    None
}

fn diff_session(a: &SessionType, b: &SessionType, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.peer, &b.peer, &format!("{path}.peer")));
    check!(diff_opt(
        a.payload.as_deref(),
        b.payload.as_deref(),
        &format!("{path}.payload"),
        diff_type
    ));
    check!(diff_opt(
        a.next.as_deref(),
        b.next.as_deref(),
        &format!("{path}.next"),
        diff_session
    ));
    check!(diff_slice(
        &a.branches,
        &b.branches,
        &format!("{path}.branches"),
        diff_session_branch
    ));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    None
}

fn diff_session_branch(a: &SessionBranch, b: &SessionBranch, path: &str) -> Option<String> {
    check!(diff_eq(&a.label, &b.label, &format!("{path}.label")));
    check!(diff_session(&a.body, &b.body, &format!("{path}.body")));
    None
}

fn diff_pattern(a: &Pattern, b: &Pattern, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_eq(&a.lit, &b.lit, &format!("{path}.lit")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_pattern
    ));
    None
}

fn diff_match_case(a: &MatchCase, b: &MatchCase, path: &str) -> Option<String> {
    check!(diff_slice(
        &a.patterns,
        &b.patterns,
        &format!("{path}.patterns"),
        diff_pattern
    ));
    check!(diff_expr(&a.body, &b.body, &format!("{path}.body")));
    None
}

fn diff_field_init(a: &FieldInit, b: &FieldInit, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_expr(&a.value, &b.value, &format!("{path}.value")));
    None
}

fn diff_expr(a: &Expr, b: &Expr, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_eq(&a.text, &b.text, &format!("{path}.text")));
    check!(diff_eq(&a.lit, &b.lit, &format!("{path}.lit")));
    check!(diff_eq(&a.mult, &b.mult, &format!("{path}.mult")));
    check!(diff_slice(
        &a.binders,
        &b.binders,
        &format!("{path}.binders"),
        diff_binder
    ));
    check!(diff_opt(
        a.fn_expr.as_deref(),
        b.fn_expr.as_deref(),
        &format!("{path}.fn_expr"),
        diff_expr
    ));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_expr
    ));
    check!(diff_opt(
        a.value.as_deref(),
        b.value.as_deref(),
        &format!("{path}.value"),
        diff_expr
    ));
    check!(diff_opt(
        a.body.as_deref(),
        b.body.as_deref(),
        &format!("{path}.body"),
        diff_expr
    ));
    check!(diff_opt(
        a.then_branch.as_deref(),
        b.then_branch.as_deref(),
        &format!("{path}.then_branch"),
        diff_expr
    ));
    check!(diff_opt(
        a.else_branch.as_deref(),
        b.else_branch.as_deref(),
        &format!("{path}.else_branch"),
        diff_expr
    ));
    check!(diff_opt(
        a.scrut.as_deref(),
        b.scrut.as_deref(),
        &format!("{path}.scrut"),
        diff_expr
    ));
    check!(diff_slice(
        &a.cases,
        &b.cases,
        &format!("{path}.cases"),
        diff_match_case
    ));
    check!(diff_opt(
        a.ty.as_ref(),
        b.ty.as_ref(),
        &format!("{path}.ty"),
        diff_type
    ));
    check!(diff_slice(
        &a.tactics,
        &b.tactics,
        &format!("{path}.tactics"),
        diff_tactic
    ));
    check!(diff_opt(
        a.pred.as_ref(),
        b.pred.as_ref(),
        &format!("{path}.pred"),
        diff_formula
    ));
    check!(diff_slice(
        &a.inits,
        &b.inits,
        &format!("{path}.inits"),
        diff_field_init
    ));
    None
}

fn diff_proof(a: &Proof, b: &Proof, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_slice(
        &a.tactics,
        &b.tactics,
        &format!("{path}.tactics"),
        diff_tactic
    ));
    check!(diff_opt(
        a.term.as_ref(),
        b.term.as_ref(),
        &format!("{path}.term"),
        diff_expr
    ));
    None
}

fn diff_tactic(a: &Tactic, b: &Tactic, path: &str) -> Option<String> {
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_eq
    ));
    check!(diff_slice(
        &a.terms,
        &b.terms,
        &format!("{path}.terms"),
        diff_expr
    ));
    None
}

fn diff_formula(a: &Formula, b: &Formula, path: &str) -> Option<String> {
    check!(diff_eq(&a.kind, &b.kind, &format!("{path}.kind")));
    check!(diff_eq(&a.op, &b.op, &format!("{path}.op")));
    check!(diff_eq(&a.name, &b.name, &format!("{path}.name")));
    check!(diff_slice(
        &a.vars,
        &b.vars,
        &format!("{path}.vars"),
        diff_eq
    ));
    check!(diff_opt(
        a.domain.as_deref(),
        b.domain.as_deref(),
        &format!("{path}.domain"),
        diff_type
    ));
    check!(diff_eq(
        &a.bound_op,
        &b.bound_op,
        &format!("{path}.bound_op")
    ));
    check!(diff_opt(
        a.bound.as_deref(),
        b.bound.as_deref(),
        &format!("{path}.bound"),
        diff_formula
    ));
    check!(diff_slice(
        &a.args,
        &b.args,
        &format!("{path}.args"),
        diff_formula
    ));
    None
}
