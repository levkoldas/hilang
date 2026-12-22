//! Class law checker for algebraic/data-type domains (§30.4, §33.4, §34.3).
//!
//! Every instance of a law-bearing class (such as `Codec`, `Measured`, or a
//! provenance semiring) must be accompanied by kernel-proved theorems matching
//! the class's law statements on their canonical proof goals.

use std::collections::BTreeMap;

use hi_base::{DetHashMap, det_map};
use hi_kernel::ast::{CoreDiagnostic, Decl, TermKind};

use crate::view::{DomainView, base_name, diagnostic};

/// One required law of a class.
///
/// `statement` uses `I` as a placeholder for the instance name and `$1`, `$2`, …
/// for universally quantified distinct theorem variables.
#[derive(Debug, Clone, Copy)]
pub struct Law {
    pub name: &'static str,
    pub statement: &'static str,
}

/// An instance declaration paired with the theorems proving each required law.
#[derive(Debug, Clone)]
pub struct LawInstance<'a> {
    pub decl: &'a Decl,
    pub proved: BTreeMap<String, String>,
}

/// Returns all instances of `class` (qualified type name, e.g. `std::codec::Codec`) in `view`.
pub fn instances<'a>(view: &'a DomainView, class: &str) -> Vec<&'a Decl> {
    view.data
        .decls
        .iter()
        .filter(|d| {
            d.kind == "fn"
                && d.params.is_empty()
                && d.result
                    .as_deref()
                    .is_some_and(|r| r.kind == TermKind::Con && r.name == class)
        })
        .collect()
}

/// Checks that every instance of `class` has a kernel-proved theorem for every law in `laws`.
pub fn check_laws<'a>(
    view: &'a DomainView,
    class: &str,
    laws: &[Law],
    code: &str,
) -> Result<Vec<LawInstance<'a>>, CoreDiagnostic> {
    let mut out = Vec::new();
    for inst in instances(view, class) {
        let mut proved = BTreeMap::new();
        for law in laws {
            let mut found = None;
            for d in &view.data.decls {
                if d.kind == "theorem"
                    && let Some(proof) = d.proof.as_deref()
                    && match_law_goal(law.statement, &inst.name, &proof.goal)
                {
                    found = Some(d.name.clone());
                    break;
                }
            }
            match found {
                Some(thm) => {
                    proved.insert(law.name.to_string(), thm);
                }
                None => {
                    let expected = replace_instance_token(law.statement, &inst.name);
                    return Err(diagnostic(
                        code,
                        inst.span,
                        format!(
                            "instance {} of {} has no proved {} law: a theorem `{expected}` is required",
                            inst.name,
                            base_name(class),
                            law.name,
                        ),
                    ));
                }
            }
        }
        out.push(LawInstance { decl: inst, proved });
    }
    Ok(out)
}

#[derive(Debug)]
enum LawToken {
    Literal(String),
    Var(String),
}

fn tokenize_law(statement: &str, inst: &str) -> Vec<LawToken> {
    let mut tokens = Vec::new();
    let mut lit = String::new();
    let bytes = statement.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
            if !lit.is_empty() {
                tokens.push(LawToken::Literal(std::mem::take(&mut lit)));
            }
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            tokens.push(LawToken::Var(statement[start..i].to_string()));
            continue;
        }
        if bytes[i] == b'I' {
            let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let next_ok = i + 1 == bytes.len() || !is_ident_char(bytes[i + 1]);
            if prev_ok && next_ok {
                lit.push_str(inst);
                i += 1;
                continue;
            }
        }
        let ch = statement[i..].chars().next().unwrap();
        lit.push(ch);
        i += ch.len_utf8();
    }
    if !lit.is_empty() {
        tokens.push(LawToken::Literal(lit));
    }
    tokens
}

fn replace_instance_token(statement: &str, inst: &str) -> String {
    let mut out = String::with_capacity(statement.len() + inst.len());
    let bytes = statement.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'I' {
            let prev_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let next_ok = i + 1 == bytes.len() || !is_ident_char(bytes[i + 1]);
            if prev_ok && next_ok {
                out.push_str(inst);
                i += 1;
                continue;
            }
        }
        let ch = statement[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_var_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_var_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'\'')
}

/// Matches a canonical theorem `goal` against a law `statement` specialized to `inst`.
pub fn match_law_goal(statement: &str, inst: &str, goal: &str) -> bool {
    let tokens = tokenize_law(statement, inst);
    let mut bound: DetHashMap<String, String> = det_map();
    match_tokens(&tokens, goal, &mut bound)
}

fn match_tokens(tokens: &[LawToken], rem: &str, bound: &mut DetHashMap<String, String>) -> bool {
    let Some((first, rest)) = tokens.split_first() else {
        if !rem.is_empty() {
            return false;
        }
        // Distinct law variables must bind to distinct theorem variables.
        let mut seen: DetHashMap<&str, &str> = det_map();
        for (k, v) in bound.iter() {
            if let Some(&prev_k) = seen.get(v.as_str())
                && prev_k != k.as_str()
            {
                return false;
            }
            seen.insert(v.as_str(), k.as_str());
        }
        return true;
    };

    match first {
        LawToken::Literal(lit) => match rem.strip_prefix(lit.as_str()) {
            Some(after) => match_tokens(rest, after, bound),
            None => false,
        },
        LawToken::Var(var_name) => {
            let bytes = rem.as_bytes();
            if bytes.is_empty() || !is_var_start(bytes[0]) {
                return false;
            }
            let mut end = 1;
            while end < bytes.len() && is_var_cont(bytes[end]) {
                end += 1;
            }
            // Try longest identifier match down to 1 (handles adjacent tokens).
            for len in (1..=end).rev() {
                let candidate = &rem[..len];
                if let Some(prev) = bound.get(var_name) {
                    if prev == candidate && match_tokens(rest, &rem[len..], bound) {
                        return true;
                    }
                } else {
                    bound.insert(var_name.clone(), candidate.to_string());
                    if match_tokens(rest, &rem[len..], bound) {
                        return true;
                    }
                    bound.remove(var_name);
                }
            }
            false
        }
    }
}
