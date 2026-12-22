//! SMT-LIB2 S-expression validation, unsat-core token parsing, and model binding extraction.

use std::collections::BTreeMap;

/// Validates that `payload` is a single balanced SMT-LIB2 S-expression
/// suitable as a `(get-model)` response, containing no `(error "...")` forms
/// and no trailing tokens.
pub(crate) fn validate_model_payload(payload: &str) -> bool {
    let bytes = payload.as_bytes();
    let mut i = skip_ws_and_comments(bytes, 0);
    if bytes.get(i) != Some(&b'(') {
        return false;
    }

    let mut depth: usize = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                i += 1;
                if starts_with_error_head(bytes, i) {
                    return false;
                }
                depth += 1;
            }
            b')' => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
                i += 1;
                if depth == 0 {
                    break;
                }
            }
            b'"' => {
                i = match scan_string_literal(bytes, i) {
                    Some(next) => next,
                    None => return false,
                };
            }
            b'|' => {
                i = match scan_quoted_symbol(bytes, i) {
                    Some(next) => next,
                    None => return false,
                };
            }
            b';' => {
                i = skip_comment(bytes, i);
            }
            _ => {
                i += 1;
            }
        }
    }

    if depth != 0 {
        return false;
    }

    i = skip_ws_and_comments(bytes, i);
    i == bytes.len()
}

/// Parses an SMT-LIB2 `(get-unsat-core)` response `(<symbol>*)`.
///
/// Rejects malformed lists, nested S-expressions, string literals (including
/// `(error "...")`), and trailing tokens.
pub(crate) fn parse_unsat_core(payload: &str) -> Option<Vec<String>> {
    let bytes = payload.as_bytes();
    let mut i = skip_ws_and_comments(bytes, 0);
    if bytes.get(i) != Some(&b'(') {
        return None;
    }
    i += 1;

    if starts_with_error_head(bytes, i) {
        return None;
    }

    let mut core = Vec::new();
    loop {
        i = skip_ws_and_comments(bytes, i);
        let &b = bytes.get(i)?;
        match b {
            b')' => {
                i += 1;
                break;
            }
            b'(' | b'"' => return None,
            b'|' => {
                let start = i + 1;
                let end_quote = scan_quoted_symbol(bytes, i)?;
                // `end_quote` points one past the closing '|'.
                core.push(payload[start..end_quote - 1].to_owned());
                i = end_quote;
            }
            _ => {
                let start = i;
                while i < bytes.len() && !is_delimiter(bytes[i]) {
                    i += 1;
                }
                core.push(payload[start..i].to_owned());
            }
        }
    }

    i = skip_ws_and_comments(bytes, i);
    if i != bytes.len() {
        return None;
    }

    Some(core)
}

/// Parses nullary integer bindings `(define-fun <name> () Int <int>)` from an
/// SMT-LIB2 `(get-model)` response into a deterministic map.
///
/// Handles both standard SMT-LIB 2.6 `((define-fun ...) ...)` and legacy
/// `(model (define-fun ...) ...)` wrappers, quoted symbols `|...|`, non-negative
/// literals, and negative values written `(- N)` (including `i128::MIN`).
/// Non-`Int` or parameterized definitions are cleanly skipped.
#[must_use]
pub fn parse_model_bindings(model: &str) -> BTreeMap<String, i128> {
    let mut bindings = BTreeMap::new();
    let bytes = model.as_bytes();
    let mut i = skip_ws_and_comments(bytes, 0);
    if bytes.get(i) != Some(&b'(') {
        return bindings;
    }
    i += 1;
    i = skip_ws_and_comments(bytes, i);

    // Optional legacy `(model ...)` head symbol.
    if let Some((head, next)) = read_symbol(model, bytes, i)
        && head == "model"
    {
        i = next;
    }

    loop {
        i = skip_ws_and_comments(bytes, i);
        match bytes.get(i) {
            Some(&b')') | None => break,
            Some(&b'(') => {
                let Some(end) = skip_sexp(bytes, i) else {
                    break;
                };
                if let Some((name, val)) = parse_define_fun_int(model, &bytes[..end], i) {
                    bindings.insert(name, val);
                }
                i = end;
            }
            Some(_) => {
                let Some(end) = skip_sexp(bytes, i) else {
                    break;
                };
                i = end;
            }
        }
    }

    bindings
}

fn parse_define_fun_int(src: &str, bytes: &[u8], start: usize) -> Option<(String, i128)> {
    debug_assert_eq!(bytes.get(start), Some(&b'('));
    let mut i = skip_ws_and_comments(bytes, start + 1);
    let (head, next) = read_symbol(src, bytes, i)?;
    if head != "define-fun" {
        return None;
    }
    i = skip_ws_and_comments(bytes, next);

    // Function / constant name (simple or quoted symbol).
    let (name, next) = read_symbol(src, bytes, i)?;
    i = skip_ws_and_comments(bytes, next);

    // Must be nullary: empty parameter list `()`.
    if bytes.get(i) != Some(&b'(') {
        return None;
    }
    i = skip_ws_and_comments(bytes, i + 1);
    if bytes.get(i) != Some(&b')') {
        return None;
    }
    i = skip_ws_and_comments(bytes, i + 1);

    // Return sort must be `Int`.
    let (sort, next) = read_symbol(src, bytes, i)?;
    if sort != "Int" {
        return None;
    }
    i = skip_ws_and_comments(bytes, next);

    // Integer body expression.
    let (val, next) = parse_int_sexp(src, bytes, i)?;
    i = skip_ws_and_comments(bytes, next);
    if bytes.get(i) != Some(&b')') {
        return None;
    }
    Some((name, val))
}

fn read_symbol(src: &str, bytes: &[u8], i: usize) -> Option<(String, usize)> {
    let &b = bytes.get(i)?;
    match b {
        b'(' | b')' | b'"' | b';' => None,
        b'|' => {
            let end = scan_quoted_symbol(bytes, i)?;
            Some((src[i + 1..end - 1].to_owned(), end))
        }
        _ => {
            let start = i;
            let mut j = i;
            while j < bytes.len() && !is_delimiter(bytes[j]) {
                j += 1;
            }
            if j == start {
                None
            } else {
                Some((src[start..j].to_owned(), j))
            }
        }
    }
}

fn parse_int_sexp(src: &str, bytes: &[u8], mut i: usize) -> Option<(i128, usize)> {
    i = skip_ws_and_comments(bytes, i);
    let &b = bytes.get(i)?;
    if b == b'(' {
        i = skip_ws_and_comments(bytes, i + 1);
        if bytes.get(i) == Some(&b'-') && bytes.get(i + 1).is_some_and(|&c| is_delimiter(c)) {
            i = skip_ws_and_comments(bytes, i + 1);
            // Parse unsigned magnitude directly so `(- 170141183460469231731687303715884105728)` (`i128::MIN`) works.
            if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                let start = i;
                while i < bytes.len() && !is_delimiter(bytes[i]) {
                    i += 1;
                }
                let mag = src[start..i].parse::<u128>().ok()?;
                let end = skip_ws_and_comments(bytes, i);
                if bytes.get(end) != Some(&b')') {
                    return None;
                }
                let val = negate_u128_to_i128(mag)?;
                return Some((val, end + 1));
            }
            let (inner, next) = parse_int_sexp(src, bytes, i)?;
            let end = skip_ws_and_comments(bytes, next);
            if bytes.get(end) != Some(&b')') {
                return None;
            }
            return Some((inner.checked_neg()?, end + 1));
        }
        // Parenthesized integer expression `(N)`.
        let (inner, next) = parse_int_sexp(src, bytes, i)?;
        let end = skip_ws_and_comments(bytes, next);
        if bytes.get(end) != Some(&b')') {
            return None;
        }
        return Some((inner, end + 1));
    }

    let start = i;
    while i < bytes.len() && !is_delimiter(bytes[i]) {
        i += 1;
    }
    let tok = &src[start..i];
    if let Some(rest) = tok.strip_prefix('-') {
        let mag = rest.parse::<u128>().ok()?;
        let val = negate_u128_to_i128(mag)?;
        Some((val, i))
    } else {
        let val = tok.parse::<i128>().ok()?;
        Some((val, i))
    }
}

#[inline]
fn negate_u128_to_i128(mag: u128) -> Option<i128> {
    const MIN_MAG: u128 = 1u128 << 127;
    if mag == MIN_MAG {
        Some(i128::MIN)
    } else if mag < MIN_MAG {
        Some(-(mag as i128))
    } else {
        None
    }
}

fn skip_sexp(bytes: &[u8], mut i: usize) -> Option<usize> {
    i = skip_ws_and_comments(bytes, i);
    let &b = bytes.get(i)?;
    match b {
        b'(' => {
            let mut depth = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b'(' => {
                        depth += 1;
                        i += 1;
                    }
                    b')' => {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            return Some(i);
                        }
                    }
                    b'"' => i = scan_string_literal(bytes, i)?,
                    b'|' => i = scan_quoted_symbol(bytes, i)?,
                    b';' => i = skip_comment(bytes, i),
                    _ => i += 1,
                }
            }
            None
        }
        b'"' => scan_string_literal(bytes, i),
        b'|' => scan_quoted_symbol(bytes, i),
        b')' => None,
        _ => {
            while i < bytes.len() && !is_delimiter(bytes[i]) {
                i += 1;
            }
            Some(i)
        }
    }
}

#[inline]
fn is_delimiter(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'(' | b')' | b'"' | b';' | b'|')
}

fn skip_comment(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i] != b'\n' {
        i += 1;
    }
    i
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if bytes[i] == b';' {
            i = skip_comment(bytes, i);
        } else {
            break;
        }
    }
    i
}

/// Scans an SMT-LIB 2.6 string literal starting at `bytes[start] == b'"'`,
/// respecting `""` as an escaped double-quote.
fn scan_string_literal(bytes: &[u8], start: usize) -> Option<usize> {
    debug_assert_eq!(bytes.get(start), Some(&b'"'));
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            if bytes.get(i + 1) == Some(&b'"') {
                i += 2;
                continue;
            }
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Scans an SMT-LIB 2.6 quoted symbol `|...|` starting at `bytes[start] == b'|'`.
/// Backslashes are forbidden inside quoted symbols per SMT-LIB 2.6 §3.1.
fn scan_quoted_symbol(bytes: &[u8], start: usize) -> Option<usize> {
    debug_assert_eq!(bytes.get(start), Some(&b'|'));
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'|' => return Some(i + 1),
            b'\\' => return None,
            _ => i += 1,
        }
    }
    None
}

/// Returns `true` if the slice starting immediately after `(` begins an
/// SMT-LIB2 `(error "...")` response.
fn starts_with_error_head(bytes: &[u8], after_lparen: usize) -> bool {
    let i = skip_ws_and_comments(bytes, after_lparen);
    let Some(rest) = bytes.get(i..) else {
        return false;
    };
    if !rest.starts_with(b"error") {
        return false;
    }
    let after_kw = i + b"error".len();
    match bytes.get(after_kw) {
        Some(&b) if is_delimiter(b) => {
            let next = skip_ws_and_comments(bytes, after_kw);
            bytes.get(next) == Some(&b'"')
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_validation_accepts_valid_smtlib_models() {
        assert!(validate_model_payload("()"));
        assert!(validate_model_payload(
            "(\n  (define-fun x () Int (- 1))\n)"
        ));
        assert!(validate_model_payload(
            "(model\n  (define-fun x () Int 0)\n)"
        ));
        assert!(validate_model_payload(
            "(\n  (define-fun s () String \"unbalanced ( \"\" ) parens\")\n)"
        ));
        assert!(validate_model_payload(
            "(\n  (define-fun |x (1)| () Int 42) ; trailing comment\n)"
        ));
        // User-defined function named `error` in a model is NOT an SMT-LIB2 `(error "...")`.
        assert!(validate_model_payload(
            "(\n  (define-fun error () Int 0)\n)"
        ));
    }

    #[test]
    fn model_validation_rejects_errors_and_malformed() {
        assert!(!validate_model_payload(""));
        assert!(!validate_model_payload("(error \"no model\")"));
        assert!(!validate_model_payload("( error \"no model\" )"));
        assert!(!validate_model_payload(
            "(\n  (define-fun x () Int 1)\n  (error \"incomplete\")\n)"
        ));
        assert!(!validate_model_payload("((define-fun x () Int 1)"));
        assert!(!validate_model_payload("((define-fun x () Int 1)) trailing"));
        assert!(!validate_model_payload(
            "((define-fun x () Int 1))\n((define-fun y () Int 2))"
        ));
        assert!(!validate_model_payload("((define-fun s () String \"unclosed))"));
    }

    #[test]
    fn unsat_core_parsing() {
        assert_eq!(parse_unsat_core("()"), Some(vec![]));
        assert_eq!(
            parse_unsat_core("(h0 h1 goal)"),
            Some(vec!["h0".into(), "h1".into(), "goal".into()])
        );
        assert_eq!(
            parse_unsat_core("(  h0\n\t|my hyp| ; comment\n  goal )"),
            Some(vec!["h0".into(), "my hyp".into(), "goal".into()])
        );
        assert_eq!(parse_unsat_core("(error \"invalid assertion\")"), None);
        assert_eq!(parse_unsat_core("(h0 h1"), None);
        assert_eq!(parse_unsat_core("(h0 h1) extra"), None);
        assert_eq!(parse_unsat_core("(h0 (h1))"), None);
        assert_eq!(parse_unsat_core("h0 h1"), None);
        assert_eq!(parse_unsat_core(""), None);
    }

    #[test]
    fn model_bindings_parses_standard_and_legacy_smtlib_models() {
        let std_model = "\
(
  (define-fun x () Int 42)
  (define-fun y () Int (- 17))
  (define-fun z () Int 0)
  (define-fun flag () Bool true)
  (define-fun msg () String \"hello (world)\")
  (define-fun f ((a Int)) Int (+ a 1))
  (define-fun |quoted var| () Int (- 170141183460469231731687303715884105728))
  (define-fun big_pos () Int 170141183460469231731687303715884105727) ; i128::MAX
)";
        let bindings = parse_model_bindings(std_model);
        assert_eq!(bindings.len(), 5);
        assert_eq!(bindings.get("x"), Some(&42));
        assert_eq!(bindings.get("y"), Some(&-17));
        assert_eq!(bindings.get("z"), Some(&0));
        assert_eq!(bindings.get("quoted var"), Some(&i128::MIN));
        assert_eq!(bindings.get("big_pos"), Some(&i128::MAX));
        assert!(!bindings.contains_key("flag"));
        assert!(!bindings.contains_key("msg"));
        assert!(!bindings.contains_key("f"));

        // Legacy Z3 `(model ...)` wrapper format.
        let legacy = "(model\n  (define-fun a () Int (- 1))\n  (define-fun b () Int 99)\n)";
        let lb = parse_model_bindings(legacy);
        assert_eq!(lb.get("a"), Some(&-1));
        assert_eq!(lb.get("b"), Some(&99));

        // Empty / malformed returns empty map cleanly.
        assert!(parse_model_bindings("()").is_empty());
        assert!(parse_model_bindings("").is_empty());
        assert!(parse_model_bindings("(error \"no model\")").is_empty());
    }
}
