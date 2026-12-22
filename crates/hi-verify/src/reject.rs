//! Reject fixture expectation parser and Rayon-parallel reject suite runner.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use hi_base::Diagnostic;
use hi_compiler::Options;
use rayon::prelude::*;

use crate::error::{Case, VerifyError};
use crate::source::{Program, first_error_diag, format_diag};

/// Comment prefix declaring the diagnostic a reject fixture must fail with:
/// `// expect-error: E.CODE [kernel-code=...] [line=N] [message="..."]`
pub const EXPECT_PREFIX: &str = "// expect-error:";

/// Declared diagnostic expectation for a negative/reject fixture.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Expectation {
    pub code: String,
    pub kernel_code: String,
    pub line: u32,
    pub message: String,
}

impl fmt::Display for Expectation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.code)?;
        if !self.kernel_code.is_empty() {
            write!(f, " kernel-code={}", self.kernel_code)?;
        }
        if self.line != 0 {
            write!(f, " line={}", self.line)?;
        }
        if !self.message.is_empty() {
            write!(f, " message={:?}", self.message)?;
        }
        Ok(())
    }
}

/// Reports whether `src` contains an `// expect-error:` directive line.
#[must_use]
pub fn declares_rejection(src: &[u8]) -> bool {
    let text = String::from_utf8_lossy(src);
    text.lines()
        .any(|line| line.trim().starts_with(EXPECT_PREFIX))
}

/// Parses the single `// expect-error:` directive line from `src`.
pub fn parse_expectation(src: &[u8]) -> Result<Expectation, VerifyError> {
    let text = String::from_utf8_lossy(src);
    let mut found: Option<Expectation> = None;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix(EXPECT_PREFIX) else {
            continue;
        };
        if found.is_some() {
            return Err(VerifyError::msg(format!(
                "line {}: a second {:?} line",
                idx + 1,
                EXPECT_PREFIX
            )));
        }
        let exp = parse_expect_fields(rest)
            .map_err(|e| VerifyError::msg(format!("line {}: {e}", idx + 1)))?;
        found = Some(exp);
    }
    found.ok_or_else(|| {
        VerifyError::msg(format!(
            "no {:?} line declares the expected diagnostic",
            EXPECT_PREFIX
        ))
    })
}

fn parse_expect_fields(raw: &str) -> Result<Expectation, String> {
    let mut s = raw.trim();
    let (code, tail) = split_once_ws(s);
    if !code.starts_with("E.") {
        return Err(format!(
            "the first field {code:?} is not a diagnostic code (E.…)"
        ));
    }
    let mut exp = Expectation {
        code: code.to_owned(),
        ..Expectation::default()
    };
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    s = tail.trim_start();
    while !s.is_empty() {
        let Some((key, rest)) = s.split_once('=') else {
            return Err(format!("field {s:?} is not key=value"));
        };
        if key.is_empty() || key.contains([' ', '\t']) {
            return Err(format!("field {s:?} is not key=value"));
        }
        if !seen.insert(key) {
            return Err(format!("field {key} given twice"));
        }
        let (value, next) = if rest.starts_with('"') {
            parse_quoted(rest).map_err(|e| format!("field {key}: {e}"))?
        } else {
            let (v, rem) = split_once_ws(rest);
            (v.to_owned(), rem)
        };
        if value.is_empty() {
            return Err(format!("field {key} is empty"));
        }
        match key {
            "kernel-code" => exp.kernel_code = value,
            "line" => {
                let n: u32 = value
                    .parse()
                    .map_err(|_| format!("line {value:?} is not a line number"))?;
                if n < 1 {
                    return Err(format!("line {value:?} is not a line number"));
                }
                exp.line = n;
            }
            "message" => exp.message = value,
            _ => {
                return Err(format!(
                    "unknown field {key} (want kernel-code, line or message)"
                ));
            }
        }
        s = next.trim_start();
    }
    Ok(exp)
}

fn split_once_ws(s: &str) -> (&str, &str) {
    match s.find([' ', '\t']) {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    }
}

fn parse_quoted(s: &str) -> Result<(String, &str), String> {
    let mut chars = s.char_indices();
    match chars.next() {
        Some((_, '"')) => {}
        _ => return Err("expected opening quote".to_owned()),
    }
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Ok((out, &s[idx + 1..])),
            '\\' => {
                let Some((_, esc)) = chars.next() else {
                    return Err("unterminated escape sequence".to_owned());
                };
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '0' => out.push('\0'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
            other => out.push(other),
        }
    }
    Err("unterminated quoted string".to_owned())
}

impl Expectation {
    /// Verifies that the first error diagnostic in `diags` matches `self`.
    pub fn check(&self, diags: &[Diagnostic]) -> Result<(), String> {
        let Some(d) = first_error_diag(diags) else {
            return Err("the report has no error diagnostic".to_owned());
        };
        let mut diff = Vec::new();
        if d.code != self.code {
            diff.push(format!("code {}, want {}", d.code, self.code));
        }
        let kc = d
            .facts
            .iter()
            .find(|f| f.kind == "kernel-code")
            .map(|f| f.value.as_str())
            .unwrap_or("");
        if kc != self.kernel_code {
            diff.push(format!("kernel-code {:?}, want {:?}", kc, self.kernel_code));
        }
        if d.span.line != self.line {
            diff.push(format!("line {}, want {}", d.span.line, self.line));
        }
        if !self.message.is_empty() && !d.message.contains(&self.message) {
            diff.push(format!("the message does not contain {:?}", self.message));
        }
        if !diff.is_empty() {
            return Err(format!("{}: {}", diff.join("; "), format_diag(d)));
        }
        Ok(())
    }
}

/// Compiles reject fixture `src` with `--emit=check` and verifies it fails
/// with the exact diagnostic declared by its `// expect-error:` directive.
pub fn check_rejection(
    path: &Path,
    src: &[u8],
    opt: &Options,
) -> Result<(Expectation, String), String> {
    let want = parse_expectation(src).map_err(|e| e.to_string())?;
    let mut o = opt.clone();
    o.emit = "check".to_owned();
    o.source_path = Some(path.to_path_buf());
    match hi_compiler::compile(src, &o) {
        Ok(_) => Err(format!("accepted; want {want}")),
        Err(cerr) => {
            if let Err(msg) = want.check(&cerr.diagnostics) {
                return Err(format!("rejected for another reason: {msg}"));
            }
            let detail = first_error_diag(&cerr.diagnostics)
                .map(format_diag)
                .unwrap_or(cerr.message);
            Ok((want, detail))
        }
    }
}

/// Runs a single reject fixture case.
#[must_use]
pub fn reject(path: &Path, src: &[u8], opt: &Options) -> Case {
    let name = path.to_string_lossy().into_owned();
    match check_rejection(path, src, opt) {
        Ok((_, detail)) => Case::pass(name, "reject", "", detail),
        Err(err) => Case::fail(name, "reject", "", err),
    }
}

/// Validates every reject fixture in parallel via Rayon, preserving fixture order.
#[must_use]
pub fn reject_suite(fixtures: &[Program]) -> Vec<Case> {
    fixtures
        .par_iter()
        .map(|f| reject(&f.path, &f.src, &f.opt))
        .collect()
}
