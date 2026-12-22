//! Structured lexical, parse, and macro-expansion diagnostics.

use std::fmt;
use std::ops::{Deref, DerefMut};

use hi_base::Span;
use hi_hash::Hash;

/// Inner payload of [`SyntaxError`], boxed so `Result<T, SyntaxError>` stays
/// compact (8-byte `Err`) on the recursive-descent hot path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxErrorData {
    pub message: String,
    pub file: Hash,
    pub offset: usize,
    pub line: usize,
    pub column: usize,
    pub span: Span,
    pub expected: Vec<String>,
}

/// A structured lexical, parse, or macro-expansion diagnostic.
/// `span` covers the offending text; `expected` lists the sorted, deduplicated
/// token spellings the parser would have accepted at the failure point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxError(Box<SyntaxErrorData>);

impl Deref for SyntaxError {
    type Target = SyntaxErrorData;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for SyntaxError {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl SyntaxError {
    pub fn new(
        message: impl Into<String>,
        line: usize,
        column: usize,
        offset: usize,
        file: Hash,
        expected: &[&str],
    ) -> Self {
        Self::new_span(message, line, column, offset, offset + 1, file, expected)
    }

    pub fn new_span(
        message: impl Into<String>,
        line: usize,
        column: usize,
        lo: usize,
        hi: usize,
        file: Hash,
        expected: &[&str],
    ) -> Self {
        let mut sorted: Vec<String> = expected.iter().map(|s| (*s).to_owned()).collect();
        sorted.sort();
        sorted.dedup();
        let hi = if hi <= lo { lo + 1 } else { hi };
        Self(Box::new(SyntaxErrorData {
            message: message.into(),
            file,
            offset: lo,
            line,
            column,
            span: Span::new(file, lo as u32, hi as u32),
            expected: sorted,
        }))
    }
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: {}",
            self.file.short_hex(),
            self.line,
            self.column,
            self.message
        )?;
        if !self.expected.is_empty() {
            write!(f, " (expected {})", self.expected.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for SyntaxError {}

/// Every diagnostic produced by a single lexing or parsing run, in source order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ErrorList(pub Vec<SyntaxError>);

impl ErrorList {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn push(&mut self, err: SyntaxError) {
        self.0.push(err);
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn as_slice(&self) -> &[SyntaxError] {
        &self.0
    }

    pub fn iter(&self) -> std::slice::Iter<'_, SyntaxError> {
        self.0.iter()
    }

    /// Orders errors by byte offset while preserving discovery order at equal offsets.
    pub fn sorted(mut self) -> Self {
        self.0.sort_by_key(|e| e.offset);
        self
    }
}

impl From<SyntaxError> for ErrorList {
    fn from(err: SyntaxError) -> Self {
        Self(vec![err])
    }
}

impl From<Vec<SyntaxError>> for ErrorList {
    fn from(errs: Vec<SyntaxError>) -> Self {
        Self(errs)
    }
}

impl IntoIterator for ErrorList {
    type Item = SyntaxError;
    type IntoIter = std::vec::IntoIter<SyntaxError>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a ErrorList {
    type Item = &'a SyntaxError;
    type IntoIter = std::slice::Iter<'a, SyntaxError>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl fmt::Display for ErrorList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, err) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str("\n")?;
            }
            write!(f, "{err}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ErrorList {}

/// Locates a diagnostic for a CST node by its span in the file's normalized source.
pub fn error_at(source: &[u8], file_hash: Hash, span: Span, msg: impl Into<String>) -> SyntaxError {
    let lo = span.lo as usize;
    let hi = span.hi as usize;
    let (line, col) = line_column(source, lo);
    SyntaxError::new_span(msg, line, col, lo, hi, file_hash, &[])
}

/// Converts a byte offset to a 1-based `(line, column)` with 8-space tab stops,
/// counting Unicode scalar values.
pub fn line_column(src: &[u8], off: usize) -> (usize, usize) {
    let off = off.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    let mut i = 0usize;
    while i < off {
        let c = src[i];
        match c {
            b'\n' => {
                line += 1;
                col = 1;
                i += 1;
            }
            b'\r' => {
                line += 1;
                col = 1;
                i += 1;
                if i < off && src[i] == b'\n' {
                    i += 1;
                }
            }
            b'\t' => {
                col = ((col - 1) / 8 + 1) * 8 + 1;
                i += 1;
            }
            0..=0x7F => {
                col += 1;
                i += 1;
            }
            _ => {
                i += 1;
                while i < off && (src[i] & 0xC0) == 0x80 {
                    i += 1;
                }
                col += 1;
            }
        }
    }
    (line, col)
}
