//! Lexer and layer-1 offside layout (`TokenLayout`) for HILANG.

use std::borrow::Cow;

use hi_base::Span;
use hi_hash::Hash;

use crate::cst::{CommentKind, Token, TokenKind};
use crate::errors::{ErrorList, SyntaxError};
use crate::nfc::normalize;

/// Sorted list of all reserved keywords in HILANG.
pub const KEYWORDS: &[&str] = &[
    "Array",
    "Prop",
    "SProp",
    "Stream",
    "Type",
    "alloc",
    "allocation",
    "as",
    "assume",
    "atom",
    "atomic",
    "borrow",
    "by",
    "cap",
    "comptime",
    "constant_time",
    "consume",
    "data",
    "decreases",
    "decreasing_by",
    "div",
    "drop",
    "effect",
    "else",
    "ensures",
    "erased",
    "exn",
    "false",
    "flow",
    "fn",
    "handle",
    "handler",
    "hash",
    "if",
    "import",
    "in",
    "inl",
    "inr",
    "instance",
    "io",
    "lemma",
    "lens",
    "let",
    "let0",
    "let1",
    "linear",
    "macro",
    "match",
    "max",
    "measure",
    "min",
    "module",
    "multishot",
    "net",
    "no_alloc",
    "no_race",
    "no_syscall",
    "oneshot",
    "op",
    "partial",
    "perform",
    "proof_budget",
    "protocol",
    "pure",
    "quote",
    "refl",
    "region",
    "requires",
    "resume",
    "revise",
    "revoke",
    "sess",
    "solver",
    "stack",
    "state",
    "synchronous",
    "termination_by",
    "then",
    "theorem",
    "tick",
    "total",
    "true",
    "type",
    "unquote",
    "unrestricted",
    "where",
    "with",
];

/// Returns all reserved keywords in sorted order.
pub const fn keywords() -> &'static [&'static str] {
    KEYWORDS
}

/// Reports whether `s` is a reserved keyword.
#[inline]
pub fn is_keyword(s: &str) -> bool {
    matches!(
        s,
        "module"
            | "import"
            | "where"
            | "as"
            | "hash"
            | "effect"
            | "handler"
            | "data"
            | "type"
            | "fn"
            | "let"
            | "let0"
            | "let1"
            | "in"
            | "if"
            | "multishot"
            | "oneshot"
            | "then"
            | "else"
            | "match"
            | "with"
            | "op"
            | "theorem"
            | "lemma"
            | "measure"
            | "by"
            | "total"
            | "partial"
            | "requires"
            | "ensures"
            | "decreases"
            | "termination_by"
            | "decreasing_by"
            | "allocation"
            | "stack"
            | "flow"
            | "constant_time"
            | "proof_budget"
            | "solver"
            | "no_race"
            | "no_syscall"
            | "no_alloc"
            | "region"
            | "borrow"
            | "consume"
            | "revoke"
            | "atomic"
            | "revise"
            | "protocol"
            | "cap"
            | "macro"
            | "comptime"
            | "quote"
            | "unquote"
            | "pure"
            | "linear"
            | "erased"
            | "unrestricted"
            | "true"
            | "false"
            | "perform"
            | "resume"
            | "drop"
            | "inl"
            | "inr"
            | "tick"
            | "synchronous"
            | "handle"
            | "min"
            | "max"
            | "instance"
            | "lens"
            | "SProp"
            | "Prop"
            | "Type"
            | "Stream"
            | "Array"
            | "refl"
            | "assume"
            | "sess"
            | "io"
            | "div"
            | "exn"
            | "alloc"
            | "state"
            | "net"
            | "atom"
    )
}

/// Compact internal token representation borrowing directly from NFC-normalized source.
#[derive(Debug, Clone)]
pub(crate) struct Lexeme<'a> {
    pub text: Cow<'a, str>,
    pub line: usize,
    pub column: usize,
    pub lo: usize,
    pub hi: usize,
    pub kind: TokenKind,
}

impl<'a> Lexeme<'a> {
    #[inline]
    pub fn span(&self, file: Hash) -> Span {
        Span::new(file, self.lo as u32, self.hi as u32)
    }

    pub const EOF: Lexeme<'static> = Lexeme {
        text: Cow::Borrowed(""),
        line: 0,
        column: 0,
        lo: 0,
        hi: 0,
        kind: TokenKind::Eof,
    };
}

/// Normalizes `src` to NFC, tokenizes it, and synthesizes `Newline`, `Indent`,
/// and `Dedent` tokens via the offside rule. Comments are retained as tokens.
pub fn lex(src: &[u8], file: Hash) -> Result<Vec<Token>, ErrorList> {
    let (tokens, errs) = lex_recover(src, file).map_err(ErrorList::from)?;
    if errs.is_empty() {
        Ok(tokens)
    } else {
        Err(errs)
    }
}

/// Like [`lex`], but returns both the token stream and any lexical/layout errors
/// encountered (failing early only on invalid UTF-8).
pub fn lex_recover(src: &[u8], file: Hash) -> Result<(Vec<Token>, ErrorList), SyntaxError> {
    let normalized = normalize(src).map_err(|mut e| {
        e.file = file;
        e.span.file = file;
        e
    })?;
    let text = std::str::from_utf8(&normalized).expect("normalize produces valid UTF-8");
    let mut layout = TokenLayout::for_tokens(&normalized, file);
    scan_tokens(text, file, &mut layout);
    layout.finish();
    let tokens = layout.out.expect("token output buffer initialized");
    Ok((tokens, layout.errs.sorted()))
}

/// Internal entry point used by the parser to avoid allocating owned `String`s for tokens.
pub(crate) fn lex_compact<'a>(src: &'a [u8], file: Hash) -> (Vec<Lexeme<'a>>, ErrorList) {
    let text = std::str::from_utf8(src).expect("normalized source is valid UTF-8");
    let mut layout = TokenLayout::for_compact(src, file);
    scan_tokens(text, file, &mut layout);
    layout.finish();
    (layout.compact, layout.errs)
}

#[inline]
fn token_capacity(src: &[u8]) -> usize {
    (src.len() / 3 + 8).min(4096)
}

fn scan_tokens<'a>(src: &'a str, file: Hash, layout: &mut TokenLayout<'a>) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while i < len {
        let start_lo = i;
        let start_line = line;
        let start_col = col;
        let c = bytes[i];

        if c == b'\n' || c == b'\r' {
            if c == b'\r' && i + 1 < len && bytes[i + 1] == b'\n' {
                i += 1;
            }
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if matches!(c, b' ' | b'\t' | b'\x0C' | b'\x0B') {
            if c == b'\t' {
                col = ((col - 1) / 8 + 1) * 8 + 1;
            } else {
                col += 1;
            }
            i += 1;
            continue;
        }

        // Line, doc, and proof-note comments: //, ///, //!
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let mut ckind = CommentKind::Line;
            if i + 2 < len && bytes[i + 2] == b'/' {
                ckind = CommentKind::Doc;
            } else if i + 2 < len && bytes[i + 2] == b'!' {
                ckind = CommentKind::ProofNote;
            }
            i += 2;
            if ckind != CommentKind::Line {
                i += 1;
            }
            let text_start = i;
            while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            let text = src[text_start..i].trim_end_matches([' ', '\t', '\r']);
            let tok_kind = match ckind {
                CommentKind::Doc => TokenKind::DocComment,
                CommentKind::ProofNote => TokenKind::ProofNote,
                _ => TokenKind::Comment,
            };
            col += src[start_lo..i].chars().count();
            layout.push(Lexeme {
                kind: tok_kind,
                text: Cow::Borrowed(text),
                line: start_line,
                column: start_col,
                lo: start_lo,
                hi: i,
            });
            continue;
        }

        // Nested block comments: /* ... */
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            let mut j = i + 2;
            col += 2;
            while j < len && depth > 0 {
                if j + 1 < len && bytes[j] == b'/' && bytes[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                    col += 2;
                    continue;
                }
                if j + 1 < len && bytes[j] == b'*' && bytes[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                    col += 2;
                    continue;
                }
                let b = bytes[j];
                if b == b'\n' {
                    line += 1;
                    col = 1;
                    j += 1;
                } else if b == b'\r' {
                    line += 1;
                    col = 1;
                    j += 1;
                    if j < len && bytes[j] == b'\n' {
                        j += 1;
                    }
                } else if b == b'\t' {
                    col = ((col - 1) / 8 + 1) * 8 + 1;
                    j += 1;
                } else if b < 0x80 {
                    col += 1;
                    j += 1;
                } else {
                    let ch = src[j..].chars().next().unwrap();
                    col += 1;
                    j += ch.len_utf8();
                }
            }
            if depth != 0 {
                layout.fail(SyntaxError::new(
                    "unterminated block comment",
                    start_line,
                    start_col,
                    start_lo,
                    file,
                    &["*/"],
                ));
                layout.push(Lexeme {
                    kind: TokenKind::Invalid,
                    text: Cow::Borrowed(&src[i..j]),
                    line: start_line,
                    column: start_col,
                    lo: start_lo,
                    hi: j,
                });
                i = j;
                continue;
            }
            layout.push(Lexeme {
                kind: TokenKind::Comment,
                text: Cow::Borrowed(&src[i + 2..j - 2]),
                line: start_line,
                column: start_col,
                lo: start_lo,
                hi: j,
            });
            i = j;
            continue;
        }

        // String and character literals
        if c == b'"' || c == b'\'' {
            match scan_quoted(src, i, c, file, start_line, start_col) {
                Err((mut j, err)) => {
                    layout.fail(err);
                    while j < len && bytes[j] != b'\n' && bytes[j] != b'\r' {
                        j += 1;
                    }
                    col += src[i..j].chars().count();
                    layout.push(Lexeme {
                        kind: TokenKind::Invalid,
                        text: Cow::Borrowed(&src[i..j]),
                        line: start_line,
                        column: start_col,
                        lo: i,
                        hi: j,
                    });
                    i = j;
                }
                Ok((text, j)) => {
                    let mut kind = if c == b'\'' {
                        TokenKind::Char
                    } else {
                        TokenKind::String
                    };
                    if c == b'\'' && text.chars().count() != 1 {
                        layout.fail(SyntaxError::new(
                            "a character literal holds exactly one Unicode scalar value",
                            start_line,
                            start_col,
                            i,
                            file,
                            &[],
                        ));
                        kind = TokenKind::Invalid;
                    }
                    col += src[i..j].chars().count();
                    layout.push(Lexeme {
                        kind,
                        text,
                        line: start_line,
                        column: start_col,
                        lo: i,
                        hi: j,
                    });
                    i = j;
                }
            }
            continue;
        }

        // Standalone `_` is the wildcard symbol, never an identifier.
        if c == b'_'
            && (i + 1 == len
                || (ident_start(&src[i + 1..]) == 0 && !ident_continues_ascii(bytes[i + 1])))
        {
            col += 1;
            layout.push(Lexeme {
                kind: TokenKind::Symbol,
                text: Cow::Borrowed("_"),
                line: start_line,
                column: start_col,
                lo: i,
                hi: i + 1,
            });
            i += 1;
            continue;
        }

        // Identifiers, qualified identifiers (`a::b::c`), and keywords.
        let id_width = ident_start(&src[i..]);
        if id_width != 0 {
            let (mut j, mut extra) = ident_tail(src, i + id_width);
            extra += id_width - 1;
            let mut kind = TokenKind::Ident;
            while j + 2 < len && bytes[j] == b':' && bytes[j + 1] == b':' {
                let seg_width = ident_start(&src[j + 2..]);
                if seg_width == 0 {
                    break;
                }
                let (next_j, tail_extra) = ident_tail(src, j + 2 + seg_width);
                j = next_j;
                extra += seg_width - 1 + tail_extra;
                kind = TokenKind::QIdent;
            }
            let text = &src[i..j];
            if kind == TokenKind::Ident && is_keyword(text) {
                kind = TokenKind::Keyword;
            }
            col += (j - i) - extra;
            layout.push(Lexeme {
                kind,
                text: Cow::Borrowed(text),
                line: start_line,
                column: start_col,
                lo: i,
                hi: j,
            });
            i = j;
            continue;
        }

        // Integer (decimal, 0x hex, 0b binary) and float literals.
        if c.is_ascii_digit() {
            let mut j = i;
            let mut is_float = false;
            if c == b'0' && j + 1 < len && (bytes[j + 1] == b'x' || bytes[j + 1] == b'b') {
                let base = bytes[j + 1];
                j += 2;
                while j < len
                    && ((base == b'x' && bytes[j].is_ascii_hexdigit())
                        || (base == b'b' && (bytes[j] == b'0' || bytes[j] == b'1')))
                {
                    j += 1;
                }
            } else {
                while j < len && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                // A number right after `.` is a tuple/field projection (`t.2.2`), never a float.
                if j + 1 < len
                    && bytes[j] == b'.'
                    && bytes[j + 1].is_ascii_digit()
                    && (i == 0 || bytes[i - 1] != b'.')
                {
                    is_float = true;
                    j += 1;
                    while j < len && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                if j < len && (bytes[j] == b'e' || bytes[j] == b'E') {
                    let mut k = j + 1;
                    if k < len && (bytes[k] == b'+' || bytes[k] == b'-') {
                        k += 1;
                    }
                    if k < len && bytes[k].is_ascii_digit() {
                        is_float = true;
                        j = k;
                        while j < len && bytes[j].is_ascii_digit() {
                            j += 1;
                        }
                    }
                }
            }
            let kind = if is_float {
                TokenKind::Float
            } else {
                TokenKind::Int
            };
            col += j - i;
            layout.push(Lexeme {
                kind,
                text: Cow::Borrowed(&src[i..j]),
                line: start_line,
                column: start_col,
                lo: i,
                hi: j,
            });
            i = j;
            continue;
        }

        // Operators and punctuation symbols.
        if let Some(sym) = match_symbol(&src[i..]) {
            let n = sym.len();
            col += sym.chars().count();
            layout.push(Lexeme {
                kind: TokenKind::Symbol,
                text: Cow::Borrowed(sym),
                line: start_line,
                column: start_col,
                lo: i,
                hi: i + n,
            });
            i += n;
            continue;
        }

        let ch = src[i..].chars().next().unwrap();
        let size = ch.len_utf8();
        layout.fail(SyntaxError::new(
            format!("unexpected character {:?}", ch.to_string()),
            start_line,
            start_col,
            i,
            file,
            &[],
        ));
        layout.push(Lexeme {
            kind: TokenKind::Invalid,
            text: Cow::Borrowed(&src[i..i + size]),
            line: start_line,
            column: start_col,
            lo: i,
            hi: i + size,
        });
        col += 1;
        i += size;
    }
}

#[inline]
fn ident_continues_ascii(c: u8) -> bool {
    c.is_ascii_digit() || matches!(c, b'_' | b'\'' | b'!' | b'?')
}

/// Returns the UTF-8 byte width of an identifier's first character, or `0`.
/// Note: `λ`, `Π`, `Σ` are reserved Unicode operator symbols rather than identifiers.
#[inline]
fn ident_start(s: &str) -> usize {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let b = bytes[0];
    if b < 0x80 {
        if b.is_ascii_alphabetic() || b == b'_' {
            return 1;
        }
        return 0;
    }
    let ch = s.chars().next().unwrap();
    if matches!(ch, 'λ' | 'Π' | 'Σ') {
        return 0;
    }
    if ch.is_alphabetic() {
        ch.len_utf8()
    } else {
        0
    }
}

/// Returns `(end_offset, extra_utf8_bytes)` so column advancement avoids a second pass.
#[inline]
fn ident_tail(s: &str, mut i: usize) -> (usize, usize) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut extra = 0usize;
    while i < len {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'!' | b'?') {
            i += 1;
            continue;
        }
        if b < 0x80 {
            break;
        }
        let ch = s[i..].chars().next().unwrap();
        if matches!(ch, 'λ' | 'Π' | 'Σ') {
            break;
        }
        // Letters, decimal digits, and subscript digits (`log₂`, `x₁`).
        if !ch.is_alphabetic() && !ch.is_numeric() && !('₀'..='₉').contains(&ch) {
            break;
        }
        let w = ch.len_utf8();
        i += w;
        extra += w - 1;
    }
    (i, extra)
}

fn scan_quoted<'a>(
    src: &'a str,
    start: usize,
    quote: u8,
    file: Hash,
    line: usize,
    col: usize,
) -> Result<(Cow<'a, str>, usize), (usize, SyntaxError)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = start + 1;

    // Fast path: unescaped literal borrows directly from `src`.
    while i < len {
        let c = bytes[i];
        if c == quote {
            return Ok((Cow::Borrowed(&src[start + 1..i]), i + 1));
        }
        if c == b'\n' || c == b'\r' || c == b'\\' {
            break;
        }
        i += 1;
    }
    if i == len || bytes[i] != b'\\' {
        return Err((
            i,
            SyntaxError::new("unterminated literal", line, col, start, file, &[]),
        ));
    }

    let mut out = String::from(&src[start + 1..i]);
    while i < len {
        let c = bytes[i];
        if c == quote {
            return Ok((Cow::Owned(out), i + 1));
        }
        if c == b'\n' || c == b'\r' {
            return Err((
                i,
                SyntaxError::new("unterminated literal", line, col, start, file, &[]),
            ));
        }
        if c != b'\\' {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        i += 1;
        if i >= len {
            return Err((
                i,
                SyntaxError::new("unterminated escape", line, col, start, file, &[]),
            ));
        }
        match bytes[i] {
            b'n' => out.push('\n'),
            b't' => out.push('\t'),
            b'r' => out.push('\r'),
            b'0' => out.push('\0'),
            b'\\' => out.push('\\'),
            b'\'' => out.push('\''),
            b'"' => out.push('"'),
            b'u' => {
                if i + 4 >= len {
                    return Err((
                        i,
                        SyntaxError::new(
                            "incomplete \\u escape",
                            line,
                            col,
                            start,
                            file,
                            &["4 hex digits"],
                        ),
                    ));
                }
                let v = u32::from_str_radix(&src[i + 1..i + 5], 16).map_err(|_| {
                    (
                        i,
                        SyntaxError::new(
                            "invalid \\u escape",
                            line,
                            col,
                            start,
                            file,
                            &["4 hex digits"],
                        ),
                    )
                })?;
                i += 4;
                let code = if (0xD800..=0xDBFF).contains(&v)
                    && i + 6 < len
                    && bytes[i + 1] == b'\\'
                    && bytes[i + 2] == b'u'
                {
                    if let Ok(lo) = u32::from_str_radix(&src[i + 3..i + 7], 16)
                        && (0xDC00..=0xDFFF).contains(&lo)
                    {
                        i += 6;
                        0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00)
                    } else {
                        v
                    }
                } else {
                    v
                };
                let ch = char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
                out.push(ch);
            }
            esc => {
                return Err((
                    i,
                    SyntaxError::new(
                        format!("invalid escape \\{}", esc as char),
                        line,
                        col,
                        start,
                        file,
                        &[],
                    ),
                ));
            }
        }
        i += 1;
    }
    Err((
        i,
        SyntaxError::new("unterminated literal", line, col, start, file, &[]),
    ))
}

#[inline]
fn match_symbol(src: &str) -> Option<&'static str> {
    let bytes = src.as_bytes();
    let b0 = *bytes.first()?;
    let b1 = bytes.get(1).copied();
    match b0 {
        b':' => match b1 {
            Some(b':') => Some("::"),
            Some(b'=') => Some(":="),
            _ => Some(":"),
        },
        b'=' => match b1 {
            Some(b'>') => Some("=>"),
            _ => Some("="),
        },
        b'-' => match b1 {
            Some(b'>') => Some("->"),
            Some(b'%') => Some("-%"),
            _ => Some("-"),
        },
        b'|' => match b1 {
            Some(b'|') => Some("||"),
            _ => Some("|"),
        },
        b'*' => match b1 {
            Some(b'*') => Some("**"),
            Some(b'%') => Some("*%"),
            _ => Some("*"),
        },
        b'&' => match b1 {
            Some(b'&') => Some("&&"),
            _ => Some("&"),
        },
        b'+' => match b1 {
            Some(b'+') => Some("++"),
            Some(b'%') => Some("+%"),
            _ => Some("+"),
        },
        b'<' => match b1 {
            Some(b'<') => Some("<<"),
            _ => Some("<"),
        },
        b'>' => match b1 {
            Some(b'>') => Some(">>"),
            _ => Some(">"),
        },
        b'^' => Some("^"),
        b'(' => Some("("),
        b')' => Some(")"),
        b'{' => Some("{"),
        b'}' => Some("}"),
        b'[' => Some("["),
        b']' => Some("]"),
        b'%' => Some("%"),
        b'/' => Some("/"),
        b'!' => Some("!"),
        b'?' => Some("?"),
        b'.' => Some("."),
        b',' => Some(","),
        b';' => Some(";"),
        b'@' => Some("@"),
        0x80..=0xFF => {
            let ch = src.chars().next()?;
            match ch {
                '≤' => Some("≤"),
                '≥' => Some("≥"),
                '≡' => Some("≡"),
                '≠' => Some("≠"),
                '∈' => Some("∈"),
                '∉' => Some("∉"),
                '∧' => Some("∧"),
                '∨' => Some("∨"),
                '¬' => Some("¬"),
                '∀' => Some("∀"),
                '∃' => Some("∃"),
                'λ' => Some("λ"),
                'Π' => Some("Π"),
                'Σ' => Some("Σ"),
                '⊢' => Some("⊢"),
                '⇒' => Some("⇒"),
                '▹' => Some("▹"),
                '⌈' => Some("⌈"),
                '⌉' => Some("⌉"),
                '←' => Some("←"),
                '→' => Some("→"),
                '∅' => Some("∅"),
                '⊕' => Some("⊕"),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Inserts `Newline`, `Indent`, and `Dedent` layout tokens as tokens are scanned.
struct TokenLayout<'a> {
    src: &'a [u8],
    file: Hash,
    out: Option<Vec<Token>>,
    compact: Vec<Lexeme<'a>>,
    stack: Vec<usize>,
    open: Vec<Lexeme<'a>>,
    prev: Option<Lexeme<'a>>,
    errs: ErrorList,
    /// Tracks the `where` of the top-level `module M where` header.
    module_where_pending: bool,
    module_where: Option<usize>,
}

impl<'a> TokenLayout<'a> {
    fn for_tokens(src: &'a [u8], file: Hash) -> Self {
        Self {
            src,
            file,
            out: Some(Vec::with_capacity(token_capacity(src))),
            compact: Vec::new(),
            stack: Vec::new(),
            open: Vec::new(),
            prev: None,
            errs: ErrorList::new(),
            module_where_pending: false,
            module_where: None,
        }
    }

    fn for_compact(src: &'a [u8], file: Hash) -> Self {
        Self {
            src,
            file,
            out: None,
            compact: Vec::with_capacity(token_capacity(src)),
            stack: Vec::new(),
            open: Vec::new(),
            prev: None,
            errs: ErrorList::new(),
            module_where_pending: false,
            module_where: None,
        }
    }

    fn fail(&mut self, err: SyntaxError) {
        self.errs.push(err);
    }

    fn emit(
        &mut self,
        kind: TokenKind,
        text: Cow<'a, str>,
        lo: usize,
        hi: usize,
        line: usize,
        col: usize,
    ) {
        if let Some(out) = &mut self.out {
            out.push(Token {
                kind,
                text: text.into_owned(),
                span: Span::new(self.file, lo as u32, hi as u32),
                line,
                column: col,
            });
        } else {
            self.compact.push(Lexeme {
                kind,
                text,
                line,
                column: col,
                lo,
                hi,
            });
        }
    }

    fn push(&mut self, t: Lexeme<'a>) {
        match t.kind {
            TokenKind::Comment | TokenKind::DocComment | TokenKind::ProofNote => {
                self.emit(t.kind, t.text, t.lo, t.hi, t.line, t.column);
                return;
            }
            TokenKind::Invalid => {
                if self.out.is_some() {
                    self.emit(t.kind, t.text, t.lo, t.hi, t.line, t.column);
                }
                return;
            }
            _ => {}
        }

        if let Some(p) = &self.prev {
            let p_line = p.line;
            let p_col = p.column;
            let p_lo = p.lo;
            let p_hi = p.hi;
            let after_where = p.kind == TokenKind::Keyword && p.text == "where";

            if t.line > p_line && self.open.is_empty() {
                self.emit(
                    TokenKind::Newline,
                    Cow::Borrowed("\n"),
                    p_hi,
                    p_hi,
                    p_line,
                    p_col,
                );
                let ind = t.column - 1;
                if after_where && t.text != "{" {
                    let module_body = self.stack.is_empty() && self.module_where == Some(p_lo);
                    let where_ind = line_indent(self.src, p_lo);
                    if ind < where_ind || (ind == where_ind && !module_body) {
                        self.fail(SyntaxError::new(
                            "expected an indented block after 'where'",
                            t.line,
                            t.column,
                            t.lo,
                            self.file,
                            &["INDENT", "{"],
                        ));
                    } else {
                        self.stack.push(ind);
                        self.emit(
                            TokenKind::Indent,
                            Cow::Borrowed(""),
                            p_hi,
                            p_hi,
                            t.line,
                            t.column,
                        );
                    }
                } else if !after_where {
                    while self.stack.last().is_some_and(|&top| ind < top) {
                        self.stack.pop();
                        self.emit(
                            TokenKind::Dedent,
                            Cow::Borrowed(""),
                            p_hi,
                            p_hi,
                            t.line,
                            t.column,
                        );
                    }
                }
            }
        }

        self.emit(t.kind, t.text.clone(), t.lo, t.hi, t.line, t.column);

        if t.kind == TokenKind::Keyword {
            if t.text == "module" && self.prev.is_none() {
                self.module_where_pending = true;
            } else if t.text == "where" && self.module_where_pending {
                self.module_where = Some(t.lo);
                self.module_where_pending = false;
            }
        }

        if t.kind == TokenKind::Symbol {
            match t.text.as_ref() {
                "(" | "[" | "{" => self.open.push(t.clone()),
                ")" | "]" | "}" => {
                    if let Some(o) = self.open.pop() {
                        let want = closer_of(&o.text);
                        if want != t.text.as_ref() {
                            self.fail(SyntaxError::new(
                                format!(
                                    "closing delimiter {} does not match {} at {}:{}",
                                    t.text, o.text, o.line, o.column
                                ),
                                t.line,
                                t.column,
                                t.lo,
                                self.file,
                                &[want],
                            ));
                        }
                    } else {
                        self.fail(SyntaxError::new(
                            format!("unmatched closing delimiter {}", t.text),
                            t.line,
                            t.column,
                            t.lo,
                            self.file,
                            &[],
                        ));
                    }
                }
                _ => {}
            }
        }

        self.prev = Some(t);
    }

    fn finish(&mut self) {
        let unclosed = std::mem::take(&mut self.open);
        for o in unclosed {
            self.fail(SyntaxError::new(
                format!("unclosed delimiter {}", o.text),
                o.line,
                o.column,
                o.lo,
                self.file,
                &[closer_of(&o.text)],
            ));
        }
        if let Some(p) = &self.prev {
            let p_hi = p.hi;
            let p_line = p.line;
            let p_col = p.column;
            self.emit(
                TokenKind::Newline,
                Cow::Borrowed("\n"),
                p_hi,
                p_hi,
                p_line,
                p_col,
            );
        }
        if !self.stack.is_empty() {
            let off = self.src.len();
            let line = 1 + self.src.iter().filter(|&&b| b == b'\n').count();
            let count = self.stack.len();
            self.stack.clear();
            for _ in 0..count {
                self.emit(TokenKind::Dedent, Cow::Borrowed(""), off, off, line, 1);
            }
        }
    }
}

#[inline]
fn closer_of(open: &str) -> &'static str {
    match open {
        "(" => ")",
        "[" => "]",
        _ => "}",
    }
}

/// Visual indentation (8-space tab stops) of the line containing `off`.
fn line_indent(src: &[u8], off: usize) -> usize {
    let mut start = off.min(src.len());
    while start > 0 && src[start - 1] != b'\n' {
        start -= 1;
    }
    let mut n = 0usize;
    while start < off && (src[start] == b' ' || src[start] == b'\t') {
        if src[start] == b'\t' {
            n = (n / 8 + 1) * 8;
        } else {
            n += 1;
        }
        start += 1;
    }
    n
}
