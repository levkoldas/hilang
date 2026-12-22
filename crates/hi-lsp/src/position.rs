//! UTF-16 position conversion, incremental edit application, identifier helpers,
//! and `file://` / `hipkg://` URI handling for LSP 3.18.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hi_base::Span;
use hi_build::pkgs::{MANIFEST_FILE, Workspace, discover};
use lsp_types::{Position, Range, Uri};

/// URI scheme for read-only fetched package files served via LSP 3.18
/// `workspace/textDocumentContent`.
pub const PKG_SCHEME: &str = "hipkg";

/// Number of UTF-16 code units required to encode `s`.
#[inline]
#[must_use]
pub fn utf16_len(s: &str) -> u32 {
    s.encode_utf16().count() as u32
}

/// Converts a 0-based UTF-16 code-unit column within a single line `line_text`
/// to a UTF-8 byte offset within `line_text`.
///
/// Columns past the end of the line (or at `\n`) clamp to the end of the line.
/// A column landing inside a UTF-16 surrogate pair maps to the start of that
/// character so the returned offset is always a valid UTF-8 character boundary.
#[must_use]
pub fn utf16_to_byte(line_text: &str, utf16_col: u32) -> usize {
    let mut units = 0u32;
    for (byte_idx, ch) in line_text.char_indices() {
        if ch == '\n' {
            return byte_idx;
        }
        let next_units = units + ch.len_utf16() as u32;
        if next_units > utf16_col {
            return byte_idx;
        }
        units = next_units;
    }
    line_text.len()
}

/// Converts a UTF-8 byte offset within a single line `line_text` to a 0-based
/// UTF-16 code-unit column.
///
/// An offset inside a multi-byte UTF-8 character snaps back to that character's
/// start; offsets past the end clamp to `line_text.len()`.
#[must_use]
pub fn byte_to_utf16(line_text: &str, byte_col: usize) -> u32 {
    let mut clamped = byte_col.min(line_text.len());
    while clamped > 0 && !line_text.is_char_boundary(clamped) {
        clamped -= 1;
    }
    utf16_len(&line_text[..clamped])
}

/// Maps an LSP [`Position`] (0-based line, 0-based UTF-16 character) to a
/// UTF-8 byte offset in `text`.
#[must_use]
pub fn position_to_offset(text: &str, pos: Position) -> usize {
    let mut line_start = 0usize;
    for _ in 0..pos.line {
        match text[line_start..].find('\n') {
            Some(rel) => line_start += rel + 1,
            None => return text.len(),
        }
    }
    let rest = &text[line_start..];
    let line_end = rest.find('\n').unwrap_or(rest.len());
    line_start + utf16_to_byte(&rest[..line_end], pos.character)
}

/// Maps a UTF-8 byte offset in `text` to an LSP [`Position`].
#[must_use]
pub fn offset_to_position(text: &str, byte_off: usize) -> Position {
    let mut off = byte_off.min(text.len());
    while off > 0 && !text.is_char_boundary(off) {
        off -= 1;
    }
    let prefix = &text[..off];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() as u32;
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    let character = byte_to_utf16(&text[line_start..], off - line_start);
    Position { line, character }
}

/// Converts half-open byte offsets `[lo, hi)` in `text` to an LSP [`Range`].
#[must_use]
pub fn range_from_offsets(text: &str, lo: usize, hi: usize) -> Range {
    Range {
        start: offset_to_position(text, lo),
        end: offset_to_position(text, hi),
    }
}

/// Converts a compiler [`Span`] to an LSP [`Range`] within `text`.
#[must_use]
pub fn span_to_range(text: &str, span: Span) -> Range {
    range_from_offsets(text, span.lo as usize, span.hi as usize)
}

/// Applies an incremental LSP text edit (`range`, `replacement`) to `text`.
#[must_use]
pub fn apply_incremental_edit(text: &str, range: Range, replacement: &str) -> String {
    let start = position_to_offset(text, range.start);
    let end = position_to_offset(text, range.end);
    if end < start {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() - (end - start) + replacement.len());
    out.push_str(&text[..start]);
    out.push_str(replacement);
    out.push_str(&text[end..]);
    out
}

/// Monotonically-advancing cursor mapping increasing byte offsets to LSP
/// [`Position`]s in linear time over the document text.
#[derive(Debug, Clone)]
pub struct TextCursor<'a> {
    text: &'a str,
    off: usize,
    pos: Position,
}

impl<'a> TextCursor<'a> {
    #[must_use]
    pub fn new(text: &'a str) -> Self {
        Self {
            text,
            off: 0,
            pos: Position::new(0, 0),
        }
    }

    pub fn advance(&mut self, target_off: usize) -> Position {
        let mut target = target_off.min(self.text.len());
        while target > 0 && !self.text.is_char_boundary(target) {
            target -= 1;
        }
        if target < self.off {
            self.off = 0;
            self.pos = Position::new(0, 0);
        }
        for ch in self.text[self.off..target].chars() {
            if ch == '\n' {
                self.pos.line += 1;
                self.pos.character = 0;
            } else {
                self.pos.character += ch.len_utf16() as u32;
            }
        }
        self.off = target;
        self.pos
    }
}

/// Reports whether `b` is an ASCII identifier character (`_`, `'`, letter, digit).
#[inline]
#[must_use]
pub fn is_ident_byte(b: u8) -> bool {
    b == b'_' || b == b'\'' || b.is_ascii_alphanumeric()
}

/// Reports whether `c` can appear in a HILANG identifier (including Unicode
/// letters, digits, and subscript digits `₀`..=`₉`).
#[inline]
#[must_use]
pub fn is_ident_char(c: char) -> bool {
    c == '_' || c == '\'' || c.is_alphanumeric() || ('\u{2080}'..='\u{2089}').contains(&c)
}

/// Byte offset of the start of the identifier ending before `off`.
#[must_use]
pub fn ident_start(text: &str, mut off: usize) -> usize {
    off = off.min(text.len());
    while off > 0 && !text.is_char_boundary(off) {
        off -= 1;
    }
    while let Some(ch) = text[..off].chars().next_back() {
        if !is_ident_char(ch) {
            break;
        }
        off -= ch.len_utf8();
    }
    off
}

/// Byte offset of the end of the identifier continuing from `off`.
#[must_use]
pub fn ident_end(text: &str, mut off: usize) -> usize {
    off = off.min(text.len());
    while off > 0 && !text.is_char_boundary(off) {
        off -= 1;
    }
    while let Some(ch) = text[off..].chars().next() {
        if !is_ident_char(ch) {
            break;
        }
        off += ch.len_utf8();
    }
    off
}

/// Returns the identifier under LSP position `pos` in `text`.
#[must_use]
pub fn word_at(text: &str, pos: Position) -> &str {
    let off = position_to_offset(text, pos);
    let lo = ident_start(text, off);
    let hi = ident_end(text, off);
    &text[lo..hi]
}

/// Returns the final `::`-delimited segment of a qualified name.
#[must_use]
pub fn last_segment(name: &str) -> &str {
    name.rsplit_once("::").map_or(name, |(_, tail)| tail)
}

/// Case-insensitive subsequence match anchored at the first character.
/// An empty query matches every candidate.
#[must_use]
pub fn fuzzy_match(candidate: &str, query: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    let c: Vec<char> = candidate.to_lowercase().chars().collect();
    let q: Vec<char> = query.to_lowercase().chars().collect();
    if c.is_empty() || c[0] != q[0] {
        return false;
    }
    let mut qi = 0usize;
    for ch in c {
        if qi < q.len() && ch == q[qi] {
            qi += 1;
        }
    }
    qi == q.len()
}

/// Parses a string into an [`lsp_types::Uri`].
#[must_use]
pub fn parse_lsp_uri(s: &str) -> Option<Uri> {
    s.parse::<Uri>().ok()
}

/// Decodes percent-encoded bytes (`%XX`) in a URI component.
#[must_use]
pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Percent-encodes a URI path segment string (keeping unreserved chars and `/`).
fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if is_uri_path_safe(b) {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Percent-encodes a query parameter value.
fn percent_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn is_uri_path_safe(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/' | b':')
}

/// Converts a `file://` URI into a local filesystem [`PathBuf`], percent-decoding
/// its path component. Returns `None` for non-`file` URIs (e.g. `hipkg://`).
#[must_use]
pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let path_part = match rest.find('?') {
        Some(q) => &rest[..q],
        None => rest,
    };
    let path_part = match path_part.find('#') {
        Some(f) => &path_part[..f],
        None => path_part,
    };
    // Strip authority (e.g. `localhost/foo` or empty authority `/foo`).
    let raw_path = if path_part.starts_with('/') {
        path_part
    } else {
        let slash = path_part.find('/')?;
        &path_part[slash..]
    };
    let decoded = percent_decode(raw_path);
    #[cfg(windows)]
    let decoded = {
        let bytes = decoded.as_bytes();
        if bytes.len() >= 3 && bytes[0] == b'/' && bytes[2] == b':' {
            decoded[1..].to_owned()
        } else {
            decoded
        }
    };
    Some(PathBuf::from(decoded))
}

/// Converts a filesystem [`Path`] into a percent-encoded `file://` URI string.
#[must_use]
pub fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    let prefixed = if s.starts_with('/') {
        s
    } else {
        format!("/{s}")
    };
    format!("file://{}", percent_encode_path(&prefixed))
}

/// Virtual file inside a fetched package: `hipkg:///<pkg>/<rel>?workspace=<dir>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PkgFile {
    pub workspace: String,
    pub pkg: String,
    pub rel: String,
}

impl PkgFile {
    /// Formats this package file as a canonical `hipkg:///<pkg>/<rel>?workspace=<dir>` URI.
    #[must_use]
    pub fn uri(&self) -> String {
        format!(
            "{PKG_SCHEME}:///{}/{}?workspace={}",
            percent_encode_path(&self.pkg),
            percent_encode_path(&self.rel),
            percent_encode_query(&self.workspace)
        )
    }

    /// Loads the enclosing workspace's resolved package graph from `hi.pkg` / `hi.lock`.
    pub fn workspace(&self) -> Result<Arc<Workspace>, String> {
        let manifest = Path::new(&self.workspace).join(MANIFEST_FILE);
        let ws = discover(&manifest)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("{} is not a workspace", self.workspace))?;
        if ws.dir != Path::new(&self.workspace) {
            return Err(format!("{} is not a workspace", self.workspace));
        }
        Ok(ws)
    }

    /// Reads the UTF-8 source text of this fetched package file from the workspace CAS.
    pub fn read_text(&self) -> Result<String, String> {
        let ws = self.workspace()?;
        let roots = ws.graph.roots();
        let root = roots.get(&self.pkg).ok_or_else(|| {
            format!(
                "workspace {} has no fetched package {}",
                self.workspace, self.pkg
            )
        })?;
        if root.dir.is_some() {
            return Err(format!(
                "workspace {} has no fetched package {}",
                self.workspace, self.pkg
            ));
        }
        let (data, _) = root
            .read_file(&self.pkg, &self.rel)
            .map_err(|e| e.to_string())?;
        String::from_utf8(data).map_err(|e| format!("non-UTF-8 package file {}: {e}", self.rel))
    }
}

/// Parses a `hipkg:///<pkg>/<rel>?workspace=<dir>` URI into a [`PkgFile`].
#[must_use]
pub fn parse_pkg_uri(uri: &str) -> Option<PkgFile> {
    let prefix = format!("{PKG_SCHEME}://");
    let rest = uri.strip_prefix(&prefix)?;
    let (raw_path, raw_query) = rest.split_once('?')?;
    let raw_query = raw_query.split('#').next().unwrap_or(raw_query);
    let path_str = percent_decode(raw_path.trim_start_matches('/'));
    let (pkg, rel) = path_str.split_once('/')?;
    let mut workspace = None;
    for pair in raw_query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "workspace"
        {
            // Also handle '+' as space for application/x-www-form-urlencoded compatibility.
            workspace = Some(percent_decode(&v.replace('+', " ")));
            break;
        }
    }
    let workspace = workspace?;
    if workspace.is_empty() || pkg.is_empty() || rel.is_empty() {
        return None;
    }
    Some(PkgFile {
        workspace,
        pkg: pkg.to_owned(),
        rel: rel.to_owned(),
    })
}

/// Computes the range of the first whole-word occurrence of `name` inside `span`,
/// falling back to `span` itself.
#[must_use]
pub fn name_range(text: &str, span: Span, name: &str) -> Range {
    let lo = (span.lo as usize).min(text.len());
    let hi = (span.hi as usize).min(text.len());
    if lo > hi || name.is_empty() || !text.is_char_boundary(lo) || !text.is_char_boundary(hi) {
        return range_from_offsets(text, lo, hi);
    }
    let slice = &text[lo..hi];
    let bytes = slice.as_bytes();
    let mut from = 0usize;
    while from < slice.len() {
        let Some(rel) = slice[from..].find(name) else {
            break;
        };
        let a = from + rel;
        let b = a + name.len();
        let left_ok = a == 0 || !is_ident_byte(bytes[a - 1]);
        let right_ok = b == bytes.len() || !is_ident_byte(bytes[b]);
        if left_ok && right_ok {
            return range_from_offsets(text, lo + a, lo + b);
        }
        from = b;
    }
    range_from_offsets(text, lo, hi)
}
