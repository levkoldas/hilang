//! Authoritative 529-pass inventory from `docs/spec/implementation.md`
//! (Appendix A: §4.3 F1–F20 frontend + §4.4 & §§13–52 midend).
//!
//! `passes.json` is embedded at compile time and verified by tests against
//! `docs/spec/implementation.md` byte-for-byte.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use hi_base::{DetHashSet, det_set};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Audited inventory counts (`specification.md` Appendix A).
pub const FRONTEND_COUNT: usize = 20;
pub const MIDEND_COUNT: usize = 509;
pub const TOTAL_PASS_COUNT: usize = FRONTEND_COUNT + MIDEND_COUNT;

const PASSES_JSON: &str = include_str!("passes.json");

/// One pass row from `docs/spec/implementation.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassSpec {
    pub name: String,
    pub phase: String,
    pub section: String,
    pub number: usize,
    pub order: usize,
    pub consumes: String,
    pub transformation: String,
}

#[derive(Debug, Error)]
pub enum SpecError {
    #[error("spec: invalid frontend pass number {raw:?}: {reason}")]
    BadFrontendNumber { raw: String, reason: String },
    #[error("spec: JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

static PASS_SPECS: LazyLock<Vec<PassSpec>> = LazyLock::new(|| {
    let mut specs: Vec<PassSpec> =
        serde_json::from_str(PASSES_JSON).expect("embedded passes.json must be valid JSON");
    specs.sort_by_key(|s| s.order);
    specs
});

/// Returns the embedded pass specifications in document order.
#[inline]
pub fn pass_specs() -> &'static [PassSpec] {
    &PASS_SPECS
}

/// Returns `(FRONTEND_COUNT, MIDEND_COUNT)` = `(20, 509)`.
#[inline]
pub const fn counts() -> (usize, usize) {
    (FRONTEND_COUNT, MIDEND_COUNT)
}

/// Looks up a pass specification by name.
pub fn spec_by_name(name: &str) -> Option<&'static PassSpec> {
    pass_specs().iter().find(|s| s.name == name)
}

/// Returns the documented consumes/transformation summary of a pass.
pub fn explain(name: &str) -> Option<String> {
    let s = spec_by_name(name)?;
    if s.consumes.is_empty() {
        Some(format!("§{}: {}", s.section, s.transformation))
    } else {
        Some(format!("§{}: {} → {}", s.section, s.consumes, s.transformation))
    }
}

/// Returns frontend pass names (F1..F20) in document order.
pub fn frontend_names() -> Vec<&'static str> {
    pass_specs()
        .iter()
        .filter(|s| s.phase == "frontend")
        .map(|s| s.name.as_str())
        .collect()
}

/// Returns midend pass names in document order.
pub fn midend_names() -> Vec<&'static str> {
    pass_specs()
        .iter()
        .filter(|s| s.phase == "midend")
        .map(|s| s.name.as_str())
        .collect()
}

/// Returns all 529 pass names in document order.
pub fn all_names() -> Vec<&'static str> {
    pass_specs().iter().map(|s| s.name.as_str()).collect()
}

/// Renders `specs` in canonical `passes.json` format: one JSON array sorted by
/// `name`, each object with keys in alphabetical order and no insignificant
/// whitespace, followed by a trailing newline.
pub fn canonical_json(specs: &[PassSpec]) -> Result<Vec<u8>, SpecError> {
    let mut sorted = specs.to_vec();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let objects: Vec<BTreeMap<&'static str, serde_json::Value>> = sorted
        .iter()
        .map(|s| {
            let mut m = BTreeMap::new();
            m.insert("consumes", serde_json::Value::String(s.consumes.clone()));
            m.insert("name", serde_json::Value::String(s.name.clone()));
            m.insert("number", serde_json::Value::from(s.number));
            m.insert("order", serde_json::Value::from(s.order));
            m.insert("phase", serde_json::Value::String(s.phase.clone()));
            m.insert("section", serde_json::Value::String(s.section.clone()));
            m.insert(
                "transformation",
                serde_json::Value::String(s.transformation.clone()),
            );
            m
        })
        .collect();
    let mut out = serde_json::to_vec(&objects)?;
    out.push(b'\n');
    Ok(out)
}

/// Parses the pass tables of `docs/spec/implementation.md` per Appendix A:
/// - §4.3 rows `| F<n> | `name` | ... |`
/// - §4.4 and §§13–52 rows whose first column is a backtick-quoted pass name
///   in tables headed `"Pass"`, `"Pass / tool"`, or `"New tool / pass"`.
///
/// A pass name appearing in more than one section is qualified as `<name>@<section>`.
pub fn extract_specs(doc: &str) -> Result<Vec<PassSpec>, SpecError> {
    let normalized = doc.replace("\r\n", "\n");
    let mut specs = Vec::with_capacity(TOTAL_PASS_COUNT);
    let mut section = String::new();
    let mut table = "";
    let mut seen: DetHashSet<String> = det_set();

    for line in normalized.split('\n') {
        if line.starts_with('#') {
            let heading = line.trim_start_matches('#').trim();
            if let Some(sec) = parse_section_number(heading) {
                section = sec.to_string();
            }
            table = "";
            continue;
        }
        let Some(cells) = table_cells(line) else {
            table = "";
            continue;
        };
        if is_separator(&cells) {
            continue;
        }
        if is_front_header(&cells, &section) {
            table = "frontend";
            continue;
        }
        if is_pass_header(&cells, &section) {
            table = "midend";
            continue;
        }
        match table {
            "frontend" => {
                if cells.len() < 3 {
                    continue;
                }
                let Some(num_str) = parse_front_num(cells[0]) else {
                    continue;
                };
                let Some(name) = parse_backtick_name(cells[1]) else {
                    continue;
                };
                let num: usize = num_str.parse().map_err(|e: std::num::ParseIntError| {
                    SpecError::BadFrontendNumber {
                        raw: num_str.to_string(),
                        reason: e.to_string(),
                    }
                })?;
                let order = specs.len();
                specs.push(PassSpec {
                    name: name.to_string(),
                    phase: "frontend".to_string(),
                    section: section.clone(),
                    number: num,
                    order,
                    consumes: String::new(),
                    transformation: plain(cells[2]),
                });
            }
            "midend" => {
                if cells.len() < 2 {
                    continue;
                }
                let Some(name) = parse_backtick_name(cells[0]) else {
                    continue;
                };
                if cells.len() == 2 && normalize_header(cells[1]) == "mechanism" {
                    continue;
                }
                let mut key = name.to_string();
                if seen.contains(&key) {
                    key.push('@');
                    key.push_str(&section);
                }
                seen.insert(key.clone());
                let order = specs.len();
                let (consumes, transformation) = if cells.len() >= 3 {
                    (plain(cells[1]), plain(cells[2]))
                } else {
                    (String::new(), plain(cells[1]))
                };
                specs.push(PassSpec {
                    name: key,
                    phase: "midend".to_string(),
                    section: section.clone(),
                    number: 0,
                    order,
                    consumes,
                    transformation,
                });
            }
            _ => {}
        }
    }
    Ok(specs)
}

fn parse_section_number(heading: &str) -> Option<&str> {
    let bytes = heading.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        let dot = i;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == dot + 1 {
            return None;
        }
    }
    if i < bytes.len() && bytes[i].is_ascii_whitespace() {
        Some(&heading[..i])
    } else {
        None
    }
}

fn table_cells(line: &str) -> Option<Vec<&str>> {
    if !line.starts_with('|') {
        return None;
    }
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() < 3 {
        return None;
    }
    Some(
        parts[1..parts.len() - 1]
            .iter()
            .map(|p| p.trim())
            .collect(),
    )
}

fn is_separator(cells: &[&str]) -> bool {
    if cells.is_empty() {
        return false;
    }
    cells.iter().all(|c| {
        let s = c.strip_prefix(':').unwrap_or(c);
        let s = s.strip_suffix(':').unwrap_or(s);
        s.len() >= 3 && s.bytes().all(|b| b == b'-')
    })
}

fn normalize_header(s: &str) -> String {
    let lower = s.to_ascii_lowercase().replace('`', "");
    collapse_ws(&lower)
}

fn is_front_header(cells: &[&str], section: &str) -> bool {
    section == "4.3" && cells.len() >= 2 && cells[0] == "#" && normalize_header(cells[1]) == "pass"
}

fn is_pass_header(cells: &[&str], section: &str) -> bool {
    let major_str = section.split('.').next().unwrap_or("");
    let Ok(major) = major_str.parse::<u32>() else {
        return false;
    };
    if !(section == "4.4" || (13..=52).contains(&major)) {
        return false;
    }
    matches!(
        normalize_header(cells[0]).as_str(),
        "pass" | "pass / tool" | "new tool / pass"
    )
}

fn parse_front_num(cell: &str) -> Option<&str> {
    let rest = cell.strip_prefix('F')?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        Some(rest)
    } else {
        None
    }
}

fn parse_backtick_name(cell: &str) -> Option<&str> {
    let inner = cell.strip_prefix('`')?.strip_suffix('`')?;
    let mut bytes = inner.bytes();
    let first = bytes.next()?;
    if !first.is_ascii_lowercase() {
        return None;
    }
    if bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') {
        Some(inner)
    } else {
        None
    }
}

fn strip_markdown_links(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(close_bracket) = s[i + 1..].find(']')
        {
            let after_bracket = i + 1 + close_bracket + 1;
            if after_bracket < bytes.len()
                && bytes[after_bracket] == b'('
                && let Some(close_paren) = s[after_bracket + 1..].find(')')
            {
                let label = &s[i + 1..i + 1 + close_bracket];
                if !label.is_empty() && !label.contains(']') {
                    out.push_str(label);
                    i = after_bracket + 1 + close_paren + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

fn plain(s: &str) -> String {
    let unlinked = strip_markdown_links(s).replace('`', "");
    collapse_ws(&unlinked)
}
