//! Trusted Computing Base (TCB) isolation audit for `crates/hi-kernel`.
//!
//! Verifies strict TCB isolation (Axiom A7 / §8.1):
//! - **Direct AND transitive** Cargo dependencies of `crates/hi-kernel` (audited
//!   via BOTH workspace `crates/*/Cargo.toml` dependency closure AND `Cargo.lock`
//!   full transitive package closure) have ZERO dependency on `hi-solver`,
//!   `hi-presburger`, `hi-bv`, or `hi-syntax`.
//! - `crates/hi-kernel/src/` (and every transitively reachable workspace crate's
//!   `src/`) has ZERO references to `hi_solver`, `hi_presburger`, `hi_bv`,
//!   `hi_syntax`, or `std::process::Command` / `std::process`.
//! - Measured line-of-code (LOC) counts are reported strictly as informational
//!   telemetry — there is NO arbitrary LOC cap and LOC NEVER fails or downgrades
//!   conformance.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::VerifyError;

/// Crate names forbidden in `crates/hi-kernel`'s direct or transitive dependencies.
pub const FORBIDDEN_KERNEL_CRATES: &[&str] = &["hi-solver", "hi-presburger", "hi-bv", "hi-syntax"];

/// Source identifiers/paths forbidden inside `crates/hi-kernel/src/` and
/// transitively reachable workspace TCB crates.
pub const FORBIDDEN_KERNEL_PATHS: &[&str] = &[
    "hi_solver",
    "hi_presburger",
    "hi_bv",
    "hi_syntax",
    "std::process::Command",
    "process::Command",
    "std::process",
];

/// Audited TCB isolation report and informational LOC telemetry for `crates/hi-kernel`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedBase {
    /// Total non-test source lines in `crates/hi-kernel/src/` (informational telemetry ONLY).
    pub lines: usize,
    /// Per-file non-test source line counts relative to repo root (informational telemetry ONLY).
    pub files: BTreeMap<String, usize>,
    /// Per-crate line counts (informational telemetry ONLY).
    pub crates: BTreeMap<String, usize>,
    /// All direct and transitive Cargo package names reachable from `hi-kernel`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitive_deps: Vec<String>,
    /// Any forbidden direct/transitive dependency or source-level reference found.
    /// Must be empty for TCB isolation to hold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forbidden: Vec<String>,
}

/// Audits `crates/hi-kernel` (direct + transitive workspace `Cargo.toml` and
/// `Cargo.lock` dependency graphs, plus source scans of all reachable workspace
/// TCB crates) for strict TCB isolation and collects informational LOC telemetry.
pub fn measure_kernel_tcb(repo_root: &Path) -> Result<TrustedBase, VerifyError> {
    let kernel_dir = repo_root.join("crates").join("hi-kernel");
    let cargo_toml = kernel_dir.join("Cargo.toml");
    let src_dir = kernel_dir.join("src");

    if !cargo_toml.is_file() {
        return Err(VerifyError::msg(format!(
            "trusted base: missing {}",
            cargo_toml.display()
        )));
    }
    if !src_dir.is_dir() {
        return Err(VerifyError::msg(format!(
            "trusted base: missing {}",
            src_dir.display()
        )));
    }

    let mut tb = TrustedBase::default();
    let mut all_transitive: BTreeSet<String> = BTreeSet::new();

    // 1. Audit direct Cargo.toml dependency sections of `crates/hi-kernel`.
    let toml_text = std::fs::read_to_string(&cargo_toml)?;
    audit_cargo_toml("crates/hi-kernel/Cargo.toml", &toml_text, &mut tb.forbidden);

    // 2. Audit transitive workspace crate graph starting from `hi-kernel`.
    let workspace_graph = load_workspace_crates(repo_root)?;
    let ws_reachable = audit_transitive_graph(
        "workspace Cargo.toml",
        "hi-kernel",
        &workspace_graph
            .iter()
            .map(|(k, v)| (k.clone(), v.deps.clone()))
            .collect(),
        &mut tb.forbidden,
    );
    for pkg in &ws_reachable {
        if pkg != "hi-kernel" {
            all_transitive.insert(pkg.clone());
        }
    }

    // 3. Audit full transitive Cargo.lock dependency graph (workspace + external crates).
    let lock_path = repo_root.join("Cargo.lock");
    if lock_path.is_file() {
        let lock_text = std::fs::read_to_string(&lock_path)?;
        let lock_graph = parse_cargo_lock(&lock_text);
        if lock_graph.contains_key("hi-kernel") {
            let lock_reachable = audit_transitive_graph(
                "Cargo.lock",
                "hi-kernel",
                &lock_graph,
                &mut tb.forbidden,
            );
            for pkg in lock_reachable {
                if pkg != "hi-kernel" {
                    all_transitive.insert(pkg);
                }
            }
        }
    }

    // 4. Walk every `.rs` file in `crates/hi-kernel/src/` (LOC telemetry + source audit).
    let mut rs_files = Vec::new();
    collect_rs_files(&src_dir, &mut rs_files)?;
    rs_files.sort();

    let mut kernel_lines = 0usize;
    for file in rs_files {
        let rel = file
            .strip_prefix(repo_root)
            .unwrap_or(&file)
            .to_string_lossy()
            .replace('\\', "/");
        let text = std::fs::read_to_string(&file)?;

        // Audit ALL source files (including tests) for forbidden imports/process usage.
        audit_rust_source(&rel, &text, &mut tb.forbidden);

        // Informational LOC telemetry counts production (non-test) kernel sources.
        let is_test_file = file
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "tests.rs" || n.ends_with("_test.rs"));
        if !is_test_file {
            let line_count = text.lines().count();
            tb.files.insert(rel, line_count);
            kernel_lines += line_count;
        }
    }

    // 5. Audit Rust sources of every other transitively reachable workspace crate
    //    (e.g., `hi-base`, `hi-hash`) for forbidden crate imports or `std::process`.
    for pkg in &ws_reachable {
        if pkg == "hi-kernel" {
            continue;
        }
        let Some(ws_crate) = workspace_graph.get(pkg) else {
            continue;
        };
        let dep_src_dir = ws_crate.dir.join("src");
        if !dep_src_dir.is_dir() {
            continue;
        }
        let mut dep_files = Vec::new();
        collect_rs_files(&dep_src_dir, &mut dep_files)?;
        dep_files.sort();
        for file in dep_files {
            let rel = file
                .strip_prefix(repo_root)
                .unwrap_or(&file)
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&file)?;
            audit_rust_source(&rel, &text, &mut tb.forbidden);
        }
    }

    tb.lines = kernel_lines;
    tb.crates.insert("hi-kernel".to_owned(), kernel_lines);
    tb.transitive_deps = all_transitive.into_iter().collect();
    tb.forbidden.sort();
    tb.forbidden.dedup();
    Ok(tb)
}

struct WorkspaceCrate {
    dir: PathBuf,
    deps: Vec<String>,
}

fn load_workspace_crates(
    repo_root: &Path,
) -> Result<BTreeMap<String, WorkspaceCrate>, VerifyError> {
    let mut map = BTreeMap::new();
    let crates_dir = repo_root.join("crates");
    if !crates_dir.is_dir() {
        return Ok(map);
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&crates_dir)?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();

    for dir in dirs {
        let manifest = dir.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let content = std::fs::read_to_string(&manifest)?;
        let pkg_name = parse_package_name(&content).unwrap_or_else(|| {
            dir.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        let deps = extract_cargo_toml_deps(&content);
        map.insert(pkg_name, WorkspaceCrate { dir, deps });
    }
    Ok(map)
}

fn parse_package_name(content: &str) -> Option<String> {
    let mut in_pkg = false;
    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_pkg = line[1..line.len() - 1].trim() == "package";
            continue;
        }
        if in_pkg
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "name"
        {
            let name = v.trim().trim_matches('"');
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
    }
    None
}

/// Extracts all direct non-dev dependency package names (`dependencies` and
/// `build-dependencies`, including target-qualified and `[dependencies.foo]`
/// table sections) from a `Cargo.toml`.
fn extract_cargo_toml_deps(content: &str) -> Vec<String> {
    let mut deps = BTreeSet::new();
    let mut in_dep_section = false;
    let mut current_subtable_dep: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim();
            current_subtable_dep = None;
            if sec == "dependencies"
                || sec == "build-dependencies"
                || sec.ends_with(".dependencies")
                || sec.ends_with(".build-dependencies")
            {
                in_dep_section = true;
            } else if let Some(rest) = sec
                .strip_prefix("dependencies.")
                .or_else(|| sec.strip_prefix("build-dependencies."))
                .or_else(|| sec.rsplit_once(".dependencies.").map(|(_, r)| r))
                .or_else(|| sec.rsplit_once(".build-dependencies.").map(|(_, r)| r))
            {
                in_dep_section = false;
                let dep_name = rest.trim().trim_matches('"').to_owned();
                if !dep_name.is_empty() {
                    deps.insert(dep_name.clone());
                    current_subtable_dep = Some(dep_name);
                }
            } else {
                in_dep_section = false;
            }
            continue;
        }

        if let Some(ref _sub) = current_subtable_dep {
            if let Some((k, v)) = line.split_once('=')
                && k.trim() == "package"
            {
                let renamed = v.trim().trim_matches('"');
                if !renamed.is_empty() {
                    deps.insert(renamed.to_owned());
                }
            }
            continue;
        }

        if !in_dep_section {
            continue;
        }

        let dep_key = line
            .split(['=', '.'])
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"');
        if !dep_key.is_empty() {
            deps.insert(dep_key.to_owned());
        }
        if let Some(pkg) = extract_inline_package_rename(line) {
            deps.insert(pkg);
        }
    }
    deps.into_iter().collect()
}

fn extract_inline_package_rename(line: &str) -> Option<String> {
    let idx = line.find("package")?;
    let after = line[idx + "package".len()..].trim_start();
    let after_eq = after.strip_prefix('=')?.trim_start();
    let quoted = after_eq.strip_prefix('"')?;
    let end = quoted.find('"')?;
    let val = &quoted[..end];
    (!val.is_empty()).then(|| val.to_owned())
}

/// Parses a `Cargo.lock` (v3/v4) into `package_name -> Vec<dependency_name>`.
fn parse_cargo_lock(content: &str) -> BTreeMap<String, Vec<String>> {
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut cur_name: Option<String> = None;
    let mut in_deps = false;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            cur_name = None;
            in_deps = false;
            continue;
        }
        if let Some(rest) = line.strip_prefix("name = ") {
            let name = rest.trim().trim_matches('"').to_owned();
            if !name.is_empty() {
                graph.entry(name.clone()).or_default();
                cur_name = Some(name);
            }
            in_deps = false;
            continue;
        }
        if line.starts_with("dependencies = [") {
            in_deps = true;
            if let Some(rest) = line.strip_prefix("dependencies = [") {
                if let Some(inner) = rest.strip_suffix(']') {
                    if let Some(pkg) = &cur_name {
                        for dep in parse_lock_dep_entries(inner) {
                            graph.entry(pkg.clone()).or_default().insert(dep);
                        }
                    }
                    in_deps = false;
                } else if let Some(pkg) = &cur_name {
                    for dep in parse_lock_dep_entries(rest) {
                        graph.entry(pkg.clone()).or_default().insert(dep);
                    }
                }
            }
            continue;
        }
        if in_deps {
            if line == "]" || line.ends_with(']') {
                let before = line.trim_end_matches(']');
                if let Some(pkg) = &cur_name {
                    for dep in parse_lock_dep_entries(before) {
                        graph.entry(pkg.clone()).or_default().insert(dep);
                    }
                }
                in_deps = false;
            } else if let Some(pkg) = &cur_name {
                for dep in parse_lock_dep_entries(line) {
                    graph.entry(pkg.clone()).or_default().insert(dep);
                }
            }
        }
    }

    graph
        .into_iter()
        .map(|(k, v)| (k, v.into_iter().collect()))
        .collect()
}

fn parse_lock_dep_entries(segment: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = segment;
    while let Some(start) = rest.find('"') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('"') else {
            break;
        };
        let entry = &after[..end];
        // Entries in Cargo.lock are `"pkg"` or `"pkg 1.2.3"` (or `"pkg 1.2.3 (source)"`).
        if let Some(pkg_name) = entry.split_whitespace().next()
            && !pkg_name.is_empty()
        {
            out.push(pkg_name.to_owned());
        }
        rest = &after[end + 1..];
    }
    out
}

/// BFS over `graph` from `root` to find all transitively reachable packages
/// and flag any forbidden crate with its shortest dependency chain.
fn audit_transitive_graph(
    source_label: &str,
    root: &str,
    graph: &BTreeMap<String, Vec<String>>,
    forbidden: &mut Vec<String>,
) -> BTreeSet<String> {
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    visited.insert(root.to_owned());
    queue.push_back(root.to_owned());

    while let Some(curr) = queue.pop_front() {
        let Some(deps) = graph.get(&curr) else {
            continue;
        };
        for dep in deps {
            if FORBIDDEN_KERNEL_CRATES.contains(&dep.as_str()) {
                let chain = reconstruct_chain(root, &curr, dep, &parent);
                forbidden.push(format!(
                    "{source_label}: forbidden transitive dependency {dep} ({chain})"
                ));
            }
            if visited.insert(dep.clone()) {
                parent.insert(dep.clone(), curr.clone());
                queue.push_back(dep.clone());
            }
        }
    }

    visited
}

fn reconstruct_chain(
    root: &str,
    last: &str,
    bad: &str,
    parent: &BTreeMap<String, String>,
) -> String {
    let mut nodes = vec![bad.to_owned()];
    let mut cur = last.to_owned();
    nodes.push(cur.clone());
    while cur != root {
        let Some(p) = parent.get(&cur) else {
            break;
        };
        cur = p.clone();
        nodes.push(cur.clone());
    }
    nodes.reverse();
    nodes.join(" -> ")
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), VerifyError> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn audit_cargo_toml(rel_path: &str, content: &str, forbidden: &mut Vec<String>) {
    let mut in_dep_section = false;
    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        // Strip TOML comments before inspecting keys.
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let sec = line[1..line.len() - 1].trim();
            in_dep_section = sec == "dependencies"
                || sec == "build-dependencies"
                || sec.ends_with(".dependencies")
                || sec.ends_with(".build-dependencies");
            continue;
        }
        if !in_dep_section {
            continue;
        }
        let dep_key = line
            .split(['=', '.'])
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches('"');
        for &bad in FORBIDDEN_KERNEL_CRATES {
            if dep_key == bad || extract_inline_package_rename(line).as_deref() == Some(bad) {
                forbidden.push(format!("{rel_path}:{line_no}: forbidden dependency {bad}"));
            }
        }
    }
}

/// Scans Rust code (skipping line comments, nested block comments, and string
/// literals) for any forbidden crate identifier or `std::process` usage.
fn audit_rust_source(rel_path: &str, content: &str, forbidden: &mut Vec<String>) {
    let stripped = strip_comments_and_strings(content);
    for (idx, line) in stripped.lines().enumerate() {
        let line_no = idx + 1;
        for &needle in FORBIDDEN_KERNEL_PATHS {
            if contains_ident_path(line, needle) {
                forbidden.push(format!("{rel_path}:{line_no}: forbidden reference {needle}"));
            }
        }
    }
}

/// Replaces Rust comments and string literals with spaces while preserving
/// newlines so line numbers stay exact.
fn strip_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut block_depth = 0usize;

    while i < len {
        if block_depth > 0 {
            if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                out.push_str("  ");
                i += 2;
            } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                out.push_str("  ");
                i += 2;
            } else if bytes[i] == b'\n' {
                out.push('\n');
                i += 1;
            } else {
                out.push(' ');
                i += 1;
            }
            continue;
        }

        // Line comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }

        // Block comment
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            out.push_str("  ");
            i += 2;
            continue;
        }

        // Raw string literal: r#"..."#
        if bytes[i] == b'r' {
            let mut j = i + 1;
            while j < len && bytes[j] == b'#' {
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                let hashes = j - (i + 1);
                out.push(' ');
                for _ in 0..hashes {
                    out.push(' ');
                }
                out.push(' ');
                i = j + 1;
                while i < len {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                        i += 1;
                        continue;
                    }
                    if bytes[i] == b'"'
                        && i + 1 + hashes <= len
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                    {
                        for _ in 0..=hashes {
                            out.push(' ');
                        }
                        i += 1 + hashes;
                        break;
                    }
                    out.push(' ');
                    i += 1;
                }
                continue;
            }
        }

        // Normal string literal
        if bytes[i] == b'"' {
            out.push(' ');
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        out.push('\n');
                    } else {
                        out.push_str("  ");
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                    continue;
                }
                let done = bytes[i] == b'"';
                out.push(' ');
                i += 1;
                if done {
                    break;
                }
            }
            continue;
        }

        // Copy UTF-8 scalar cleanly.
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_ident_path(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = line[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let after_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}
