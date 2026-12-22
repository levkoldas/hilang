//! Deterministic Markdown documentation generator (`hidoc`).
//!
//! Extracts `///` doc comments, kernel-checked declaration signatures, effect
//! rows, resource grades, and contracts from HILANG sources, producing
//! `<module>.md` files and a sorted `index.md`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use hi_hash::Hash;
use hi_kernel::ast::signature_of;
use hi_syntax::{DeclKind, File};
use parking_lot::Mutex;

use crate::diag::{CompileError, Locator};
use crate::options::{
    check_workspace_file, discover_workspace, has_module_resolver, resolve_module, strip_hi_ext,
};

/// One generated Markdown documentation file (`<module>.md` or `index.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleDoc {
    pub module: String,
    pub filename: String,
    pub markdown: String,
}

/// Generates deterministic Markdown documentation (`<module>.md` + `index.md`)
/// for `sources` with explicit `module_paths` and offline workspace package
/// discovery (`hi.pkg`/`hi.lock`).
///
/// Propagates syntax (`E.SYNTAX`), package visibility (`E.PACKAGES`),
/// elaboration (`E.ELABORATE`), and kernel admission (`E.CHECK`) errors rather
/// than falling back to unchecked surface syntax.
pub fn generate_docs_with_options(
    sources: &[(PathBuf, String)],
    module_paths: &[PathBuf],
) -> Result<Vec<ModuleDoc>, CompileError> {
    // Pre-index sibling sources by declared module name so multi-file doc sets
    // can resolve cross-file imports even when passed in memory.
    let mut sibling_files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (_, content) in sources {
        let bytes = content.as_bytes();
        if let Ok(parsed) = hi_syntax::parse(bytes, Hash::bytes(bytes))
            && !parsed.module.is_empty()
        {
            sibling_files.insert(parsed.module, bytes.to_vec());
        }
    }

    let mut docs: Vec<ModuleDoc> = Vec::with_capacity(sources.len() + 1);

    for (path, content) in sources {
        let src_bytes = content.as_bytes();
        let src_hash = Hash::bytes(src_bytes);
        let loc_mutex = Mutex::new(Locator::new(Some(path.as_path()), src_bytes, src_hash));

        let file = hi_syntax::parse(src_bytes, src_hash).map_err(|errs| {
            let diags = loc_mutex.lock().syntax_diagnostics("E.SYNTAX", &errs);
            CompileError::new("E.SYNTAX", errs.to_string(), diags)
        })?;

        let workspace = discover_workspace(Some(path.as_path()))?;
        let packages = workspace
            .as_ref()
            .map(|ws| ws.graph.roots())
            .unwrap_or_default();
        if let Some(ws) = &workspace {
            check_workspace_file(ws, &file, Some(path.as_path()), src_bytes, &loc_mutex.lock())?;
        }

        let mut search_paths = module_paths.to_vec();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let parent_buf = parent.to_path_buf();
            if !search_paths.contains(&parent_buf) {
                search_paths.push(parent_buf);
            }
        }

        let use_resolver = has_module_resolver(&sibling_files, &packages, &search_paths);
        let resolver_fn = |mod_path: &str| {
            resolve_module(
                mod_path,
                &sibling_files,
                &packages,
                &search_paths,
                Some(&loc_mutex),
            )
        };
        let resolver_opt: Option<hi_core::Resolver<'_>> = use_resolver.then_some(&resolver_fn);

        let core_mod = hi_core::elaborate_parsed(
            file.clone(),
            resolver_opt,
            hi_core::Options {
                solver: hi_core::SolverMode::Kernel,
            },
        )
        .map_err(|e| {
            let diag = loc_mutex.lock().kernel_diagnostic("E.ELABORATE", &e);
            CompileError::new("E.ELABORATE", e.to_string(), vec![diag])
        })?;

        let core_data = hi_kernel::check_and_decode(&core_mod).map_err(|e| {
            let diag = loc_mutex.lock().kernel_diagnostic("E.CHECK", &e);
            CompileError::new("E.CHECK", e.to_string(), vec![diag])
        })?;

        let module_name = if file.module.is_empty() {
            strip_hi_ext(path)
        } else {
            file.module.clone()
        };

        let markdown = render_module_doc(&module_name, path, src_hash, &file, &core_data);
        let filename = format!("{}.md", module_name.replace("::", "_"));
        docs.push(ModuleDoc {
            module: module_name,
            filename,
            markdown,
        });
    }

    docs.sort_by(|a, b| a.module.cmp(&b.module));

    let mut index = String::from("# HILANG documentation index\n\n");
    for d in &docs {
        let _ = writeln!(index, "- [{}]({})", d.module, d.filename);
    }
    docs.push(ModuleDoc {
        module: "index".to_owned(),
        filename: "index.md".to_owned(),
        markdown: index,
    });

    Ok(docs)
}

/// Generates deterministic Markdown documentation (`<module>.md` + `index.md`)
/// for `sources` as a filename-to-Markdown map.
pub fn generate_docs(
    sources: &[(PathBuf, String)],
) -> Result<BTreeMap<String, String>, CompileError> {
    let docs = generate_docs_with_options(sources, &[])?;
    Ok(docs
        .into_iter()
        .map(|d| (d.filename, d.markdown))
        .collect())
}

fn render_module_doc(
    module_name: &str,
    path: &std::path::Path,
    src_hash: Hash,
    file: &File,
    core_data: &hi_kernel::ast::ModuleData,
) -> String {
    let mut core_by_name: BTreeMap<&str, &hi_kernel::ast::Decl> = BTreeMap::new();
    for d in &core_data.decls {
        if d.span.file == file.file_hash {
            core_by_name.insert(d.name.as_str(), d);
        }
    }

    let mut b = String::new();
    let _ = writeln!(b, "# {module_name}\n");
    let _ = writeln!(b, "Source: `{}` (`{src_hash}`)\n", path.display());

    for d in &file.decls {
        if d.kind == DeclKind::Import {
            continue;
        }
        let _ = writeln!(b, "## {} {}\n", d.kind.as_str(), d.name);

        for doc in &d.docs {
            let trimmed = doc.strip_prefix("///").unwrap_or(doc).trim();
            if !trimmed.is_empty() {
                let _ = writeln!(b, "{trimmed}\n");
            }
        }

        if let Some(cd) = core_by_name.get(d.name.as_str()).copied() {
            let sig = signature_of(cd).to_string();
            if !sig.is_empty() {
                let _ = writeln!(b, "Type: `{sig}`\n");
            }

            if !cd.effect.is_empty() {
                let _ = writeln!(b, "Effects: `{}`\n", cd.effect);
            }

            if !cd.grade.is_default() {
                let _ = writeln!(b, "Grade: `{}`\n", cd.grade);
            }

            for c in &cd.contracts {
                let text = if !c.text.is_empty() {
                    c.text.clone()
                } else if let Some(f) = &c.formula {
                    f.to_string()
                } else if let Some(g) = &c.grade {
                    g.to_string()
                } else {
                    c.values.join(" ")
                };
                if text.is_empty() {
                    let _ = writeln!(b, "- contract: {}", c.kind);
                } else {
                    let _ = writeln!(b, "- contract: {} {text}", c.kind);
                }
            }
        }
        b.push('\n');
    }

    b
}
