//! Separate compilation (`--library`, `--separate`): first-order / closure-ABI
//! export marking and Rayon-parallel per-module library compilation + linking.

use std::collections::BTreeMap;
use std::path::PathBuf;

use hi_base::Mult;
use hi_kernel::ast::{Decl, ModuleData, Row, Term, TermKind};
use rayon::prelude::*;

use crate::compiler::compile_with_packages;
use crate::diag::{CompileError, Locator};
use crate::options::{Config, Options};

pub const MODIFIER_EXPORT: &str = "export";
pub const MODIFIER_EXTERN: &str = "extern";

struct FirstOrder<'a> {
    data: BTreeMap<&'a str, &'a Decl>,
    aliases: BTreeMap<&'a str, &'a Term>,
    memo: BTreeMap<String, bool>,
    handled: BTreeMap<&'a str, bool>,
}

impl<'a> FirstOrder<'a> {
    fn new(md: &'a ModuleData) -> Self {
        let mut fo = Self {
            data: BTreeMap::new(),
            aliases: BTreeMap::new(),
            memo: BTreeMap::new(),
            handled: BTreeMap::new(),
        };
        for d in &md.decls {
            match d.kind.as_str() {
                "data" => {
                    fo.data.insert(d.name.as_str(), d);
                }
                "type" => {
                    if let Some(res) = d.result.as_deref() {
                        fo.aliases.insert(d.name.as_str(), res);
                    }
                }
                "effect" if !d.has_attr("native") => {
                    fo.handled.insert(d.name.as_str(), true);
                }
                _ => {}
            }
        }
        fo
    }

    fn is_native_row(&self, row: &Row) -> bool {
        if !row.tail.is_empty() {
            return false;
        }
        for l in &row.labels {
            let eff = l.split('.').next().unwrap_or(l);
            if self.handled.contains_key(eff) {
                return false;
            }
        }
        true
    }

    fn holds_function(&mut self, t: &Term) -> bool {
        if t.kind == TermKind::Pi {
            return true;
        }
        if !t.name.is_empty()
            && matches!(t.kind, TermKind::Var | TermKind::Con)
            && self.named(&t.name)
        {
            return true;
        }
        for a in &t.args {
            if self.holds_function(a) {
                return true;
            }
        }
        for b in &t.binds {
            if let Some(bt) = b.ty.as_deref()
                && self.holds_function(bt)
            {
                return true;
            }
        }
        if let Some(ty) = t.ty.as_deref() {
            return self.holds_function(ty);
        }
        false
    }

    fn named(&mut self, name: &str) -> bool {
        if let Some(&v) = self.memo.get(name) {
            return v;
        }
        self.memo.insert(name.to_owned(), false);
        let mut v = false;
        if let Some(&alias) = self.aliases.get(name) {
            v = self.holds_function(alias);
        } else if let Some(&d) = self.data.get(name) {
            'outer: for c in &d.ctors {
                let mut cur = c.ty.as_deref();
                while let Some(t) = cur {
                    if t.kind != TermKind::Pi {
                        break;
                    }
                    for b in &t.binds {
                        if b.mult != Mult::Erased
                            && let Some(bt) = b.ty.as_deref()
                            && self.holds_function(bt)
                        {
                            v = true;
                            break 'outer;
                        }
                    }
                    cur = t.args.first();
                }
            }
        }
        self.memo.insert(name.to_owned(), v);
        v
    }

    fn crosses_as_closure(&mut self, t: &Term) -> bool {
        if t.kind != TermKind::Pi || t.binds.is_empty() {
            return false;
        }
        let Some(res) = t.args.first() else {
            return false;
        };
        if !self.is_native_row(&t.effect) || self.holds_function(res) {
            return false;
        }
        for b in &t.binds {
            let Some(bt) = b.ty.as_deref() else {
                return false;
            };
            if b.implicit || b.instance || bt.kind == TermKind::Type || self.holds_function(bt) {
                return false;
            }
        }
        true
    }

    fn is_exportable(&mut self, d: &Decl) -> bool {
        if d.kind != "fn" || d.body.is_none() || !self.is_native_row(&d.effect) {
            return false;
        }
        for p in &d.params {
            let Some(pt) = p.ty.as_deref() else {
                return false;
            };
            if p.mult == Mult::Erased {
                if pt.kind == TermKind::Type {
                    return false;
                }
                continue;
            }
            if p.implicit
                || p.instance
                || pt.kind == TermKind::Type
                || (self.holds_function(pt) && !self.crosses_as_closure(pt))
            {
                return false;
            }
        }
        if let Some(res) = d.result.as_deref()
            && self.holds_function(res)
        {
            return false;
        }
        true
    }
}

/// Marks exportable declarations of `md` for separate compilation:
/// - `library == true`: local exportable functions receive `export`
/// - imported non-`std::` exportable functions receive `extern`
#[must_use]
pub fn mark_separate(md: &ModuleData, library: bool) -> ModuleData {
    let mut out = md.clone();
    let mut fo = FirstOrder::new(md);
    let marks: Vec<Option<&'static str>> = md
        .decls
        .iter()
        .map(|d| {
            if !fo.is_exportable(d) {
                return None;
            }
            let qualified = d.name.contains("::");
            if !qualified && library {
                Some(MODIFIER_EXPORT)
            } else if qualified && !d.name.starts_with(hi_core::STD_PREFIX) {
                Some(MODIFIER_EXTERN)
            } else {
                None
            }
        })
        .collect();

    for (d, mark) in out.decls.iter_mut().zip(marks) {
        if let Some(m) = mark {
            if !d.modifiers.iter().any(|x| x == m) {
                d.modifiers.push(m.to_owned());
            }
            if m == MODIFIER_EXPORT && !d.has_attr("export") {
                d.attributes.push("export".to_owned());
            }
        }
    }
    out
}

/// Compiles every imported module recorded in `loc` to a relocatable library
/// object in parallel via Rayon, then links them with `program_obj` and any
/// foreign C `--link` inputs using `hi_codegen::link_artifact`.
pub(crate) fn link_separate(
    cfg: &Config,
    loc: &Locator,
    program_obj: &[u8],
) -> Result<Vec<u8>, CompileError> {
    let imports = loc.imported_files();

    // Compile all imported library modules in parallel via Rayon.
    let compiled_libs: Vec<Result<(String, Vec<u8>), CompileError>> = imports
        .par_iter()
        .map(|(path, src)| {
            let lib_opts = Options {
                target: cfg.target.clone(),
                target_cpu: if hi_mir::has_cpu(cfg.target_arch) {
                    if cfg.cpu.is_empty() {
                        match cfg.target_arch {
                            hi_mir::Target::X86_64 => "x86-64".to_owned(),
                            hi_mir::Target::AArch64 => "armv8-a".to_owned(),
                            hi_mir::Target::RiscV64 => "rv64gc".to_owned(),
                            _ => String::new(),
                        }
                    } else {
                        let base = match cfg.target_arch {
                            hi_mir::Target::X86_64 => "x86-64",
                            hi_mir::Target::AArch64 => "armv8-a",
                            hi_mir::Target::RiscV64 => "rv64gc",
                            _ => "",
                        };
                        let plus: Vec<String> = cfg
                            .cpu
                            .names()
                            .into_iter()
                            .map(|f| format!("+{f}"))
                            .collect();
                        format!("{base},{}", plus.join(","))
                    }
                } else {
                    String::new()
                },
                emit: "obj".to_owned(),
                backend: cfg.backend.clone(),
                opt: cfg.opt,
                solver: cfg.solver.clone(),
                strict: cfg.strict,
                disable_passes: cfg.disable_passes.clone(),
                freestanding: cfg.freestanding,
                image: String::new(),
                arena_bytes: if cfg.arena_bytes == 0 {
                    None
                } else {
                    Some(cfg.arena_bytes)
                },
                explain: false,
                llm_strategy: false,
                module_paths: cfg.module_paths.clone(),
                library: true,
                separate: false,
                link_inputs: Vec::new(),
                profile_generate: false,
                profile_use: None,
                cache_dir: cfg.cache_dir.clone(),
                source_path: Some(PathBuf::from(path)),
                provenance: None,
                files: cfg.files.clone(),
            };
            let (obj, _) = compile_with_packages(src, &lib_opts, cfg.packages.clone())?;
            Ok((path.clone(), obj))
        })
        .collect();

    let mut lib_objs: Vec<(String, Vec<u8>)> = Vec::with_capacity(compiled_libs.len());
    for res in compiled_libs {
        lib_objs.push(res?);
    }

    let mut link_list: Vec<(&str, &[u8])> = Vec::with_capacity(1 + lib_objs.len());
    link_list.push((loc.primary.as_str(), program_obj));
    for (name, bytes) in &lib_objs {
        link_list.push((name.as_str(), bytes.as_slice()));
    }

    let foreign: Vec<hi_codegen::ForeignInput<'_>> = cfg
        .link_inputs
        .iter()
        .map(|f| hi_codegen::ForeignInput {
            name: f.name.as_str(),
            data: f.data.as_slice(),
        })
        .collect();

    hi_codegen::link_artifact(&cfg.target, &link_list, &foreign)
        .map_err(|e| CompileError::simple("E.CODEGEN", e.to_string()))
}
