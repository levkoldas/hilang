//! Starlark `BUILD.hi` and `hi.pkg` evaluator backed by `starlark = "0.14"`.
//!
//! - Predeclares `action(name, srcs?, deps?, outs, cmd, env?)` for `BUILD.hi`
//!   and `_hi_rule` for `@std//rules:hi.bzl` (`hi_library`, `hi_binary`, `hi_test`).
//! - Resolves `load()` labels (`@std//rules:hi.bzl`, `@pkg//dir:file.bzl`,
//!   `//dir:file.bzl`, relative) with repository visibility, cycle detection,
//!   and path-escape prevention.
//! - Evaluates `hi.pkg` with `load()` disabled, predeclaring `package()`,
//!   `require()`, and `workspace()`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use starlark::any::ProvidesStaticType;
use starlark::environment::{FrozenModule, Globals, GlobalsBuilder, Module};
use starlark::eval::{Evaluator, FileLoader};
use starlark::starlark_module;
use starlark::syntax::{AstModule, Dialect};
use starlark::values::dict::UnpackDictEntries;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneType;

use crate::error::{BuildError, Result};
use crate::pkgs::{
    DEFAULT_CACHE, PackageGraph, PkgManifest, Requirement, Source, Version, check_package_name,
};
use crate::sandbox::{clean_slash_path, is_local_path, workspace_path};

/// Embedded `@std//rules:hi.bzl` rule prelude.
pub const PRELUDE_HI: &str = r#"# @std//rules:hi.bzl — the HILANG build rules. Each rule declares one target;
# hibuild lowers it to actions run by a persistent `hic --worker`.

def hi_library(name, srcs, deps = [], solver = "both", budgets = {}):
    """Sources checked together; a library's outputs are its checked interface."""
    _hi_rule("hi_library", name = name, srcs = srcs, deps = deps, solver = solver, budgets = budgets)

def hi_binary(name, srcs = [], deps = [], target = "", cpu = "", opt = 4, solver = "both", link = []):
    """An executable: the one source no other source imports is the program.
    link names C objects and archives (.a) defining its foreign functions."""
    _hi_rule("hi_binary", name = name, srcs = srcs, deps = deps, target = target, cpu = cpu, opt = opt, solver = solver, link = link)

def hi_test(name, srcs = [], deps = [], target = "", cpu = "", opt = 4, solver = "both", link = []):
    """A binary that is built, then run in the sandbox; it passes when it exits 0."""
    _hi_rule("hi_test", name = name, srcs = srcs, deps = deps, target = target, cpu = cpu, opt = opt, solver = solver, link = link)
"#;

const STD_REPO: &str = "std";

/// One target declared in a `BUILD.hi` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rule {
    /// One of `"hi_library"`, `"hi_binary"`, `"hi_test"`, `"action"`.
    pub kind: String,
    pub name: String,
    #[serde(default)]
    pub srcs: Vec<String>,
    #[serde(default)]
    pub deps: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cmd: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub solver: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub target: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cpu: String,
    #[serde(default)]
    pub opt: i32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub budgets: BTreeMap<String, String>,
    /// C objects and `.a` archives linked into a binary (`hic --link`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub link: Vec<String>,
}

/// Evaluated `BUILD.hi` file containing all declared targets by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub path: PathBuf,
    pub rules: BTreeMap<String, Rule>,
}

impl Config {
    /// Returns target names in deterministic sorted order.
    pub fn names(&self) -> Vec<String> {
        self.rules.keys().cloned().collect()
    }
}

/// Starlark file identity: repository (`""` for workspace, `"std"` for prelude,
/// else package name) and slash-separated path from repository root.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BzlFile {
    repo: String,
    rel: String,
}

impl fmt::Display for BzlFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "@{}//{}", self.repo, self.rel)
    }
}

/// Resolves a Starlark `load()` label relative to `from`, enforcing repository
/// visibility and rejecting paths that escape their repository.
pub(crate) fn resolve_label(
    from: &BzlFile,
    label: &str,
    graph: Option<&PackageGraph>,
) -> Result<BzlFile> {
    let mut repo = from.repo.clone();
    let rel_raw = if let Some(rest) = label.strip_prefix('@') {
        let Some((r, tail)) = rest.split_once("//") else {
            return Err(BuildError::Starlark(format!(
                "load {label:?}: want @repository//package:file"
            )));
        };
        repo = r.to_string();
        tail.to_string()
    } else if let Some(tail) = label.strip_prefix("//") {
        tail.to_string()
    } else {
        let dir = match from.rel.rsplit_once('/') {
            Some((d, _)) => d,
            None => "",
        };
        let tail = label.strip_prefix(':').unwrap_or(label);
        if dir.is_empty() {
            tail.to_string()
        } else {
            format!("{dir}/{tail}")
        }
    };

    let rel_replaced = rel_raw.replacen(':', "/", 1);
    let rel_trimmed = rel_replaced.trim_start_matches('/');
    if !is_local_path(rel_trimmed) {
        return Err(BuildError::Starlark(format!(
            "load {label:?}: path {rel_trimmed} leaves its repository"
        )));
    }
    let rel = clean_slash_path(rel_trimmed);
    let to = BzlFile { repo, rel };

    if to.repo == STD_REPO || to.repo == from.repo {
        return Ok(to);
    }

    let visible: &[String] = match graph {
        None => &[],
        Some(g) if from.repo.is_empty() => &g.root,
        Some(g) if from.repo != STD_REPO => g
            .selected
            .get(&from.repo)
            .map_or(&[], |p| p.requires.as_slice()),
        Some(_) => &[],
    };

    if !visible.iter().any(|v| v == &to.repo) {
        return Err(BuildError::Starlark(format!(
            "load {label:?}: unknown repository @{} (no package {} is required by {from})",
            to.repo, to.repo
        )));
    }
    Ok(to)
}

#[derive(ProvidesStaticType, Default)]
struct RuleCollector {
    rules: RefCell<BTreeMap<String, Rule>>,
}

impl RuleCollector {
    fn declare(&self, rule: Rule) -> starlark::Result<()> {
        if rule.name.is_empty() || rule.name.contains(':') || rule.name.contains('/') {
            return Err(starlark_err(format!("invalid target name {:?}", rule.name)));
        }
        let mut map = self.rules.borrow_mut();
        if map.contains_key(&rule.name) {
            return Err(starlark_err(format!(
                "target {:?} declared twice",
                rule.name
            )));
        }
        map.insert(rule.name.clone(), rule);
        Ok(())
    }
}

fn starlark_err(msg: impl Into<String>) -> starlark::Error {
    starlark::Error::new_other(std::io::Error::other(msg.into()))
}

#[starlark_module]
fn action_globals(builder: &mut GlobalsBuilder) {
    fn action<'v>(
        #[starlark(require = named)] name: String,
        #[starlark(require = named, default = UnpackList::default())] srcs: UnpackList<String>,
        #[starlark(require = named, default = UnpackList::default())] deps: UnpackList<String>,
        #[starlark(require = named)] outs: UnpackList<String>,
        #[starlark(require = named)] cmd: UnpackList<String>,
        #[starlark(require = named, default = UnpackDictEntries::default())] env: UnpackDictEntries<
            String,
            String,
        >,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<NoneType> {
        if cmd.items.is_empty() || outs.items.is_empty() {
            return Err(starlark_err(format!(
                "action {name:?} needs cmd and outs"
            )));
        }
        let collector = eval
            .extra
            .and_then(|e| e.downcast_ref::<RuleCollector>())
            .ok_or_else(|| starlark_err("internal error: missing RuleCollector"))?;
        collector.declare(Rule {
            kind: "action".to_string(),
            name,
            srcs: srcs.items,
            deps: deps.items,
            outs: outs.items,
            cmd: cmd.items,
            env: env.entries.into_iter().collect(),
            solver: String::new(),
            target: String::new(),
            cpu: String::new(),
            opt: 0,
            budgets: BTreeMap::new(),
            link: Vec::new(),
        })?;
        Ok(NoneType)
    }
}

#[starlark_module]
fn std_rule_globals(builder: &mut GlobalsBuilder) {
    #[allow(clippy::too_many_arguments)]
    fn _hi_rule<'v>(
        #[starlark(require = pos)] kind: String,
        #[starlark(require = named)] name: String,
        #[starlark(require = named, default = UnpackList::default())] srcs: UnpackList<String>,
        #[starlark(require = named, default = UnpackList::default())] deps: UnpackList<String>,
        #[starlark(require = named, default = String::new())] solver: String,
        #[starlark(require = named)] target: Option<String>,
        #[starlark(require = named)] cpu: Option<String>,
        #[starlark(require = named)] opt: Option<i32>,
        #[starlark(require = named)] budgets: Option<UnpackDictEntries<String, String>>,
        #[starlark(require = named)] link: Option<UnpackList<String>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<NoneType> {
        match kind.as_str() {
            "hi_library" => {
                if target.is_some() {
                    return Err(starlark_err("hi_library: unexpected attribute \"target\""));
                }
                if cpu.is_some() {
                    return Err(starlark_err("hi_library: unexpected attribute \"cpu\""));
                }
                if opt.is_some() {
                    return Err(starlark_err("hi_library: unexpected attribute \"opt\""));
                }
                if link.is_some() {
                    return Err(starlark_err("hi_library: unexpected attribute \"link\""));
                }
            }
            "hi_binary" | "hi_test" => {
                if budgets.is_some() {
                    return Err(starlark_err(format!(
                        "{kind}: unexpected attribute \"budgets\""
                    )));
                }
            }
            _ => {
                return Err(starlark_err(format!("unknown rule kind {kind:?}")));
            }
        }

        let opt_val = opt.unwrap_or(0);
        if !(0..=4).contains(&opt_val) {
            return Err(starlark_err(format!(
                "{kind} opt: opt {opt_val} is not 0..4"
            )));
        }

        let collector = eval
            .extra
            .and_then(|e| e.downcast_ref::<RuleCollector>())
            .ok_or_else(|| starlark_err("internal error: missing RuleCollector"))?;
        collector.declare(Rule {
            kind,
            name,
            srcs: srcs.items,
            deps: deps.items,
            outs: Vec::new(),
            cmd: Vec::new(),
            env: BTreeMap::new(),
            solver,
            target: target.unwrap_or_default(),
            cpu: cpu.unwrap_or_default(),
            opt: opt_val,
            budgets: budgets
                .map(|b| b.entries.into_iter().collect())
                .unwrap_or_default(),
            link: link.map(|l| l.items).unwrap_or_default(),
        })?;
        Ok(NoneType)
    }
}

enum LoadEntry {
    InProgress,
    Done(FrozenModule),
}

struct LoaderState<'a> {
    root: &'a Path,
    graph: Option<&'a PackageGraph>,
    collector: &'a RuleCollector,
    std_globals: Globals,
    bzl_globals: Globals,
    cache: RefCell<HashMap<BzlFile, LoadEntry>>,
}

struct ScopedLoader<'a> {
    state: &'a LoaderState<'a>,
    from: BzlFile,
}

fn build_dialect() -> Dialect {
    Dialect {
        enable_top_level_stmt: true,
        enable_load: true,
        ..Dialect::Standard
    }
}

fn pkg_dialect() -> Dialect {
    Dialect {
        enable_top_level_stmt: true,
        enable_load: false,
        ..Dialect::Standard
    }
}

impl FileLoader for ScopedLoader<'_> {
    fn load(&self, label: &str) -> starlark::Result<FrozenModule> {
        let target = resolve_label(&self.from, label, self.state.graph)
            .map_err(|e| starlark_err(e.to_string()))?;

        {
            let cache = self.state.cache.borrow();
            if let Some(entry) = cache.get(&target) {
                return match entry {
                    LoadEntry::InProgress => {
                        Err(starlark_err(format!("load cycle through {target}")))
                    }
                    LoadEntry::Done(fm) => Ok(fm.clone()),
                };
            }
        }

        self.state
            .cache
            .borrow_mut()
            .insert(target.clone(), LoadEntry::InProgress);

        let result = (|| -> starlark::Result<FrozenModule> {
            let (source, globals) = if target.repo == STD_REPO {
                if target.rel != "rules/hi.bzl" {
                    return Err(starlark_err(format!(
                        "load {label:?}: @std has no file {}",
                        target.rel
                    )));
                }
                (PRELUDE_HI.to_string(), &self.state.std_globals)
            } else if target.repo.is_empty() {
                let full = workspace_path(self.state.root, &target.rel)
                    .map_err(|e| starlark_err(e.to_string()))?;
                let text = fs::read_to_string(&full)
                    .map_err(|e| starlark_err(format!("load {label:?}: {e}")))?;
                (text, &self.state.bzl_globals)
            } else {
                let pkg = self
                    .state
                    .graph
                    .and_then(|g| g.selected.get(&target.repo))
                    .ok_or_else(|| {
                        starlark_err(format!("load {label:?}: unknown package {}", target.repo))
                    })?;
                let bytes = pkg.files.get(&target.rel).ok_or_else(|| {
                    starlark_err(format!(
                        "load {label:?}: package {} has no file {}",
                        target.repo, target.rel
                    ))
                })?;
                let text = String::from_utf8(bytes.clone()).map_err(|e| {
                    starlark_err(format!(
                        "load {label:?}: {} is not valid UTF-8: {e}",
                        target.rel
                    ))
                })?;
                (text, &self.state.bzl_globals)
            };

            let ast = AstModule::parse(&target.to_string(), source, &build_dialect())?;
            let child_loader = ScopedLoader {
                state: self.state,
                from: target.clone(),
            };
            Module::with_temp_heap(|module| {
                {
                    let mut eval = Evaluator::new(&module);
                    eval.set_loader(&child_loader);
                    eval.extra = Some(self.state.collector);
                    eval.eval_module(ast, globals)?;
                }
                module.freeze().map_err(|e| starlark_err(format!("{e:?}")))
            })
        })();

        match result {
            Ok(fm) => {
                self.state
                    .cache
                    .borrow_mut()
                    .insert(target, LoadEntry::Done(fm.clone()));
                Ok(fm)
            }
            Err(e) => {
                self.state.cache.borrow_mut().remove(&target);
                Err(e)
            }
        }
    }
}

/// Evaluates a Starlark `BUILD.hi` file at `path` against optional resolved
/// package graph `graph`.
pub fn load_config(path: &Path, graph: Option<&PackageGraph>) -> Result<Config> {
    let source = fs::read_to_string(path)?;
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    let collector = RuleCollector::default();

    let state = LoaderState {
        root,
        graph,
        collector: &collector,
        std_globals: GlobalsBuilder::standard().with(std_rule_globals).build(),
        bzl_globals: GlobalsBuilder::standard().build(),
        cache: RefCell::new(HashMap::new()),
    };

    let build_globals = GlobalsBuilder::standard().with(action_globals).build();
    let filename = path.to_string_lossy().into_owned();
    let ast = AstModule::parse(&filename, source, &build_dialect())
        .map_err(|e| BuildError::Starlark(e.to_string()))?;

    let from = BzlFile {
        repo: String::new(),
        rel: path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("BUILD.hi")
            .to_string(),
    };
    let loader = ScopedLoader {
        state: &state,
        from,
    };

    Module::with_temp_heap(|module| {
        let mut eval = Evaluator::new(&module);
        eval.set_loader(&loader);
        eval.extra = Some(&collector);
        eval.eval_module(ast, &build_globals).map(|_| ())
    })
    .map_err(|e| BuildError::Starlark(e.to_string()))?;

    Ok(Config {
        path: path.to_path_buf(),
        rules: collector.rules.into_inner(),
    })
}

#[derive(ProvidesStaticType, Default)]
struct ManifestCollector {
    manifest: RefCell<PkgManifest>,
    declared_package: RefCell<bool>,
    declared_workspace: RefCell<bool>,
}

#[starlark_module]
fn pkg_manifest_globals(builder: &mut GlobalsBuilder) {
    fn package<'v>(
        name: String,
        version: String,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<NoneType> {
        let col = eval
            .extra
            .and_then(|e| e.downcast_ref::<ManifestCollector>())
            .ok_or_else(|| starlark_err("internal error: missing ManifestCollector"))?;
        if *col.declared_package.borrow() {
            return Err(starlark_err("package() is called twice"));
        }
        *col.declared_package.borrow_mut() = true;
        check_package_name(&name).map_err(|e| starlark_err(e.to_string()))?;
        let parsed = Version::parse(&version).map_err(|e| starlark_err(e.to_string()))?;
        let mut m = col.manifest.borrow_mut();
        m.name = name;
        m.version = parsed;
        Ok(NoneType)
    }

    #[allow(clippy::too_many_arguments)]
    fn require<'v>(
        name: String,
        version: String,
        #[starlark(default = String::new())] path: String,
        #[starlark(default = String::new())] git: String,
        #[starlark(default = String::new())] commit: String,
        #[starlark(default = String::new())] url: String,
        #[starlark(default = String::new())] sha256: String,
        #[starlark(default = String::new())] strip_prefix: String,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<NoneType> {
        let col = eval
            .extra
            .and_then(|e| e.downcast_ref::<ManifestCollector>())
            .ok_or_else(|| starlark_err("internal error: missing ManifestCollector"))?;
        check_package_name(&name).map_err(|e| starlark_err(e.to_string()))?;
        let parsed = Version::parse(&version)
            .map_err(|e| starlark_err(format!("require {name}: {e}")))?;
        let src = Source {
            path,
            git,
            commit,
            url,
            sha256,
            strip_prefix,
        };
        src.validate()
            .map_err(|e| starlark_err(format!("require {name}: {e}")))?;
        let mut m = col.manifest.borrow_mut();
        if m.requires.iter().any(|r| r.name == name) {
            return Err(starlark_err(format!("{name} is required twice")));
        }
        m.requires.push(Requirement {
            name,
            version: parsed,
            source: src,
        });
        Ok(NoneType)
    }

    fn workspace<'v>(cache: String, eval: &mut Evaluator<'v, '_, '_>) -> starlark::Result<NoneType> {
        let col = eval
            .extra
            .and_then(|e| e.downcast_ref::<ManifestCollector>())
            .ok_or_else(|| starlark_err("internal error: missing ManifestCollector"))?;
        if *col.declared_workspace.borrow() {
            return Err(starlark_err("workspace() is called twice"));
        }
        *col.declared_workspace.borrow_mut() = true;
        if cache.is_empty() {
            return Err(starlark_err(format!(
                "workspace cache is empty; omit workspace() for the default {DEFAULT_CACHE}"
            )));
        }
        col.manifest.borrow_mut().cache = cache;
        Ok(NoneType)
    }
}

/// Evaluates a `hi.pkg` manifest file (`load()` is disabled).
pub fn parse_manifest(path: &str, src: &[u8]) -> Result<PkgManifest> {
    let text = std::str::from_utf8(src)
        .map_err(|e| BuildError::Package(format!("{path}: invalid UTF-8: {e}")))?;
    let ast = AstModule::parse(path, text.to_string(), &pkg_dialect())
        .map_err(|e| BuildError::Package(e.to_string()))?;

    let globals = GlobalsBuilder::standard()
        .with(pkg_manifest_globals)
        .build();
    let collector = ManifestCollector::default();
    Module::with_temp_heap(|module| {
        let mut eval = Evaluator::new(&module);
        eval.extra = Some(&collector);
        eval.eval_module(ast, &globals).map(|_| ())
    })
    .map_err(|e| BuildError::Package(e.to_string()))?;

    if !*collector.declared_package.borrow() {
        return Err(BuildError::Package(format!(
            "{path}: no package() declaration"
        )));
    }
    let m = collector.manifest.into_inner();
    for r in &m.requires {
        if r.name == m.name {
            return Err(BuildError::Package(format!(
                "{path}: package {} requires itself",
                m.name
            )));
        }
    }
    Ok(m)
}
