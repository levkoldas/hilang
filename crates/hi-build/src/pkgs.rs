//! Package Manager, SemVer 2.0.0, Go-style Minimal Version Selection (MVS),
//! `path`/`git`/`url` fetchers, CAS tree vendoring, `hi.lock` v2, and offline
//! workspace discovery.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use flate2::read::{DeflateDecoder, GzDecoder};
use hi_core::STD_PREFIX;
use hi_hash::{CborEncoder, CborReader, CborValue, Hash};
use hi_syntax::DeclKind;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::cas::{BlobStore, Sha256Hash, write_atomic};
use crate::error::{BuildError, Result};
use crate::sandbox::{clean_slash_path, is_local_path};
use crate::starlark_eval::parse_manifest;

/// Package manifest filename at the root of a package or workspace.
pub const MANIFEST_FILE: &str = "hi.pkg";
/// Lockfile filename beside a workspace's manifest.
pub const LOCK_FILE: &str = "hi.lock";
/// Default cache store directory when `workspace(cache = ...)` is omitted.
pub const DEFAULT_CACHE: &str = ".hicache";
/// Current `hi.lock` schema version.
pub const LOCK_VERSION: u32 = 2;

/// Maximum fetched archive size and maximum extracted tree size (1 GiB).
const MAX_ARCHIVE: usize = 1 << 30;

/// Semantic version (SemVer 2.0.0) without build metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<String>,
}

impl Version {
    /// Parses `MAJOR.MINOR.PATCH[-PRERELEASE]` strictly per SemVer 2.0.0.
    pub fn parse(s: &str) -> Result<Self> {
        let (core, pre_str) = match s.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (s, None),
        };
        let parts: Vec<&str> = core.split('.').collect();
        if parts.len() != 3 {
            return Err(BuildError::Package(format!(
                "version {s:?} is not MAJOR.MINOR.PATCH[-PRERELEASE]"
            )));
        }
        let parse_num = |part: &str| -> Result<u64> {
            if part.is_empty()
                || (part.len() > 1 && part.starts_with('0'))
                || !part.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(BuildError::Package(format!(
                    "version {s:?} is not MAJOR.MINOR.PATCH[-PRERELEASE]"
                )));
            }
            part.parse::<u64>()
                .map_err(|e| BuildError::Package(format!("version {s:?}: {e}")))
        };
        let major = parse_num(parts[0])?;
        let minor = parse_num(parts[1])?;
        let patch = parse_num(parts[2])?;

        let mut pre = Vec::new();
        if let Some(p) = pre_str {
            if p.is_empty() {
                return Err(BuildError::Package(format!(
                    "version {s:?} is not MAJOR.MINOR.PATCH[-PRERELEASE]"
                )));
            }
            for id in p.split('.') {
                if id.is_empty()
                    || !id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                {
                    return Err(BuildError::Package(format!(
                        "version {s:?} is not MAJOR.MINOR.PATCH[-PRERELEASE]"
                    )));
                }
                if id.len() > 1 && id.starts_with('0') && is_numeric(id) {
                    return Err(BuildError::Package(format!(
                        "version {s:?}: numeric pre-release identifier {id:?} has a leading zero"
                    )));
                }
                pre.push(id.to_string());
            }
        }
        Ok(Self {
            major,
            minor,
            patch,
            pre,
        })
    }

    /// Reports whether `self` and `other` lie on the same SemVer compatibility
    /// line: equal major versions, and for `0.x.y` equal minor versions.
    pub fn compatible(&self, other: &Self) -> bool {
        if self.major != other.major {
            return false;
        }
        self.major > 0 || self.minor == other.minor
    }
}

fn is_numeric(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre.is_empty() {
            write!(f, "-{}", self.pre.join("."))?;
        }
        Ok(())
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(other.pre.iter()) {
                        let ord = match (is_numeric(a), is_numeric(b)) {
                            (true, true) => a
                                .parse::<u64>()
                                .unwrap_or(0)
                                .cmp(&b.parse::<u64>().unwrap_or(0)),
                            (true, false) => Ordering::Less,
                            (false, true) => Ordering::Greater,
                            (false, false) => a.cmp(b),
                        };
                        if ord != Ordering::Equal {
                            return ord;
                        }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Validates a HILANG package identifier (`^[a-z][a-z0-9_]*$`, excluding `"std"`).
pub fn check_package_name(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = match bytes.next() {
        Some(first) if first.is_ascii_lowercase() => {
            bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        }
        _ => false,
    };
    if !valid {
        return Err(BuildError::Package(format!(
            "package name {name:?} is not an identifier of lowercase letters, digits and _"
        )));
    }
    if format!("{name}::") == STD_PREFIX {
        return Err(BuildError::Package(format!(
            "package name {name} is reserved for the standard library"
        )));
    }
    Ok(())
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes()
        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Source specification of a `require()` entry: exactly one of `path`,
/// `git + commit`, or `url + sha256 (+ optional strip_prefix)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Source {
    pub path: String,
    pub git: String,
    pub commit: String,
    pub url: String,
    pub sha256: String,
    pub strip_prefix: String,
}

impl Source {
    pub fn validate(&self) -> Result<()> {
        let kinds = usize::from(!self.path.is_empty())
            + usize::from(!self.git.is_empty())
            + usize::from(!self.url.is_empty());
        if kinds != 1 {
            return Err(BuildError::Package(
                "name exactly one source: path, git (with commit) or url (with sha256)".into(),
            ));
        }
        if !self.path.is_empty() {
            if !self.commit.is_empty() || !self.sha256.is_empty() || !self.strip_prefix.is_empty() {
                return Err(BuildError::Package(
                    "a path source takes no commit, sha256 or strip_prefix".into(),
                ));
            }
            if Path::new(&self.path).is_absolute() {
                return Err(BuildError::Package(format!(
                    "path {:?} is absolute; name the directory relative to the manifest",
                    self.path
                )));
            }
        } else if !self.git.is_empty() {
            if !(self.commit.len() == 40 || self.commit.len() == 64) || !is_lower_hex(&self.commit)
            {
                return Err(BuildError::Package(format!(
                    "git source {} needs commit, a full lowercase object id (branches and tags move)",
                    self.git
                )));
            }
            if !self.sha256.is_empty() || !self.strip_prefix.is_empty() {
                return Err(BuildError::Package(
                    "a git source takes no sha256 or strip_prefix".into(),
                ));
            }
        } else {
            if !self.url.starts_with("https://") && !self.url.starts_with("http://") {
                return Err(BuildError::Package(format!(
                    "archive url {:?} is not http(s)",
                    self.url
                )));
            }
            if self.sha256.len() != 64 || !is_lower_hex(&self.sha256) {
                return Err(BuildError::Package(format!(
                    "archive {} needs sha256, its 64-digit lowercase SHA-256",
                    self.url
                )));
            }
            if !self.commit.is_empty() {
                return Err(BuildError::Package(
                    "an archive source takes no commit".into(),
                ));
            }
            if !self.strip_prefix.is_empty() && !is_local_path(&self.strip_prefix) {
                return Err(BuildError::Package(format!(
                    "strip_prefix {:?} is not a relative path",
                    self.strip_prefix
                )));
            }
        }
        Ok(())
    }
}

/// One `require(...)` entry from a `hi.pkg` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Requirement {
    pub name: String,
    pub version: Version,
    pub source: Source,
}

/// Parsed `hi.pkg` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PkgManifest {
    pub name: String,
    pub version: Version,
    pub requires: Vec<Requirement>,
    /// Cache directory configured by `workspace(cache = ...)`, if any.
    pub cache: String,
}

/// One resolved package version.
#[derive(Debug, Clone)]
pub struct Package {
    pub name: String,
    pub version: Version,
    /// Canonical source string (`path:...`, `git:<url>@<commit>`, or `archive:<url>#sha256=...`).
    pub source: String,
    /// BLAKE2b-256 tree digest of `files`.
    pub digest: Hash,
    /// Sorted direct package dependencies declared by this package's manifest.
    pub requires: Vec<String>,
    /// Package files by slash-separated relative path.
    pub files: BTreeMap<String, Vec<u8>>,
    /// Host directory for `path` packages; `None` for fetched packages.
    pub dir: Option<PathBuf>,
    /// Parsed `hi.pkg` manifest for this package version.
    pub manifest: PkgManifest,
}

impl Package {
    pub fn is_local(&self) -> bool {
        self.source.starts_with("path:")
    }

    /// Returns this package's HILANG module files (`<name>.hi` and `<name>/**.hi`).
    pub fn modules(&self) -> BTreeMap<String, Vec<u8>> {
        self.files
            .iter()
            .filter(|(p, _)| is_module_file(&self.name, p))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
}

/// One package version pinned in `hi.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pin {
    pub name: String,
    pub version: String,
    pub source: String,
    pub digest: Hash,
    pub selected: bool,
    #[serde(default)]
    pub requires: Vec<String>,
}

/// External solver binary pinned in `hi.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverVersion {
    pub name: String,
    pub version: String,
    pub digest: Hash,
}

/// `hi.lock` v2 lockfile format capturing every external input to a build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lockfile {
    pub version: u32,
    #[serde(default)]
    pub packages: Vec<Pin>,
    #[serde(default)]
    pub sources: BTreeMap<String, Hash>,
    #[serde(default)]
    pub tools: BTreeMap<String, Hash>,
    #[serde(default)]
    pub solvers: Vec<SolverVersion>,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(rename = "lawSet")]
    pub law_set: Hash,
    #[serde(default)]
    pub actions: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct FileStamp {
    size: u64,
    mod_nanos: u128,
    is_dir: bool,
    exists: bool,
}

fn stamp_of(path: &Path) -> FileStamp {
    match fs::metadata(path) {
        Ok(m) => {
            let mod_nanos = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            FileStamp {
                size: m.len(),
                mod_nanos,
                is_dir: m.is_dir(),
                exists: true,
            }
        }
        Err(_) => FileStamp::default(),
    }
}

/// Where a resolved package's files are read from: local directory or in-memory fetched tree.
#[derive(Debug, Clone)]
pub struct PkgRoot {
    pub dir: Option<PathBuf>,
    pub files: BTreeMap<String, Vec<u8>>,
}

impl PkgRoot {
    /// Reads slash-separated `rel` under this package root, returning `(bytes, diagnostic_name)`.
    pub fn read_file(&self, pkg: &str, rel: &str) -> Result<(Vec<u8>, String)> {
        if let Some(dir) = &self.dir {
            let full = dir.join(rel);
            let data = fs::read(&full)?;
            return Ok((data, full.to_string_lossy().into_owned()));
        }
        let data = self.files.get(rel).ok_or_else(|| {
            BuildError::Package(format!("package {pkg} has no file {rel}"))
        })?;
        Ok((data.clone(), fetched_file_name(pkg, rel)))
    }
}

/// Formats the canonical virtual filename `@<pkg>//<rel>` for a fetched package file.
pub fn fetched_file_name(pkg: &str, rel: &str) -> String {
    format!("@{pkg}//{rel}")
}

/// Splits `@<pkg>//<rel>` into `(pkg, rel)`.
pub fn split_fetched_file_name(name: &str) -> Option<(&str, &str)> {
    name.strip_prefix('@')?.split_once("//")
}

/// Resolved package dependency graph produced by [`resolve`].
#[derive(Debug, Clone, Default)]
pub struct PackageGraph {
    /// Selected package version for each reachable package name.
    pub selected: BTreeMap<String, Package>,
    /// Package names directly required by the workspace manifest.
    pub root: Vec<String>,
    /// All reachable package versions read during resolution, sorted by `(name, version)`.
    read: Vec<Package>,
    /// Stamps of every local file and directory read during resolution.
    stamps: BTreeMap<PathBuf, FileStamp>,
}

impl PackageGraph {
    pub fn stamp(&mut self, path: &Path) {
        self.stamps.insert(path.to_path_buf(), stamp_of(path));
    }

    pub fn is_current(&self) -> bool {
        self.stamps
            .iter()
            .all(|(path, st)| stamp_of(path) == *st)
    }

    /// Returns the package roots for all selected packages.
    pub fn roots(&self) -> BTreeMap<String, PkgRoot> {
        self.selected
            .iter()
            .map(|(name, pkg)| {
                let root = if let Some(dir) = &pkg.dir {
                    PkgRoot {
                        dir: Some(dir.clone()),
                        files: BTreeMap::new(),
                    }
                } else {
                    PkgRoot {
                        dir: None,
                        files: pkg.files.clone(),
                    }
                };
                (name.clone(), root)
            })
            .collect()
    }

    /// Returns `hi.lock` pins for every package version read, in `(name, version)` order.
    pub fn pins(&self) -> Vec<Pin> {
        self.read
            .iter()
            .map(|p| {
                let selected = self
                    .selected
                    .get(&p.name)
                    .is_some_and(|sel| sel.version == p.version && sel.digest == p.digest);
                Pin {
                    name: p.name.clone(),
                    version: p.version.to_string(),
                    source: p.source.clone(),
                    digest: p.digest,
                    selected,
                    requires: if selected {
                        p.requires.clone()
                    } else {
                        Vec::new()
                    },
                }
            })
            .collect()
    }

    /// Returns the selected package owning `module` (first `::`-delimited segment), if any.
    pub fn owner(&self, module: &str) -> Option<&Package> {
        let first = module.split("::").next().unwrap_or(module);
        self.selected.get(first)
    }

    /// Returns transitive module files for `names`: `pkg_name -> rel_path -> bytes`.
    pub fn module_files(&self, names: &[String]) -> BTreeMap<String, BTreeMap<String, Vec<u8>>> {
        let mut out = BTreeMap::new();
        fn walk(
            g: &PackageGraph,
            name: &str,
            out: &mut BTreeMap<String, BTreeMap<String, Vec<u8>>>,
        ) {
            if out.contains_key(name) {
                return;
            }
            if let Some(pkg) = g.selected.get(name) {
                out.insert(name.to_string(), pkg.modules());
                for req in &pkg.requires {
                    walk(g, req, out);
                }
            }
        }
        for n in names {
            walk(self, n, &mut out);
        }
        out
    }

    fn check_modules(&self, pkg: &Package) -> Result<()> {
        for (path, data) in &pkg.files {
            if !is_module_file(&pkg.name, path) {
                continue;
            }
            let file = hi_syntax::parse(data, Hash::bytes(data)).map_err(|e| {
                BuildError::Package(format!("package {}: {path}: {e}", pkg.name))
            })?;
            let want = module_of_file(path);
            if file.module != want {
                return Err(BuildError::Package(format!(
                    "package {}: {path} declares module {}, not {want}",
                    pkg.name, file.module
                )));
            }
            for imp in file_imports(&file) {
                self.check_import(&pkg.name, &pkg.requires, &imp)
                    .map_err(|e| BuildError::Package(format!("package {}: {path}: {e}", pkg.name)))?;
            }
        }
        Ok(())
    }

    fn check_import(&self, from: &str, requires: &[String], module: &str) -> Result<()> {
        if module.starts_with(STD_PREFIX) {
            return Ok(());
        }
        match self.owner(module) {
            None if from.is_empty() => Ok(()),
            None => Err(BuildError::Package(format!(
                "import {module}: no package {from} requires provides it"
            ))),
            Some(owner) if owner.name == from || requires.iter().any(|r| r == &owner.name) => {
                Ok(())
            }
            Some(owner) if from.is_empty() => Err(BuildError::Package(format!(
                "import {module}: the workspace manifest does not require package {}",
                owner.name
            ))),
            Some(owner) => Err(BuildError::Package(format!(
                "import {module}: package {from} does not require package {}",
                owner.name
            ))),
        }
    }

    /// Validates workspace source imports and namespace ownership, returning the
    /// sorted list of package names directly imported by `sources`.
    pub fn workspace_imports(&self, sources: &BTreeMap<String, Vec<u8>>) -> Result<Vec<String>> {
        let mut used = BTreeSet::new();
        for (path, data) in sources {
            let file = hi_syntax::parse(data, Hash::bytes(data))
                .map_err(|e| BuildError::Package(format!("{path}: {e}")))?;
            if let Some(owner) = self.owner(&file.module) {
                return Err(BuildError::Package(format!(
                    "{path}: module {} belongs to package {}",
                    file.module, owner.name
                )));
            }
            for imp in file_imports(&file) {
                self.check_import("", &self.root, &imp)
                    .map_err(|e| BuildError::Package(format!("{path}: {e}")))?;
                if let Some(owner) = self.owner(&imp) {
                    used.insert(owner.name.clone());
                }
            }
        }
        Ok(used.into_iter().collect())
    }
}

fn is_module_file(pkg: &str, path: &str) -> bool {
    path == format!("{pkg}.hi")
        || (path.starts_with(&format!("{pkg}/")) && path.ends_with(".hi"))
}

fn module_of_file(path: &str) -> String {
    path.strip_suffix(".hi")
        .unwrap_or(path)
        .replace('/', "::")
}

fn file_imports(file: &hi_syntax::File) -> Vec<String> {
    file.decls
        .iter()
        .filter(|d| d.kind == DeclKind::Import)
        .map(|d| d.path.clone())
        .collect()
}

/// Computes a package tree's canonical CBOR encoding `{"files": {path: blake2b256_bytes}}`
/// and its BLAKE2b-256 tree digest.
pub fn encode_tree(files: &BTreeMap<String, Vec<u8>>) -> (Hash, Vec<u8>) {
    let mut file_entries: Vec<(CborValue, CborValue)> = files
        .iter()
        .map(|(path, data)| {
            let digest = Hash::bytes(data);
            (
                CborValue::Text(path.clone()),
                CborValue::Bytes(digest.as_bytes().to_vec()),
            )
        })
        .collect();
    file_entries.sort_by(|(a, _), (b, _)| match (a, b) {
        (CborValue::Text(sa), CborValue::Text(sb)) => hi_hash::cbor_key_cmp(sa, sb),
        _ => Ordering::Equal,
    });

    let top = CborValue::Map(vec![(
        CborValue::Text("files".to_string()),
        CborValue::Map(file_entries),
    )]);
    let mut enc = CborEncoder::with_capacity(256);
    enc.value(&top);
    let blob = enc.into_vec();
    (Hash::bytes(&blob), blob)
}

/// Vendors every file blob and the canonical tree CBOR blob into `store`.
pub fn put_tree(store: &BlobStore<Hash>, files: &BTreeMap<String, Vec<u8>>) -> Result<Hash> {
    for data in files.values() {
        store.put(data)?;
    }
    let (digest, blob) = encode_tree(files);
    store.put(&blob)?;
    Ok(digest)
}

/// Reads a vendored package tree from `store`, verifying every blob against its digest.
/// Returns `Ok(None)` if the tree digest is not in `store`.
pub fn get_tree(
    store: &BlobStore<Hash>,
    digest: Hash,
) -> Result<Option<BTreeMap<String, Vec<u8>>>> {
    let Some(blob) = store.get(digest)? else {
        return Ok(None);
    };
    let mut reader = CborReader::new(&blob);
    let val = reader.read_value()?;
    reader.finish()?;

    let entries = match val {
        CborValue::Map(mut top) if top.len() == 1 => {
            let (k, v) = top.pop().unwrap();
            match (k, v) {
                (CborValue::Text(key), CborValue::Map(map)) if key == "files" => map,
                _ => {
                    return Err(BuildError::Package(format!(
                        "package tree {digest} is not a tree encoding"
                    )));
                }
            }
        }
        _ => {
            return Err(BuildError::Package(format!(
                "package tree {digest} is not a tree encoding"
            )));
        }
    };

    let mut files = BTreeMap::new();
    for (k, v) in entries {
        let (CborValue::Text(path), CborValue::Bytes(raw)) = (k, v) else {
            return Err(BuildError::Package(format!(
                "package tree {digest}: invalid entry types"
            )));
        };
        if raw.len() != 32 || !is_local_path(&path) {
            return Err(BuildError::Package(format!(
                "package tree {digest}: bad entry {path:?}"
            )));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&raw);
        let file_hash = Hash(arr);
        let data = store.get_required(file_hash).map_err(|e| {
            BuildError::Package(format!("package tree {digest}: {path}: {e}"))
        })?;
        files.insert(path, data);
    }
    Ok(Some(files))
}

/// Reads a local package directory into memory (skipping hidden files/dirs like `.git`, `.hicache`).
fn read_tree(dir: &Path, graph: &mut PackageGraph) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    fn walk(
        root: &Path,
        current: &Path,
        files: &mut BTreeMap<String, Vec<u8>>,
        graph: &mut PackageGraph,
    ) -> Result<()> {
        graph.stamp(current);
        let mut entries: Vec<fs::DirEntry> = fs::read_dir(current)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with('.') {
                continue;
            }
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                walk(root, &path, files, graph)?;
            } else if ft.is_file() {
                graph.stamp(&path);
                let rel = path.strip_prefix(root).map_err(|e| {
                    BuildError::Package(format!("strip_prefix {}: {e}", path.display()))
                })?;
                let slash = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                files.insert(slash, fs::read(&path)?);
            } else {
                return Err(BuildError::Package(format!(
                    "{} is not a regular file",
                    path.display()
                )));
            }
        }
        Ok(())
    }
    walk(dir, dir, &mut files, graph)?;
    Ok(files)
}

/// Computes the package store directory (`<cache>/cas`) for cache root `cache`.
pub fn store_for_cache(cache: &Path) -> BlobStore<Hash> {
    BlobStore::open(cache.join("cas"))
}

/// Resolves the cache directory of `workspace` from `hi.pkg`'s `workspace(cache = ...)`
/// or `<workspace>/.hicache` by default.
pub fn cache_path(workspace: &Path) -> Result<PathBuf> {
    let manifest_path = workspace.join(MANIFEST_FILE);
    let src = match fs::read(&manifest_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(workspace.join(DEFAULT_CACHE));
        }
        Err(e) => return Err(BuildError::Io(e)),
    };
    let m = parse_manifest(MANIFEST_FILE, &src)?;
    if m.cache.is_empty() {
        return Ok(workspace.join(DEFAULT_CACHE));
    }
    let p = Path::new(&m.cache);
    if p.is_absolute() {
        Ok(normalize_path(p))
    } else {
        Ok(normalize_path(&workspace.join(p)))
    }
}

/// Normalizes lexical `.` and `..` components without touching the filesystem.
fn normalize_path(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(c.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Reads package pins from `hi.lock` at `path`. Missing file returns empty pins.
/// If `rewrite` is true, an incompatible lockfile version returns empty pins so
/// the caller can regenerate `hi.lock`.
pub fn read_pins(path: &Path, rewrite: bool) -> Result<Vec<Pin>> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(BuildError::Io(e)),
    };
    #[derive(Deserialize)]
    struct LockHeader {
        version: u32,
        #[serde(default)]
        packages: Vec<Pin>,
    }
    let hdr: LockHeader = serde_json::from_slice(&data)
        .map_err(|e| BuildError::Lockfile(format!("{}: {e}", path.display())))?;
    if hdr.version != LOCK_VERSION {
        if rewrite {
            return Ok(Vec::new());
        }
        return Err(BuildError::Lockfile(format!(
            "{} is version {}, this toolchain reads version {LOCK_VERSION}: rewrite it with hibuild --lock",
            path.display(),
            hdr.version
        )));
    }
    Ok(hdr.packages)
}

/// Reads a complete `hi.lock` v2 file.
pub fn read_lockfile(path: &Path) -> Result<Lockfile> {
    let data = fs::read(path)
        .map_err(|e| BuildError::Lockfile(format!("{}: {e}", path.display())))?;
    let lock: Lockfile = serde_json::from_slice(&data)
        .map_err(|e| BuildError::Lockfile(format!("{}: {e}", path.display())))?;
    if lock.version != LOCK_VERSION {
        return Err(BuildError::Lockfile(format!(
            "{} is version {}, expected {LOCK_VERSION}",
            path.display(),
            lock.version
        )));
    }
    Ok(lock)
}

/// Atomically writes a formatted `hi.lock` v2 file.
pub fn write_lockfile(path: &Path, lock: &Lockfile) -> Result<()> {
    let mut encoded = serde_json::to_vec_pretty(lock)?;
    encoded.push(b'\n');
    write_atomic(path, &encoded, 0o644)
}

/// Verifies that `hi.lock` on disk matches `expected` byte-for-byte.
pub fn verify_lockfile(path: &Path, expected: &Lockfile) -> Result<()> {
    let have = fs::read(path)
        .map_err(|e| BuildError::Lockfile(format!("hi.lock: {e}")))?;
    let mut encoded = serde_json::to_vec_pretty(expected)?;
    encoded.push(b'\n');
    if have != encoded {
        return Err(BuildError::Lockfile(
            "hi.lock does not match the build's packages, sources, tools, solvers, targets or actions".into(),
        ));
    }
    Ok(())
}

/// Resolves the workspace's `hi.pkg` dependency graph using Go-style Minimal
/// Version Selection (MVS), vendoring fetched packages into `store`.
pub fn resolve(
    workspace: &Path,
    store: &BlobStore<Hash>,
    pins: &[Pin],
    online: bool,
) -> Result<PackageGraph> {
    let mut graph = PackageGraph::default();
    let manifest_path = workspace.join(MANIFEST_FILE);
    let src = match fs::read(&manifest_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(graph),
        Err(e) => return Err(BuildError::Io(e)),
    };
    graph.stamp(&manifest_path);
    let root_manifest = parse_manifest(MANIFEST_FILE, &src)?;

    let mut pin_map: BTreeMap<String, Pin> = BTreeMap::new();
    for p in pins {
        pin_map.insert(format!("{}@{}", p.name, p.version), p.clone());
    }

    struct Pending {
        req: Requirement,
        from: String,
        base: Option<PathBuf>,
    }

    let mut queue: VecDeque<Pending> = VecDeque::new();
    for req in &root_manifest.requires {
        graph.root.push(req.name.clone());
        queue.push_back(Pending {
            req: req.clone(),
            from: root_manifest.name.clone(),
            base: Some(workspace.to_path_buf()),
        });
    }

    let mut read_map: BTreeMap<String, Package> = BTreeMap::new();
    while let Some(q) = queue.pop_front() {
        let key = format!("{}@{}", q.req.name, q.req.version);
        let (canonical_source, local_dir) =
            canonical_source(workspace, &q.req, &q.from, q.base.as_deref())?;

        if let Some(existing) = read_map.get(&key) {
            if existing.source != canonical_source {
                return Err(BuildError::Package(format!(
                    "package {} {} has two sources: {} and {} (required by {})",
                    q.req.name, q.req.version, existing.source, canonical_source, q.from
                )));
            }
            continue;
        }

        let files = load_package_tree(
            workspace,
            store,
            &pin_map,
            online,
            &q.req,
            &canonical_source,
            local_dir.as_deref(),
            &mut graph,
        )
        .map_err(|e| {
            BuildError::Package(format!(
                "package {} {} (required by {}): {e}",
                q.req.name, q.req.version, q.from
            ))
        })?;

        let (digest, _) = encode_tree(&files);
        if let Some(pin) = pin_map.get(&key)
            && pin.source == canonical_source
            && local_dir.is_none()
            && pin.digest != digest
        {
            return Err(BuildError::Package(format!(
                "package {} {} from {canonical_source} has tree digest {digest}, but hi.lock pins {}: the source changed or was tampered with",
                q.req.name, q.req.version, pin.digest
            )));
        }

        let manifest_bytes = files.get(MANIFEST_FILE).ok_or_else(|| {
            BuildError::Package(format!(
                "package {} {} from {canonical_source} has no {MANIFEST_FILE}",
                q.req.name, q.req.version
            ))
        })?;
        let pkg_manifest =
            parse_manifest(&format!("{}/{MANIFEST_FILE}", q.req.name), manifest_bytes)?;
        if pkg_manifest.name != q.req.name || pkg_manifest.version != q.req.version {
            return Err(BuildError::Package(format!(
                "{} requires {} {}, but {canonical_source} holds package {} {}",
                q.from, q.req.name, q.req.version, pkg_manifest.name, pkg_manifest.version
            )));
        }

        let mut req_names: Vec<String> = pkg_manifest
            .requires
            .iter()
            .map(|r| r.name.clone())
            .collect();
        req_names.sort();

        for sub in &pkg_manifest.requires {
            queue.push_back(Pending {
                req: sub.clone(),
                from: format!("{} {}", q.req.name, q.req.version),
                base: local_dir.clone(),
            });
        }

        read_map.insert(
            key,
            Package {
                name: q.req.name,
                version: q.req.version,
                source: canonical_source,
                digest,
                requires: req_names,
                files,
                dir: local_dir,
                manifest: pkg_manifest,
            },
        );
    }

    // Minimal version selection: highest required version of each package name.
    let mut by_name: BTreeMap<String, Vec<&Package>> = BTreeMap::new();
    for pkg in read_map.values() {
        by_name.entry(pkg.name.clone()).or_default().push(pkg);
    }

    for (name, versions) in &by_name {
        let best = *versions
            .iter()
            .max_by(|a, b| a.version.cmp(&b.version))
            .expect("non-empty versions");
        for p in versions {
            if !p.version.compatible(&best.version) {
                return Err(BuildError::Package(format!(
                    "package {name} is required at incompatible versions {} and {}",
                    p.version, best.version
                )));
            }
        }
        if name == &root_manifest.name {
            return Err(BuildError::Package(format!(
                "package {} requires the workspace package {name}",
                best.name
            )));
        }
        graph.selected.insert(name.clone(), best.clone());
    }

    // Prune packages only reachable through superseded versions.
    let mut reached = BTreeSet::new();
    fn reach(name: &str, selected: &BTreeMap<String, Package>, reached: &mut BTreeSet<String>) {
        if !reached.insert(name.to_string()) {
            return;
        }
        if let Some(pkg) = selected.get(name) {
            for dep in &pkg.requires {
                reach(dep, selected, reached);
            }
        }
    }
    for name in &graph.root {
        reach(name, &graph.selected, &mut reached);
    }
    graph.selected.retain(|name, _| reached.contains(name));

    let mut read_list: Vec<Package> = read_map
        .into_values()
        .filter(|p| reached.contains(&p.name))
        .collect();
    read_list.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.version.cmp(&b.version)));
    graph.read = read_list;

    // Validate namespace ownership & import visibility for every selected package.
    let selected_pkgs: Vec<Package> = graph.selected.values().cloned().collect();
    for pkg in &selected_pkgs {
        graph.check_modules(pkg)?;
    }

    Ok(graph)
}

fn canonical_source(
    workspace: &Path,
    req: &Requirement,
    from: &str,
    base: Option<&Path>,
) -> Result<(String, Option<PathBuf>)> {
    let s = &req.source;
    if !s.path.is_empty() {
        let Some(base_dir) = base else {
            return Err(BuildError::Package(format!(
                "{from} requires {} by path, but only local packages may name local directories",
                req.name
            )));
        };
        let dir = normalize_path(&base_dir.join(&s.path));
        let rel = path_relative_to(workspace, &dir);
        return Ok((format!("path:{rel}"), Some(dir)));
    }
    if !s.git.is_empty() {
        return Ok((format!("git:{}@{}", s.git, s.commit), None));
    }
    let mut c = format!("archive:{}#sha256={}", s.url, s.sha256);
    if !s.strip_prefix.is_empty() {
        c.push_str("&strip_prefix=");
        c.push_str(&s.strip_prefix);
    }
    Ok((c, None))
}

/// Computes a slash-separated path from `base` to `target` (like Go `filepath.Rel`).
fn path_relative_to(base: &Path, target: &Path) -> String {
    let base_norm = normalize_path(base);
    let target_norm = normalize_path(target);
    let base_comps: Vec<_> = base_norm.components().collect();
    let target_comps: Vec<_> = target_norm.components().collect();
    let mut common = 0usize;
    while common < base_comps.len()
        && common < target_comps.len()
        && base_comps[common] == target_comps[common]
    {
        common += 1;
    }
    let mut parts: Vec<String> = Vec::new();
    for _ in common..base_comps.len() {
        parts.push("..".to_string());
    }
    for comp in &target_comps[common..] {
        parts.push(comp.as_os_str().to_string_lossy().into_owned());
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    }
}

#[allow(clippy::too_many_arguments)]
fn load_package_tree(
    workspace: &Path,
    store: &BlobStore<Hash>,
    pins: &BTreeMap<String, Pin>,
    online: bool,
    req: &Requirement,
    source: &str,
    local_dir: Option<&Path>,
    graph: &mut PackageGraph,
) -> Result<BTreeMap<String, Vec<u8>>> {
    if let Some(dir) = local_dir {
        return read_tree(dir, graph);
    }
    let key = format!("{}@{}", req.name, req.version);
    if let Some(pin) = pins.get(&key)
        && pin.source == source
        && let Some(files) = get_tree(store, pin.digest)?
    {
        return Ok(files);
    }
    if !online {
        return Err(BuildError::Package(format!(
            "{source} is not vendored in the package store {}: run hibuild in {} to fetch it and pin it in hi.lock",
            store.dir().display(),
            workspace.display()
        )));
    }
    let files = if !req.source.git.is_empty() {
        fetch_git(&req.source.git, &req.source.commit)?
    } else {
        fetch_archive(&req.source.url, &req.source.sha256, &req.source.strip_prefix)?
    };
    put_tree(store, &files)?;
    Ok(files)
}

/// Fetches a pinned full commit from a git repository into a bare scratch repo
/// and extracts its tree via `git archive --format=tar`.
pub fn fetch_git(url: &str, commit: &str) -> Result<BTreeMap<String, Vec<u8>>> {
    let scratch = std::env::temp_dir().join(format!(
        "hilang-git-{}-{}",
        std::process::id(),
        Hash::bytes(format!("{url}@{commit}").as_bytes()).short_hex()
    ));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch)?;

    let run = (|| -> Result<BTreeMap<String, Vec<u8>>> {
        let run_git = |args: &[&str]| -> Result<Vec<u8>> {
            let out = Command::new("git")
                .arg("-C")
                .arg(&scratch)
                .args(args)
                .env("GIT_TERMINAL_PROMPT", "0")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .output()?;
            if !out.status.success() {
                return Err(BuildError::Package(format!(
                    "git {}: {}",
                    args.join(" "),
                    String::from_utf8_lossy(&out.stderr).trim()
                )));
            }
            Ok(out.stdout)
        };

        run_git(&["init", "-q", "--bare"])?;
        run_git(&["fetch", "-q", "--depth=1", "--no-tags", url, commit])?;
        let tar_bytes = run_git(&["archive", "--format=tar", commit])?;
        extract_archive(&tar_bytes)
    })();

    let _ = fs::remove_dir_all(&scratch);
    run
}

/// Downloads an HTTP archive, verifies its SHA-256 digest, extracts regular files
/// (tar, tar.gz, or zip), and applies `strip_prefix`.
pub fn fetch_archive(
    url: &str,
    expected_sha256: &str,
    strip: &str,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let data = http_get_bytes(url, MAX_ARCHIVE)?;
    let actual = Sha256Hash::bytes(&data).to_hex();
    if actual != expected_sha256 {
        return Err(BuildError::Package(format!(
            "archive {url} has SHA-256 {actual}, but the manifest pins {expected_sha256}"
        )));
    }
    let files = extract_archive(&data)
        .map_err(|e| BuildError::Package(format!("archive {url}: {e}")))?;
    strip_prefix(files, strip)
}

/// Default timeout for HTTP/HTTPS archive fetches.
pub const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum number of 3xx HTTP redirects followed during fetches.
pub const MAX_HTTP_REDIRECTS: u32 = 10;

/// Performs an HTTP or HTTPS GET download via `ureq` (`rustls`) with capped 3xx
/// redirects (max 10), a 60-second global timeout, and a maximum byte size cap.
pub fn http_get_bytes(url: &str, max_bytes: usize) -> Result<Vec<u8>> {
    http_get_bytes_with_timeout(url, max_bytes, DEFAULT_HTTP_TIMEOUT)
}

/// Performs an HTTP or HTTPS GET download via `ureq` (`rustls`) with capped 3xx
/// redirects (max 10), an explicit global timeout, and a maximum byte size cap.
pub fn http_get_bytes_with_timeout(
    url: &str,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Vec<u8>> {
    let uri: http::Uri = url
        .parse()
        .map_err(|e| BuildError::Http(format!("invalid url {url:?}: {e}")))?;
    let scheme = uri.scheme_str().unwrap_or("");
    if scheme != "http" && scheme != "https" {
        return Err(BuildError::Http(format!(
            "unsupported URL scheme {scheme:?} for direct fetch ({url})"
        )));
    }
    if uri.host().is_none() {
        return Err(BuildError::Http(format!("url {url:?} missing host")));
    }

    let agent = ureq::Agent::config_builder()
        .max_redirects(MAX_HTTP_REDIRECTS)
        .max_redirects_will_error(true)
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| BuildError::Http(format!("fetch {url}: {e}")))?;
    if resp.status() != http::StatusCode::OK {
        return Err(BuildError::Http(format!(
            "fetch {url}: HTTP {}",
            resp.status()
        )));
    }

    let limit = (max_bytes as u64).saturating_add(1);
    let mut bytes = Vec::new();
    resp.body_mut()
        .as_reader()
        .take(limit)
        .read_to_end(&mut bytes)
        .map_err(|e| BuildError::Http(format!("read body {url}: {e}")))?;
    if bytes.len() > max_bytes {
        return Err(BuildError::Http(format!(
            "fetch {url}: archive exceeds {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

/// Extracts regular files from a tar, gzip-compressed tar (`.tar.gz`), or ZIP
/// archive (detected by magic bytes). Symlinks, devices, duplicate entries, and
/// escaping paths are rejected.
pub fn extract_archive(data: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    if data.starts_with(b"PK\x03\x04") {
        return extract_zip(data);
    }
    if data.starts_with(&[0x1f, 0x8b]) {
        let gz = GzDecoder::new(data);
        let mut raw = Vec::new();
        gz.take((MAX_ARCHIVE + 1) as u64).read_to_end(&mut raw)?;
        if raw.len() > MAX_ARCHIVE {
            return Err(BuildError::Package(format!(
                "extracted archive exceeds {MAX_ARCHIVE} bytes"
            )));
        }
        return extract_tar(&raw);
    }
    extract_tar(data)
}

fn add_archive_entry(
    files: &mut BTreeMap<String, Vec<u8>>,
    total: &mut usize,
    raw_name: &str,
    content: Vec<u8>,
) -> Result<()> {
    let trimmed = raw_name.trim_start_matches('/');
    let cleaned = clean_slash_path(trimmed);
    if cleaned.is_empty() || cleaned == "." || !is_local_path(&cleaned) {
        return Err(BuildError::Package(format!(
            "entry {raw_name:?} is outside the archive"
        )));
    }
    if files.contains_key(&cleaned) {
        return Err(BuildError::Package(format!(
            "entry {cleaned} appears twice"
        )));
    }
    *total = total.saturating_add(content.len());
    if *total > MAX_ARCHIVE {
        return Err(BuildError::Package(format!(
            "extracted tree exceeds {MAX_ARCHIVE} bytes"
        )));
    }
    files.insert(cleaned, content);
    Ok(())
}

/// POSIX/ustar/PAX tar reader supporting regular files, directories, PAX
/// extended headers (`x`/`g`), and GNU long filenames (`L`).
fn extract_tar(data: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut files = BTreeMap::new();
    let mut total = 0usize;
    let mut offset = 0usize;
    let mut pax_path: Option<String> = None;
    let mut pax_size: Option<usize> = None;
    let mut gnu_longname: Option<String> = None;

    while offset + 512 <= data.len() {
        let header = &data[offset..offset + 512];
        if header.iter().all(|&b| b == 0) {
            break;
        }
        offset += 512;

        let name_field = trim_nul(&header[0..100]);
        let prefix_field = trim_nul(&header[345..500]);
        let default_name = if prefix_field.is_empty() {
            name_field.to_string()
        } else {
            format!("{prefix_field}/{name_field}")
        };
        let size = match pax_size.take() {
            Some(s) => s,
            None => parse_tar_size(&header[124..136])?,
        };
        let typeflag = header[156];

        if offset + size > data.len() {
            return Err(BuildError::Package("truncated tar entry".into()));
        }
        let payload = &data[offset..offset + size];
        let padded = size.div_ceil(512) * 512;
        offset = offset.saturating_add(padded);

        match typeflag {
            b'g' => {
                // Global PAX header (e.g. git archive pax_global_header): ignore.
            }
            b'x' => {
                // Per-file PAX extended header.
                for (k, v) in parse_pax_records(payload) {
                    if k == "path" {
                        pax_path = Some(v);
                    } else if k == "size"
                        && let Ok(parsed) = v.parse::<usize>()
                    {
                        pax_size = Some(parsed);
                    }
                }
            }
            b'L' => {
                // GNU longname extension.
                gnu_longname = Some(trim_nul(payload).to_string());
            }
            b'5' => {
                pax_path = None;
                gnu_longname = None;
            }
            b'0' | 0 => {
                let name = pax_path
                    .take()
                    .or_else(|| gnu_longname.take())
                    .unwrap_or(default_name);
                add_archive_entry(&mut files, &mut total, &name, payload.to_vec())?;
            }
            _ => {
                let name = pax_path
                    .take()
                    .or_else(|| gnu_longname.take())
                    .unwrap_or(default_name);
                return Err(BuildError::Package(format!(
                    "entry {name} is not a regular file or directory"
                )));
            }
        }
    }
    Ok(files)
}

fn trim_nul(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn parse_tar_size(field: &[u8]) -> Result<usize> {
    if field.first() == Some(&0x80) {
        // GNU base-256 big-endian binary size.
        let mut v = 0u64;
        for &b in &field[1..] {
            v = (v << 8) | (b as u64);
        }
        return usize::try_from(v)
            .map_err(|_| BuildError::Package("tar size overflow".into()));
    }
    let s = trim_nul(field).trim();
    if s.is_empty() {
        return Ok(0);
    }
    usize::from_str_radix(s, 8)
        .map_err(|e| BuildError::Package(format!("invalid tar size {s:?}: {e}")))
}

fn parse_pax_records(mut data: &[u8]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let Some(sp) = data.iter().position(|&b| b == b' ') else {
            break;
        };
        let Ok(len_str) = std::str::from_utf8(&data[..sp]) else {
            break;
        };
        let Ok(rec_len) = len_str.parse::<usize>() else {
            break;
        };
        if rec_len == 0 || rec_len > data.len() {
            break;
        }
        let rec = &data[sp + 1..rec_len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Ok(text) = std::str::from_utf8(rec)
            && let Some((k, v)) = text.split_once('=')
        {
            out.push((k.to_string(), v.to_string()));
        }
        data = &data[rec_len..];
    }
    out
}

/// Minimal strict ZIP archive extractor supporting stored (0) and deflate (8) entries.
fn extract_zip(data: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    // Locate End of Central Directory (EOCD) signature PK\x05\x06.
    let min_eocd = 22usize;
    if data.len() < min_eocd {
        return Err(BuildError::Package("truncated zip archive".into()));
    }
    let search_start = data.len().saturating_sub(65535 + min_eocd);
    let eocd_pos = (search_start..=data.len() - min_eocd)
        .rev()
        .find(|&i| &data[i..i + 4] == b"PK\x05\x06")
        .ok_or_else(|| BuildError::Package("zip missing end-of-central-directory".into()))?;

    let entries_count = u16::from_le_bytes([data[eocd_pos + 10], data[eocd_pos + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        data[eocd_pos + 16],
        data[eocd_pos + 17],
        data[eocd_pos + 18],
        data[eocd_pos + 19],
    ]) as usize;

    let mut files = BTreeMap::new();
    let mut total = 0usize;
    let mut pos = cd_offset;

    for _ in 0..entries_count {
        if pos + 46 > data.len() || &data[pos..pos + 4] != b"PK\x01\x02" {
            return Err(BuildError::Package("corrupt zip central directory".into()));
        }
        let method = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
        let comp_size =
            u32::from_le_bytes([data[pos + 20], data[pos + 21], data[pos + 22], data[pos + 23]])
                as usize;
        let name_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[pos + 30], data[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[pos + 32], data[pos + 33]]) as usize;
        let ext_attr =
            u32::from_le_bytes([data[pos + 38], data[pos + 39], data[pos + 40], data[pos + 41]]);
        let local_offset =
            u32::from_le_bytes([data[pos + 42], data[pos + 43], data[pos + 44], data[pos + 45]])
                as usize;

        if pos + 46 + name_len > data.len() {
            return Err(BuildError::Package("truncated zip entry name".into()));
        }
        let name = std::str::from_utf8(&data[pos + 46..pos + 46 + name_len])
            .map_err(|e| BuildError::Package(format!("zip non-utf8 name: {e}")))?
            .to_string();
        pos += 46 + name_len + extra_len + comment_len;

        let unix_mode = ext_attr >> 16;
        let file_type = unix_mode & 0o170000;
        if name.ends_with('/') || file_type == 0o040000 {
            continue;
        }
        if file_type != 0 && file_type != 0o100000 {
            return Err(BuildError::Package(format!(
                "entry {name} is not a regular file"
            )));
        }

        if local_offset + 30 > data.len() || &data[local_offset..local_offset + 4] != b"PK\x03\x04" {
            return Err(BuildError::Package(format!(
                "corrupt local header for zip entry {name}"
            )));
        }
        let l_name_len =
            u16::from_le_bytes([data[local_offset + 26], data[local_offset + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([data[local_offset + 28], data[local_offset + 29]]) as usize;
        let data_start = local_offset + 30 + l_name_len + l_extra_len;
        if data_start + comp_size > data.len() {
            return Err(BuildError::Package(format!(
                "truncated data for zip entry {name}"
            )));
        }
        let comp = &data[data_start..data_start + comp_size];
        let content = match method {
            0 => comp.to_vec(),
            8 => {
                let dec = DeflateDecoder::new(comp);
                let mut out = Vec::new();
                dec.take((MAX_ARCHIVE - total + 1) as u64)
                    .read_to_end(&mut out)?;
                out
            }
            _ => {
                return Err(BuildError::Package(format!(
                    "zip entry {name}: unsupported compression method {method}"
                )));
            }
        };
        add_archive_entry(&mut files, &mut total, &name, content)?;
    }
    Ok(files)
}

/// Keeps only files under `prefix/`, stripping the prefix.
pub fn strip_prefix(
    files: BTreeMap<String, Vec<u8>>,
    prefix: &str,
) -> Result<BTreeMap<String, Vec<u8>>> {
    if prefix.is_empty() {
        return Ok(files);
    }
    let dir = format!("{}/", prefix.trim_matches('/'));
    let mut out = BTreeMap::new();
    for (name, data) in files {
        if let Some(rest) = name.strip_prefix(&dir) {
            out.insert(rest.to_string(), data);
        }
    }
    if out.is_empty() {
        return Err(BuildError::Package(format!(
            "strip_prefix {prefix} matches no file"
        )));
    }
    Ok(out)
}

/// Discovered workspace root directory and its offline-resolved package graph.
#[derive(Debug)]
pub struct Workspace {
    pub dir: PathBuf,
    pub graph: PackageGraph,
}

static DISCOVERED_CACHE: std::sync::LazyLock<Mutex<BTreeMap<PathBuf, Arc<Workspace>>>> =
    std::sync::LazyLock::new(|| Mutex::new(BTreeMap::new()));

/// Discovers the nearest enclosing workspace holding `hi.pkg` above `path` and
/// resolves its packages strictly offline from `hi.lock` and the workspace CAS.
/// Returns `Ok(None)` if `path` is outside any workspace.
pub fn discover(path: &Path) -> Result<Option<Arc<Workspace>>> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut dir = abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("/"));

    loop {
        let candidate = dir.join(MANIFEST_FILE);
        match fs::metadata(&candidate) {
            Ok(m) if m.is_file() => break,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(BuildError::Io(e)),
        }
        match dir.parent() {
            Some(parent) if parent != dir => dir = parent.to_path_buf(),
            _ => return Ok(None),
        }
    }

    {
        let cache = DISCOVERED_CACHE.lock();
        if let Some(ws) = cache.get(&dir)
            && ws.graph.is_current()
        {
            return Ok(Some(Arc::clone(ws)));
        }
    }

    let lock_path = dir.join(LOCK_FILE);
    let pins = read_pins(&lock_path, false)?;
    let cache_dir = cache_path(&dir)
        .map_err(|e| BuildError::Package(format!("workspace {}: {e}", dir.display())))?;
    let mut graph = resolve(&dir, &store_for_cache(&cache_dir), &pins, false)
        .map_err(|e| BuildError::Package(format!("workspace {}: {e}", dir.display())))?;
    graph.stamp(&lock_path);

    let ws = Arc::new(Workspace {
        dir: dir.clone(),
        graph,
    });
    DISCOVERED_CACHE.lock().insert(dir, Arc::clone(&ws));
    Ok(Some(ws))
}
