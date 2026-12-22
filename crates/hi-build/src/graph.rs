//! Action content-addressing (`action_key`), topological DAG resolution,
//! size-budget enforcement, SLSA v1.1 provenance generation, and Rayon-parallel
//! topological DAG build scheduler.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command as OsCommand;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use hi_core::manifest_hash;
use hi_hash::{CborEncoder, CborValue, Hash, cbor_key_cmp};
use hi_manifest::{
    BUILD_TYPE, BuildDefinition, BuildMetadata, Builder, DIGEST_ALGORITHM, PREDICATE_TYPE,
    ResourceDescriptor, RunDetails, STATEMENT_TYPE, SlsaPredicate, Statement,
};
use hi_syntax::DeclKind;
use object::{Object, ObjectSection, SectionFlags};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cas::{ActionRecord, Cas, OutputFile, write_atomic};
use crate::error::{BuildError, Result};
use crate::pkgs::{
    LOCK_FILE, LOCK_VERSION, Lockfile, PackageGraph, Pin, SolverVersion, cache_path, read_pins,
    resolve as resolve_pkgs, verify_lockfile, write_lockfile,
};
use crate::remote::{
    CommandResult, CommandSpec, LocalExecutor, RemoteCache, RemoteClient, find_on_path,
    host_tool_digest,
};
use crate::sandbox::{Enforcement, TOOL_DIR, clean_slash_path, is_local_path, workspace_path};
use crate::starlark_eval::{Config, Rule, load_config};
use crate::worker::{ForeignInput, WorkerKey, WorkerPool, WorkerRequest, WorkerResponse};

/// Toolchain version string embedded in SLSA provenance builder URIs.
pub const TOOLCHAIN_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Target platform triple and resolved CPU feature names.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Platform {
    pub target: String,
    #[serde(default)]
    pub cpu: Vec<String>,
}

/// Complete content-addressable input material for a build action.
/// All paths are workspace-relative so action keys are independent of workspace location.
#[derive(Debug, Clone, Default)]
pub struct KeyMaterial {
    pub inputs: BTreeMap<String, Hash>,
    pub outputs: Vec<String>,
    pub tools: BTreeMap<String, Hash>,
    pub env: BTreeMap<String, String>,
    pub platform: Platform,
    pub flags: BTreeMap<String, serde_json::Value>,
}

/// Computes the action's content address (`BLAKE2b-256`) over the strict RFC 8949
/// canonical CBOR encoding of `{inputs, outputs, tools, env, platform: {target, cpu}, flags}`,
/// returning `(action_key, canonical_cbor_bytes)`.
pub fn action_key(k: &KeyMaterial) -> (Hash, Vec<u8>) {
    let inputs_map = cbor_hash_map(&k.inputs);
    let outputs_arr = CborValue::Array(
        k.outputs
            .iter()
            .map(|s| CborValue::Text(s.clone()))
            .collect(),
    );
    let tools_map = cbor_hash_map(&k.tools);
    let env_map = cbor_str_map(&k.env);
    let platform_map = cbor_text_map(vec![
        ("target", CborValue::Text(k.platform.target.clone())),
        (
            "cpu",
            CborValue::Array(
                k.platform
                    .cpu
                    .iter()
                    .map(|c| CborValue::Text(c.clone()))
                    .collect(),
            ),
        ),
    ]);
    let flags_map = cbor_json_map(&k.flags);

    let root = cbor_text_map(vec![
        ("inputs", inputs_map),
        ("outputs", outputs_arr),
        ("tools", tools_map),
        ("env", env_map),
        ("platform", platform_map),
        ("flags", flags_map),
    ]);

    let mut enc = CborEncoder::with_capacity(512);
    enc.value(&root);
    let blob = enc.into_vec();
    (Hash::bytes(&blob), blob)
}

fn cbor_text_map(mut pairs: Vec<(&str, CborValue)>) -> CborValue {
    pairs.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
    CborValue::Map(
        pairs
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_string()), v))
            .collect(),
    )
}

fn cbor_hash_map(map: &BTreeMap<String, Hash>) -> CborValue {
    let mut pairs: Vec<(&str, CborValue)> = map
        .iter()
        .map(|(k, h)| (k.as_str(), CborValue::Bytes(h.as_bytes().to_vec())))
        .collect();
    pairs.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
    CborValue::Map(
        pairs
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_string()), v))
            .collect(),
    )
}

fn cbor_str_map(map: &BTreeMap<String, String>) -> CborValue {
    let mut pairs: Vec<(&str, CborValue)> = map
        .iter()
        .map(|(k, v)| (k.as_str(), CborValue::Text(v.clone())))
        .collect();
    pairs.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
    CborValue::Map(
        pairs
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_string()), v))
            .collect(),
    )
}

fn cbor_json_map(map: &BTreeMap<String, serde_json::Value>) -> CborValue {
    let mut pairs: Vec<(&str, CborValue)> = map
        .iter()
        .map(|(k, v)| (k.as_str(), json_to_cbor(v)))
        .collect();
    pairs.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
    CborValue::Map(
        pairs
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k.to_string()), v))
            .collect(),
    )
}

fn json_to_cbor(v: &serde_json::Value) -> CborValue {
    match v {
        serde_json::Value::Null => CborValue::Null,
        serde_json::Value::Bool(b) => CborValue::Bool(*b),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                CborValue::Uint(u)
            } else if let Some(i) = n.as_i64() {
                CborValue::NegInt(i)
            } else {
                CborValue::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => CborValue::Text(s.clone()),
        serde_json::Value::Array(arr) => {
            CborValue::Array(arr.iter().map(json_to_cbor).collect())
        }
        serde_json::Value::Object(obj) => {
            let mut pairs: Vec<(&str, CborValue)> = obj
                .iter()
                .map(|(k, val)| (k.as_str(), json_to_cbor(val)))
                .collect();
            pairs.sort_by(|(a, _), (b, _)| cbor_key_cmp(a, b));
            CborValue::Map(
                pairs
                    .into_iter()
                    .map(|(k, val)| (CborValue::Text(k.to_string()), val))
                    .collect(),
            )
        }
    }
}

/// One resolved node in the build DAG.
#[derive(Debug, Clone)]
pub struct BuildNode {
    pub rule: Rule,
    /// Names of direct dependency targets in deterministic order.
    pub deps: Vec<String>,
    /// Workspace-relative outputs declared by this target.
    pub outputs: Vec<String>,
}

/// Resolves a [`Config`] into a topologically ordered build DAG.
/// Rejects non-local outputs, duplicate output producers, unknown dependencies,
/// self-dependencies, and dependency cycles.
pub fn resolve_graph(cfg: &Config) -> Result<Vec<BuildNode>> {
    let mut nodes: BTreeMap<String, BuildNode> = BTreeMap::new();
    let mut producer: BTreeMap<String, String> = BTreeMap::new();

    for name in cfg.names() {
        let r = cfg.rules[&name].clone();
        let outputs = match r.kind.as_str() {
            "hi_library" => vec![format!("{}.hilib", r.name)],
            "hi_binary" => vec![r.name.clone()],
            "hi_test" => vec![format!("{}.testlog", r.name)],
            "action" => r.outs.clone(),
            other => {
                return Err(BuildError::Graph(format!(
                    "{name}: unknown rule kind {other:?}"
                )));
            }
        };
        for o in &outputs {
            if !is_local_path(o) {
                return Err(BuildError::Graph(format!(
                    "{name}: output {o:?} is not inside the workspace"
                )));
            }
            if let Some(prev) = producer.insert(o.clone(), name.clone()) {
                return Err(BuildError::Graph(format!(
                    "output {o} is declared by {prev} and {name}"
                )));
            }
        }
        nodes.insert(
            name,
            BuildNode {
                rule: r,
                deps: Vec::new(),
                outputs,
            },
        );
    }

    for name in cfg.names() {
        let rule = nodes[&name].rule.clone();
        let mut seen = BTreeSet::new();
        let mut deps = Vec::new();
        let mut add_dep = |dep: &str| -> Result<()> {
            if !nodes.contains_key(dep) {
                return Err(BuildError::Graph(format!(
                    "{name}: unknown dependency {dep:?}"
                )));
            }
            if dep == name {
                return Err(BuildError::Graph(format!("{name} depends on itself")));
            }
            if seen.insert(dep.to_string()) {
                deps.push(dep.to_string());
            }
            Ok(())
        };

        for label in &rule.deps {
            let dep = label.strip_prefix(':').unwrap_or(label);
            add_dep(dep)?;
        }
        for src in &rule.srcs {
            if let Some(p) = producer.get(src) {
                add_dep(p)?;
            }
        }
        nodes.get_mut(&name).expect("node exists").deps = deps;
    }

    // DFS topological sort with 3-color cycle detection (0=unvisited, 1=visiting, 2=done).
    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    let mut order: Vec<BuildNode> = Vec::with_capacity(nodes.len());

    fn visit(
        name: &str,
        nodes: &BTreeMap<String, BuildNode>,
        state: &mut BTreeMap<String, u8>,
        order: &mut Vec<BuildNode>,
    ) -> Result<()> {
        match state.get(name).copied().unwrap_or(0) {
            1 => {
                return Err(BuildError::Graph(format!(
                    "dependency cycle through {name}"
                )));
            }
            2 => return Ok(()),
            _ => {}
        }
        state.insert(name.to_string(), 1);
        for dep in &nodes[name].deps {
            visit(dep, nodes, state, order)?;
        }
        state.insert(name.to_string(), 2);
        order.push(nodes[name].clone());
        Ok(())
    }

    for name in cfg.names() {
        visit(&name, &nodes, &mut state, &mut order)?;
    }

    Ok(order)
}

/// Build execution options.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub config_path: PathBuf,
    /// Optional remote cache: `grpc://host:port[/instance]` or `http(s)://host[:port][/prefix]`.
    pub remote: Option<String>,
    /// Optional REAPI v2 execution endpoints (`grpc://...`), used round-robin.
    pub remote_exec: Vec<String>,
    /// `"linux"` (default, 6-namespace + cBPF seccomp) or `"none"`.
    pub sandbox: String,
    /// Stop before executing any uncached action (marks them `"planned"`).
    pub dry_run: bool,
    /// Write `hi.lock` v2 upon successful build.
    pub lock: bool,
    /// Verify `hi.lock` v2 matches the build byte-for-byte.
    pub verify_lock: bool,
    /// Optional path to write the resolved build plan JSON.
    pub plan_path: Option<PathBuf>,
    /// Optional budget limit on total actions in the build graph.
    pub max_actions: Option<usize>,
    /// Explicit path to the `hic` compiler binary; if `None`, searched beside `current_exe` then `PATH`.
    pub hic: Option<PathBuf>,
}

/// Outcome of one build action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionReport {
    pub name: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub key: String,
    /// One of `"executed"`, `"cached"`, `"remote"`, `"planned"`, `"blocked"`, `"failed"`.
    pub status: String,
    #[serde(default)]
    pub outputs: Vec<OutputFile>,
    #[serde(default)]
    pub solvers: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub provenance: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub worker: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
}

/// Summary report returned by [`build`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Report {
    pub config: String,
    pub workspace: String,
    #[serde(default)]
    pub packages: Vec<Pin>,
    #[serde(default)]
    pub actions: Vec<ActionReport>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub lockfile: String,
    pub executed: usize,
    pub cached: usize,
    #[serde(rename = "remoteHits")]
    pub remote_hits: usize,
    #[serde(rename = "remoteExecuted")]
    pub remote_executed: usize,
}

struct PreparedAction {
    key: Hash,
    key_blob: Vec<u8>,
    material: KeyMaterial,
    inputs: BTreeMap<String, Vec<u8>>,
    packages: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    platform: Platform,
    cpu_spec: String,
}

struct BuildSession {
    opts: Options,
    sandbox: String,
    workspace: PathBuf,
    cas: Cas,
    pkgs: PackageGraph,
    node_map: BTreeMap<String, BuildNode>,
    remote_cache: Option<RemoteCache>,
    remote_execs: Vec<RemoteClient>,
    next_exec: AtomicUsize,
    hic: Mutex<Option<(PathBuf, Hash)>>,
    workers: WorkerPool,
    results: Mutex<BTreeMap<String, ActionReport>>,
    stdout: Option<Arc<Mutex<dyn Write + Send>>>,
    rt: tokio::runtime::Runtime,
}

/// Evaluates `opts.config_path`, resolves packages & DAG, and executes the build
/// with Rayon wave-parallelism across independent DAG nodes.
pub fn build(opts: &Options) -> Result<Report> {
    build_with_stdout(opts, None)
}

/// Same as [`build`], optionally redirecting `action()` stdout bytes to `stdout`
/// instead of the process's standard output stream.
pub fn build_with_stdout(
    opts: &Options,
    stdout: Option<Arc<Mutex<dyn Write + Send>>>,
) -> Result<Report> {
    let config_abs = if opts.config_path.is_absolute() {
        opts.config_path.clone()
    } else {
        std::env::current_dir()?.join(&opts.config_path)
    };
    let workspace = config_abs
        .parent()
        .ok_or_else(|| BuildError::Graph("config path has no parent directory".into()))?
        .to_path_buf();
    let lockfile_path = workspace.join(LOCK_FILE);

    let sandbox = match opts.sandbox.as_str() {
        "" => "linux".to_string(),
        "linux" | "none" => opts.sandbox.clone(),
        other => {
            return Err(BuildError::Sandbox(format!(
                "unknown sandbox {other:?} (want linux or none)"
            )));
        }
    };

    let cache_dir = cache_path(&workspace)?;
    let cas = Cas::open(&cache_dir)?;
    let pins = read_pins(&lockfile_path, opts.lock)?;
    let pkgs = resolve_pkgs(&workspace, cas.blobs(), &pins, true)?;
    let cfg = load_config(&config_abs, Some(&pkgs))?;
    let order = resolve_graph(&cfg)?;

    if let Some(max) = opts.max_actions
        && order.len() > max
    {
        return Err(BuildError::Graph(format!(
            "{} actions exceed the budget of {max}",
            order.len()
        )));
    }

    if let Some(plan_path) = &opts.plan_path {
        let plan_actions: Vec<serde_json::Value> = order
            .iter()
            .map(|n| {
                serde_json::json!({
                    "rule": n.rule,
                    "outputs": n.outputs,
                    "deps": n.deps,
                })
            })
            .collect();
        let plan = serde_json::json!({
            "config": opts.config_path.to_string_lossy(),
            "packages": pkgs.pins(),
            "actions": plan_actions,
        });
        let mut encoded = serde_json::to_vec_pretty(&plan)?;
        encoded.push(b'\n');
        write_atomic(plan_path, &encoded, 0o644)?;
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let remote_cache = match &opts.remote {
        Some(ep) if !ep.is_empty() => Some(rt.block_on(RemoteCache::dial(ep))?),
        _ => None,
    };

    let mut remote_execs = Vec::with_capacity(opts.remote_exec.len());
    for ep in &opts.remote_exec {
        let client = rt.block_on(RemoteClient::connect(ep))?;
        rt.block_on(client.check_capabilities(true))?;
        remote_execs.push(client);
    }

    let node_map: BTreeMap<String, BuildNode> = order
        .iter()
        .map(|n| (n.rule.name.clone(), n.clone()))
        .collect();

    let session = BuildSession {
        opts: opts.clone(),
        sandbox,
        workspace: workspace.clone(),
        cas,
        pkgs,
        node_map,
        remote_cache,
        remote_execs,
        next_exec: AtomicUsize::new(0),
        hic: Mutex::new(None),
        workers: WorkerPool::new(),
        results: Mutex::new(BTreeMap::new()),
        stdout,
        rt,
    };

    let build_res = session.run_dag(&order);
    let stop_res = session.workers.stop_all();

    let mut rep = Report {
        config: opts.config_path.to_string_lossy().into_owned(),
        workspace: workspace.to_string_lossy().into_owned(),
        packages: session.pkgs.pins(),
        actions: Vec::with_capacity(order.len()),
        lockfile: lockfile_path.to_string_lossy().into_owned(),
        executed: 0,
        cached: 0,
        remote_hits: 0,
        remote_executed: 0,
    };

    let results_map = session.results.lock();
    for node in &order {
        if let Some(ar) = results_map.get(&node.rule.name) {
            match ar.status.as_str() {
                "executed" => {
                    rep.executed += 1;
                    if ar.worker != "local" && !ar.worker.is_empty() {
                        rep.remote_executed += 1;
                    }
                }
                "cached" => rep.cached += 1,
                "remote" => rep.remote_hits += 1,
                _ => {}
            }
            rep.actions.push(ar.clone());
        }
    }
    drop(results_map);

    build_res?;
    stop_res?;

    if opts.verify_lock || opts.lock {
        let lock = session.build_lockfile(&order)?;
        if opts.verify_lock {
            verify_lockfile(&lockfile_path, &lock)?;
        }
        if opts.lock {
            write_lockfile(&lockfile_path, &lock)?;
        }
    }

    Ok(rep)
}

impl BuildSession {
    /// Executes the build DAG wave-by-wave using Rayon `par_iter` over all ready
    /// nodes whose dependencies have completed.
    fn run_dag(&self, order: &[BuildNode]) -> Result<()> {
        let mut remaining_deps: BTreeMap<String, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for n in order {
            remaining_deps.insert(n.rule.name.clone(), n.deps.len());
            for d in &n.deps {
                dependents
                    .entry(d.clone())
                    .or_default()
                    .push(n.rule.name.clone());
            }
        }

        let mut ready: Vec<String> = order
            .iter()
            .filter(|n| n.deps.is_empty())
            .map(|n| n.rule.name.clone())
            .collect();

        let mut first_error: Option<BuildError> = None;

        while !ready.is_empty() {
            let wave = std::mem::take(&mut ready);
            let wave_outcomes: Vec<(String, ActionReport, Option<BuildError>)> = wave
                .par_iter()
                .map(|name| {
                    let node = &self.node_map[name];
                    let blocked = {
                        let results = self.results.lock();
                        node.deps.iter().any(|d| {
                            results.get(d).is_some_and(|r| {
                                matches!(r.status.as_str(), "failed" | "blocked" | "planned")
                            })
                        })
                    };
                    if blocked {
                        let ar = ActionReport {
                            name: node.rule.name.clone(),
                            kind: node.rule.kind.clone(),
                            key: String::new(),
                            status: "blocked".to_string(),
                            outputs: Vec::new(),
                            solvers: Vec::new(),
                            provenance: String::new(),
                            worker: String::new(),
                            error: String::new(),
                        };
                        return (name.clone(), ar, None);
                    }

                    let mut ar = ActionReport {
                        name: node.rule.name.clone(),
                        kind: node.rule.kind.clone(),
                        key: String::new(),
                        status: String::new(),
                        outputs: Vec::new(),
                        solvers: Vec::new(),
                        provenance: String::new(),
                        worker: String::new(),
                        error: String::new(),
                    };

                    match self.run_action(node, &mut ar) {
                        Ok(()) => (name.clone(), ar, None),
                        Err(BuildError::DryRun) => {
                            ar.status = "planned".to_string();
                            (name.clone(), ar, Some(BuildError::DryRun))
                        }
                        Err(err) => {
                            ar.status = "failed".to_string();
                            ar.error = err.to_string();
                            let wrapped = BuildError::ActionFailed {
                                name: node.rule.name.clone(),
                                message: err.to_string(),
                            };
                            (name.clone(), ar, Some(wrapped))
                        }
                    }
                })
                .collect();

            {
                let mut results = self.results.lock();
                for (name, ar, err) in wave_outcomes {
                    results.insert(name.clone(), ar);
                    if let Some(e) = err
                        && first_error.is_none()
                    {
                        first_error = Some(e);
                    }
                    if let Some(children) = dependents.get(&name) {
                        for child in children {
                            if let Some(cnt) = remaining_deps.get_mut(child) {
                                *cnt = cnt.saturating_sub(1);
                                if *cnt == 0 {
                                    ready.push(child.clone());
                                }
                            }
                        }
                    }
                }
            }
            ready.sort();
        }

        match first_error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn find_hic(&self) -> Result<(PathBuf, Hash)> {
        let mut guard = self.hic.lock();
        if let Some(cached) = &*guard {
            return Ok(cached.clone());
        }
        let path = if let Some(p) = &self.opts.hic {
            p.clone()
        } else {
            let self_exe = std::env::current_exe()?;
            let beside = self_exe
                .parent()
                .map(|p| p.join("hic"))
                .unwrap_or_else(|| PathBuf::from("hic"));
            if beside.exists() {
                beside
            } else {
                find_on_path("hic").ok_or_else(|| {
                    BuildError::Worker(format!(
                        "hic not found beside {} or on PATH",
                        self_exe.display()
                    ))
                })?
            }
        };
        let data = fs::read(&path)
            .map_err(|e| BuildError::Worker(format!("hic {}: {e}", path.display())))?;
        let digest = Hash::bytes(&data);
        *guard = Some((path.clone(), digest));
        Ok((path, digest))
    }

    fn hi_sources(&self, node: &BuildNode) -> Vec<String> {
        let mut set = BTreeSet::new();
        fn walk(
            node: &BuildNode,
            node_map: &BTreeMap<String, BuildNode>,
            set: &mut BTreeSet<String>,
        ) {
            if node.rule.kind == "action" {
                return;
            }
            for s in &node.rule.srcs {
                set.insert(s.clone());
            }
            for dep in &node.deps {
                if let Some(d) = node_map.get(dep) {
                    walk(d, node_map, set);
                }
            }
        }
        walk(node, &self.node_map, &mut set);
        set.into_iter().collect()
    }

    fn prepare(&self, node: &BuildNode) -> Result<PreparedAction> {
        let r = &node.rule;
        let mut files: Vec<String> = if r.kind == "action" {
            r.srcs.clone()
        } else {
            let mut srcs = self.hi_sources(node);
            for link in &r.link {
                if !srcs.contains(link) {
                    srcs.push(link.clone());
                }
            }
            srcs
        };

        {
            let results = self.results.lock();
            for dep in &node.deps {
                if let Some(dep_res) = results.get(dep) {
                    for o in &dep_res.outputs {
                        if !files.contains(&o.path) {
                            files.push(o.path.clone());
                        }
                    }
                }
            }
        }

        let mut inputs = BTreeMap::new();
        for rel in &files {
            let full = workspace_path(&self.workspace, rel)?;
            inputs.insert(rel.clone(), fs::read(&full)?);
        }

        let mut material = KeyMaterial {
            inputs: BTreeMap::new(),
            outputs: node.outputs.clone(),
            tools: BTreeMap::new(),
            env: BTreeMap::new(),
            platform: Platform::default(),
            flags: BTreeMap::new(),
        };
        material.flags.insert(
            "kind".to_string(),
            serde_json::Value::String(r.kind.clone()),
        );
        material.flags.insert(
            "sandbox".to_string(),
            serde_json::Value::String(self.sandbox.clone()),
        );
        for (path, bytes) in &inputs {
            material.inputs.insert(path.clone(), Hash::bytes(bytes));
        }

        let mut packages = BTreeMap::new();
        let platform;
        let cpu_spec;

        if r.kind == "action" {
            platform = Platform {
                target: host_triple().to_string(),
                cpu: Vec::new(),
            };
            cpu_spec = String::new();
            material
                .env
                .insert("PATH".to_string(), "/usr/bin:/bin".to_string());
            for (k, v) in &r.env {
                material.env.insert(k.clone(), v.clone());
            }
            material
                .flags
                .insert("argv".to_string(), serde_json::json!(r.cmd));
            let (_, tool_digest) = host_tool_digest(&r.cmd[0])?;
            material.tools.insert(r.cmd[0].clone(), tool_digest);
        } else {
            let (triple, features, spec) = resolve_target(&r.target, &r.cpu)?;
            platform = Platform {
                target: triple,
                cpu: features,
            };
            cpu_spec = spec;
            let (_, hic_digest) = self.find_hic()?;
            material.tools.insert("hic".to_string(), hic_digest);
            material.flags.insert(
                "solver".to_string(),
                serde_json::Value::String(r.solver.clone()),
            );
            material
                .flags
                .insert("opt".to_string(), serde_json::json!(r.opt));
            material
                .flags
                .insert("srcs".to_string(), serde_json::json!(r.srcs));
            if !r.link.is_empty() {
                material
                    .flags
                    .insert("link".to_string(), serde_json::json!(r.link));
            }
            material
                .flags
                .insert("budgets".to_string(), serde_json::json!(r.budgets));

            let mut hi_src_map = BTreeMap::new();
            for p in self.hi_sources(node) {
                if let Some(b) = inputs.get(&p) {
                    hi_src_map.insert(p, b.clone());
                }
            }
            let used = self.pkgs.workspace_imports(&hi_src_map)?;
            packages = self.pkgs.module_files(&used);
            for (pkg_name, pkg_files) in &packages {
                for (path, bytes) in pkg_files {
                    material
                        .inputs
                        .insert(format!("@{pkg_name}//{path}"), Hash::bytes(bytes));
                }
            }
        }

        material.platform = platform.clone();
        let (key, key_blob) = action_key(&material);
        Ok(PreparedAction {
            key,
            key_blob,
            material,
            inputs,
            packages,
            platform,
            cpu_spec,
        })
    }

    fn run_action(&self, node: &BuildNode, ar: &mut ActionReport) -> Result<()> {
        let prepared = self.prepare(node)?;
        ar.key = prepared.key.to_hex();

        let mut rec = self.cas.get_action(prepared.key)?;
        let mut status = "cached";

        if rec.is_none()
            && let Some(remote) = &self.remote_cache
            && let Some((remote_rec, blobs)) = self.rt.block_on(remote.get_action(
                prepared.key,
                &prepared.key_blob,
                |h| self.cas.has(h),
            ))?
        {
            status = "remote";
            for bytes in blobs.values() {
                self.cas.put(bytes)?;
            }
            self.cas.put_action(prepared.key, &remote_rec)?;
            rec = Some(remote_rec);
        }

        let mut enforced: Option<Enforcement> = None;
        let rec = match rec {
            Some(existing) => existing,
            None => {
                if self.opts.dry_run {
                    return Err(BuildError::DryRun);
                }
                let (exec_rec, enf, worker_name) = self.execute(node, &prepared)?;
                enforced = Some(enf);
                status = "executed";
                ar.worker = worker_name;
                self.cas.put_action(prepared.key, &exec_rec)?;

                if let Some(remote) = &self.remote_cache {
                    let mut blobs = BTreeMap::new();
                    for o in &exec_rec.outputs {
                        blobs.insert(o.digest, self.cas.get_required(o.digest)?);
                    }
                    self.rt.block_on(remote.put_action(
                        prepared.key,
                        &prepared.key_blob,
                        &exec_rec,
                        &blobs,
                    ))?;
                }
                exec_rec
            }
        };

        self.materialize(&rec)?;
        ar.status = status.to_string();
        ar.outputs = rec.outputs.clone();
        ar.solvers = rec.solvers.clone();
        let prov_path = self.write_provenance(node, &prepared, &rec, status, enforced.as_ref())?;
        ar.provenance = prov_path.to_string_lossy().into_owned();
        Ok(())
    }

    fn materialize(&self, rec: &ActionRecord) -> Result<()> {
        for o in &rec.outputs {
            let path = workspace_path(&self.workspace, &o.path)?;
            let mode = if o.executable { 0o755 } else { 0o644 };
            if let Ok(have) = fs::read(&path)
                && Hash::bytes(&have) == o.digest
            {
                fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;
                continue;
            }
            let data = self.cas.get_required(o.digest)?;
            write_atomic(&path, &data, mode)?;
        }
        Ok(())
    }

    fn store_output(&self, path: &str, data: &[u8], executable: bool) -> Result<OutputFile> {
        let digest = self.cas.put(data)?;
        Ok(OutputFile {
            path: path.to_string(),
            digest,
            size: data.len() as i64,
            executable,
        })
    }

    fn run_command(&self, cmd: &CommandSpec) -> Result<(CommandResult, String)> {
        if self.remote_execs.is_empty() {
            let (hic, hic_digest) = match self.hic.lock().clone() {
                Some((p, h)) => (Some(p), Some(h)),
                None => (None, None),
            };
            let local = LocalExecutor {
                sandbox: self.sandbox.clone(),
                hic,
                hic_digest,
            };
            let res = local.run(cmd)?;
            res.check_exit(&cmd.argv)
                .map_err(|e| BuildError::Sandbox(format!("on local: {e}")))?;
            Ok((res, "local".to_string()))
        } else {
            let idx = self.next_exec.fetch_add(1, AtomicOrdering::Relaxed);
            let client = &self.remote_execs[idx % self.remote_execs.len()];
            let res = self.rt.block_on(client.execute_command(cmd))?;
            res.check_exit(&cmd.argv)
                .map_err(|e| BuildError::Remote(format!("on {}: {e}", client.endpoint())))?;
            Ok((res, client.endpoint().to_string()))
        }
    }

    fn execute(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
    ) -> Result<(ActionRecord, Enforcement, String)> {
        match node.rule.kind.as_str() {
            "action" => self.execute_command(node, prepared),
            "hi_library" => self.execute_library(node, prepared),
            _ => self.execute_binary(node, prepared),
        }
    }

    fn execute_command(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
    ) -> Result<(ActionRecord, Enforcement, String)> {
        let cmd = CommandSpec {
            argv: node.rule.cmd.clone(),
            env: prepared.material.env.clone(),
            inputs: prepared.inputs.clone(),
            executable: BTreeSet::new(),
            symlinks: BTreeMap::new(),
            dir: String::new(),
            outputs: node.outputs.clone(),
            tools: prepared.material.tools.clone(),
        };
        let (res, worker) = self.run_command(&cmd)?;
        if !res.stdout.is_empty() {
            if let Some(sink) = &self.stdout {
                let mut guard = sink.lock();
                guard.write_all(&res.stdout)?;
                guard.flush()?;
            } else {
                let mut out = std::io::stdout().lock();
                out.write_all(&res.stdout)?;
                out.flush()?;
            }
        }
        let mut outputs = Vec::with_capacity(node.outputs.len());
        for o in &node.outputs {
            let data = res.output_file(o)?;
            outputs.push(self.store_output(o, data, false)?);
        }
        Ok((
            ActionRecord {
                outputs,
                solvers: Vec::new(),
            },
            res.enforced,
            worker,
        ))
    }

    fn compile(
        &self,
        prepared: &PreparedAction,
        req: &WorkerRequest,
    ) -> Result<(WorkerResponse, Enforcement, String)> {
        let (hic_path, hic_digest) = self.find_hic()?;
        let (resp, enforced, worker_name) = if self.remote_execs.is_empty() {
            let key = WorkerKey {
                hic_digest,
                target: prepared.platform.target.clone(),
                cpu: prepared.platform.cpu.clone(),
            };
            let (resp, enforced) = self
                .workers
                .compile(key, &hic_path, &self.sandbox, req)?;
            (resp, enforced, "local".to_string())
        } else {
            let encoded = serde_json::to_vec(req)?;
            let mut env = BTreeMap::new();
            env.insert("PATH".to_string(), format!("{TOOL_DIR}:/usr/bin:/bin"));
            let mut inputs = BTreeMap::new();
            inputs.insert("request.json".to_string(), encoded);
            let mut tools = BTreeMap::new();
            tools.insert("hic".to_string(), hic_digest);
            let cmd = CommandSpec {
                argv: vec![
                    "hic".to_string(),
                    "--request".to_string(),
                    "request.json".to_string(),
                    "--response".to_string(),
                    "response.json".to_string(),
                ],
                env,
                inputs,
                executable: BTreeSet::new(),
                symlinks: BTreeMap::new(),
                dir: String::new(),
                outputs: vec!["response.json".to_string()],
                tools,
            };
            let (res, worker_name) = self.run_command(&cmd)?;
            let data = res.output_file("response.json")?;
            let resp: WorkerResponse = serde_json::from_slice(data)?;
            (resp, res.enforced, worker_name)
        };

        if !resp.error.is_empty() {
            return Err(BuildError::Worker(resp.error));
        }
        Ok((resp, enforced, worker_name))
    }

    fn build_worker_request(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
        src: &str,
        emit: &str,
    ) -> Result<WorkerRequest> {
        let mut modules = BTreeMap::new();
        for p in self.hi_sources(node) {
            if let Some(bytes) = prepared.inputs.get(&p) {
                modules.insert(p, bytes.clone());
            }
        }
        let prov = serde_json::to_vec(&self.statement(node, prepared, None))?;
        let mut link = Vec::new();
        if emit == "elf" {
            for p in &node.rule.link {
                if let Some(data) = prepared.inputs.get(p) {
                    link.push(ForeignInput {
                        name: p.clone(),
                        data: data.clone(),
                    });
                }
            }
        }
        Ok(WorkerRequest {
            source: prepared.inputs.get(src).cloned().unwrap_or_default(),
            source_path: src.to_string(),
            modules,
            packages: prepared.packages.clone(),
            target: prepared.platform.target.clone(),
            target_cpu: prepared.cpu_spec.clone(),
            emit: emit.to_string(),
            opt: node.rule.opt,
            solver: node.rule.solver.clone(),
            provenance: prov,
            link,
        })
    }

    fn execute_library(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
    ) -> Result<(ActionRecord, Enforcement, String)> {
        let mut enforced = Enforcement::default();
        let mut worker = String::from("local");
        let mut solvers = BTreeSet::new();
        let mut obligations = 0usize;
        let mut srcs_map = BTreeMap::new();

        for src in &node.rule.srcs {
            let req = self.build_worker_request(node, prepared, src, "check")?;
            let (resp, enf, w) = self.compile(prepared, &req)?;
            enforced = enf;
            worker = w;
            obligations += resp.obligations;
            for sv in resp.solvers {
                solvers.insert(sv);
            }
            if let Some(bytes) = prepared.inputs.get(src) {
                srcs_map.insert(src.clone(), Hash::bytes(bytes).to_hex());
            }
        }

        let iface = serde_json::json!({
            "name": node.rule.name,
            "srcs": srcs_map,
            "obligations": obligations,
            "solver": node.rule.solver,
            "budgets": node.rule.budgets,
        });
        let mut bytes = serde_json::to_vec_pretty(&iface)?;
        bytes.push(b'\n');
        let out = self.store_output(&node.outputs[0], &bytes, false)?;
        Ok((
            ActionRecord {
                outputs: vec![out],
                solvers: solvers.into_iter().collect(),
            },
            enforced,
            worker,
        ))
    }

    fn execute_binary(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
    ) -> Result<(ActionRecord, Enforcement, String)> {
        let candidates = if node.rule.srcs.is_empty() {
            self.hi_sources(node)
        } else {
            node.rule.srcs.clone()
        };
        let mut modules = BTreeMap::new();
        for p in self.hi_sources(node) {
            if let Some(b) = prepared.inputs.get(&p) {
                modules.insert(p, b.clone());
            }
        }
        let root = program_root(&node.rule.name, &candidates, &modules)?;
        let req = self.build_worker_request(node, prepared, &root, "elf")?;
        let (resp, enforced, worker) = self.compile(prepared, &req)?;

        if let Some((limit, from)) = self.size_budget(node)? {
            let size = code_size(&resp.output)?;
            if size > limit {
                return Err(BuildError::Graph(format!(
                    "binary has {size} bytes of code, over the {limit}-byte size budget of {from}"
                )));
            }
        }

        if node.rule.kind == "hi_binary" {
            let out = self.store_output(&node.outputs[0], &resp.output, true)?;
            return Ok((
                ActionRecord {
                    outputs: vec![out],
                    solvers: resp.solvers,
                },
                enforced,
                worker,
            ));
        }

        // hi_test: run the compiled binary in the sandbox; passes on exit code 0.
        let mut inputs = BTreeMap::new();
        inputs.insert(node.rule.name.clone(), resp.output);
        let mut executable = BTreeSet::new();
        executable.insert(node.rule.name.clone());
        let cmd = CommandSpec {
            argv: vec![format!("./{}", node.rule.name)],
            env: BTreeMap::new(),
            inputs,
            executable,
            symlinks: BTreeMap::new(),
            dir: String::new(),
            outputs: Vec::new(),
            tools: BTreeMap::new(),
        };
        let (res, test_worker) = self.run_command(&cmd)?;
        let mut log = res.stdout;
        log.extend_from_slice(&res.stderr);
        let out = self.store_output(&node.outputs[0], &log, false)?;
        Ok((
            ActionRecord {
                outputs: vec![out],
                solvers: resp.solvers,
            },
            res.enforced,
            test_worker,
        ))
    }

    fn size_budget(&self, node: &BuildNode) -> Result<Option<(u64, String)>> {
        let mut best: Option<(u64, String)> = None;
        fn walk(
            n: &BuildNode,
            node_map: &BTreeMap<String, BuildNode>,
            best: &mut Option<(u64, String)>,
        ) -> Result<()> {
            if let Some(text) = n.rule.budgets.get("size") {
                let v = parse_size(text).map_err(|e| {
                    BuildError::Graph(format!("{} size budget: {e}", n.rule.name))
                })?;
                if best.as_ref().is_none_or(|(b, _)| v < *b) {
                    *best = Some((v, n.rule.name.clone()));
                }
            }
            for dep in &n.deps {
                if let Some(d) = node_map.get(dep) {
                    walk(d, node_map, best)?;
                }
            }
            Ok(())
        }
        walk(node, &self.node_map, &mut best)?;
        Ok(best)
    }

    fn statement(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
        rec: Option<&ActionRecord>,
    ) -> Statement {
        let subject = match rec {
            Some(r) => r
                .outputs
                .iter()
                .map(|o| {
                    let mut digest = BTreeMap::new();
                    digest.insert(DIGEST_ALGORITHM.to_string(), o.digest.to_hex());
                    ResourceDescriptor {
                        name: o.path.clone(),
                        digest,
                        content: None,
                    }
                })
                .collect(),
            None => Vec::new(),
        };

        let mut ext = serde_json::Map::new();
        ext.insert(
            "rule".to_string(),
            serde_json::to_value(&node.rule).unwrap_or(serde_json::Value::Null),
        );

        let mut internal = serde_json::Map::new();
        internal.insert(
            "platform".to_string(),
            serde_json::to_value(&prepared.platform).unwrap_or(serde_json::Value::Null),
        );
        internal.insert(
            "env".to_string(),
            serde_json::to_value(&prepared.material.env).unwrap_or(serde_json::Value::Null),
        );
        internal.insert(
            "flags".to_string(),
            serde_json::to_value(&prepared.material.flags).unwrap_or(serde_json::Value::Null),
        );

        let mut deps = Vec::new();
        for (path, h) in &prepared.material.inputs {
            let mut digest = BTreeMap::new();
            digest.insert(DIGEST_ALGORITHM.to_string(), h.to_hex());
            deps.push(ResourceDescriptor {
                name: path.clone(),
                digest,
                content: None,
            });
        }
        for (name, h) in &prepared.material.tools {
            let mut digest = BTreeMap::new();
            digest.insert(DIGEST_ALGORITHM.to_string(), h.to_hex());
            deps.push(ResourceDescriptor {
                name: format!("tool:{name}"),
                digest,
                content: None,
            });
        }
        deps.sort_by(|a, b| a.name.cmp(&b.name));

        Statement {
            statement_type: STATEMENT_TYPE.to_string(),
            subject,
            predicate_type: PREDICATE_TYPE.to_string(),
            predicate: SlsaPredicate {
                build_definition: BuildDefinition {
                    build_type: BUILD_TYPE.to_string(),
                    external_parameters: ext,
                    internal_parameters: internal,
                    resolved_dependencies: deps,
                },
                run_details: RunDetails {
                    builder: Builder {
                        id: format!("https://hilang.dev/hibuild@{TOOLCHAIN_VERSION}"),
                    },
                    metadata: BuildMetadata {
                        invocation_id: prepared.key.to_hex(),
                    },
                    byproducts: Vec::new(),
                },
            },
        }
    }

    fn write_provenance(
        &self,
        node: &BuildNode,
        prepared: &PreparedAction,
        rec: &ActionRecord,
        status: &str,
        enforced: Option<&Enforcement>,
    ) -> Result<PathBuf> {
        let path = self.cas.provenance_path(prepared.key);
        if enforced.is_none() && path.exists() {
            return Ok(path);
        }
        let mut st = self.statement(node, prepared, Some(rec));
        st.predicate
            .run_details
            .byproducts
            .push(ResourceDescriptor {
                name: "solvers".to_string(),
                digest: BTreeMap::new(),
                content: Some(serde_json::to_value(&rec.solvers)?),
            });
        if let Some(enf) = enforced {
            st.predicate
                .run_details
                .byproducts
                .push(ResourceDescriptor {
                    name: "sandbox".to_string(),
                    digest: BTreeMap::new(),
                    content: Some(serde_json::to_value(enf)?),
                });
        } else {
            st.predicate
                .run_details
                .byproducts
                .push(ResourceDescriptor {
                    name: "origin".to_string(),
                    digest: BTreeMap::new(),
                    content: Some(serde_json::Value::String(format!(
                        "result taken from the {status} action cache; this build observed no execution"
                    ))),
                });
        }
        self.cas.write_provenance(prepared.key, &st)
    }

    fn build_lockfile(&self, order: &[BuildNode]) -> Result<Lockfile> {
        let mut sources = BTreeMap::new();
        let mut tools = BTreeMap::new();
        let mut targets = BTreeSet::new();
        let mut actions = BTreeMap::new();

        let results = self.results.lock();
        for node in order {
            if let Some(ar) = results.get(&node.rule.name) {
                actions.insert(node.rule.name.clone(), ar.key.clone());
            }
            if node.rule.kind != "action" {
                for src in &node.rule.srcs {
                    let data = fs::read(self.workspace.join(src))?;
                    sources.insert(src.clone(), Hash::bytes(&data));
                }
                let (triple, _, _) = resolve_target(&node.rule.target, &node.rule.cpu)?;
                targets.insert(triple);
            } else if let Some(cmd0) = node.rule.cmd.first() {
                let (_, digest) = host_tool_digest(cmd0)?;
                tools.insert(cmd0.clone(), digest);
            }
        }
        drop(results);

        if let Some((_, hic_digest)) = &*self.hic.lock() {
            tools.insert("hic".to_string(), *hic_digest);
        }

        let mut solvers = Vec::new();
        for name in ["z3", "cvc5"] {
            if let Some(path) = find_on_path(name)
                && let Ok(out) = OsCommand::new(&path).arg("--version").output()
                && out.status.success()
                && let Ok(bytes) = fs::read(&path)
            {
                let first = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                solvers.push(SolverVersion {
                    name: name.to_string(),
                    version: first,
                    digest: Hash::bytes(&bytes),
                });
            }
        }

        Ok(Lockfile {
            version: LOCK_VERSION,
            packages: self.pkgs.pins(),
            sources,
            tools,
            solvers,
            targets: targets.into_iter().collect(),
            law_set: manifest_hash()
                .map_err(|e| BuildError::Lockfile(format!("stdlib manifest hash: {e}")))?,
            actions,
        })
    }
}

/// Identifies the single source among `candidates` not imported by any file in `sources`.
pub fn program_root(
    name: &str,
    candidates: &[String],
    sources: &BTreeMap<String, Vec<u8>>,
) -> Result<String> {
    let mut imported = BTreeSet::new();
    for (path, data) in sources {
        let file = hi_syntax::parse(data, Hash::bytes(data))
            .map_err(|e| BuildError::Graph(format!("{name}: {path}: {e}")))?;
        for decl in &file.decls {
            if decl.kind == DeclKind::Import {
                imported.insert(format!("{}.hi", decl.path.replace("::", "/")));
            }
        }
    }
    let roots: Vec<String> = candidates
        .iter()
        .filter(|c| !imported.contains(&clean_slash_path(c)))
        .cloned()
        .collect();
    if roots.len() != 1 {
        return Err(BuildError::Graph(format!(
            "{name}: {} sources ({}) are not imported by another; a binary needs exactly one program root",
            roots.len(),
            roots.join(", ")
        )));
    }
    Ok(roots[0].clone())
}

/// Parses a human-readable byte size budget (`B`, `KiB`, `MiB`, `GiB`).
pub fn parse_size(text: &str) -> Result<u64> {
    const UNITS: &[(&str, u64)] = &[
        ("GiB", 1 << 30),
        ("MiB", 1 << 20),
        ("KiB", 1 << 10),
        ("B", 1),
    ];
    for &(suffix, scale) in UNITS {
        if let Some(num) = text.strip_suffix(suffix) {
            let v: u64 = num
                .trim()
                .parse()
                .map_err(|_| BuildError::Graph(format!("{text:?} is not a size")))?;
            return v
                .checked_mul(scale)
                .ok_or_else(|| BuildError::Graph(format!("{text:?} overflows u64")));
        }
    }
    Err(BuildError::Graph(format!(
        "{text:?} is not a size (want a number with B, KiB, MiB or GiB)"
    )))
}

/// Computes total executable code bytes (`SHF_EXECINSTR`) of an ELF binary.
pub fn code_size(binary: &[u8]) -> Result<u64> {
    let obj = object::File::parse(binary)
        .map_err(|e| BuildError::Graph(format!("size budget: {e}")))?;
    let mut total = 0u64;
    for section in obj.sections() {
        let is_exec = match section.flags() {
            SectionFlags::Elf { sh_flags, .. } => {
                (sh_flags & object::elf::SHF_EXECINSTR) != object::elf::SectionFlags(0)
            }
            _ => section.kind() == object::SectionKind::Text,
        };
        if is_exec {
            total = total.saturating_add(section.size());
        }
    }
    Ok(total)
}

/// Returns the host target triple string.
pub fn host_triple() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        "x86_64-unknown-linux-gnu"
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        "aarch64-unknown-linux-gnu"
    }
    #[cfg(all(target_arch = "riscv64", target_os = "linux"))]
    {
        "riscv64-unknown-linux-gnu"
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_os = "linux"),
        all(target_arch = "aarch64", target_os = "linux"),
        all(target_arch = "riscv64", target_os = "linux"),
    )))]
    {
        "x86_64-unknown-linux-gnu"
    }
}

/// All 10 supported HILANG target triples (matching `hi-codegen` and `hi-mir`).
const SUPPORTED_TRIPLES: &[&str] = &[
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "riscv64-unknown-linux-gnu",
    "x86_64-unknown-none-elf",
    "aarch64-unknown-none-elf",
    "riscv64-unknown-none-elf",
    "wasm32-wasi",
    "wasm32-wasi-threads",
    "wasm64-wasi",
    "bpfel-unknown-none",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpuArch {
    X86_64,
    AArch64,
    RiscV64,
    Bpf,
    Wasm32,
    Wasm64,
}

impl CpuArch {
    fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "aarch64",
            Self::RiscV64 => "riscv64",
            Self::Bpf => "bpf",
            Self::Wasm32 => "wasm32",
            Self::Wasm64 => "wasm64",
        }
    }

    fn has_cpu(self) -> bool {
        matches!(self, Self::X86_64 | Self::AArch64 | Self::RiscV64)
    }

    fn baseline(self) -> Option<&'static str> {
        match self {
            Self::X86_64 => Some("x86-64"),
            Self::AArch64 => Some("armv8-a"),
            Self::RiscV64 => Some("rv64gc"),
            _ => None,
        }
    }

    fn example_cpu(self) -> &'static str {
        match self {
            Self::X86_64 => "x86-64-v3",
            Self::AArch64 => "armv8.1-a",
            Self::RiscV64 => "rva22u64",
            _ => "",
        }
    }
}

struct CpuFeatureInfo {
    bit: u32,
    name: &'static str,
    arch: CpuArch,
    cpuinfo: &'static str,
}

const FEAT_POPCNT: u32 = 1 << 0;
const FEAT_LZCNT: u32 = 1 << 1;
const FEAT_BMI1: u32 = 1 << 2;
const FEAT_BMI2: u32 = 1 << 3;
const FEAT_AVX2: u32 = 1 << 4;
const FEAT_LSE: u32 = 1 << 5;
const FEAT_CSSC: u32 = 1 << 6;
const FEAT_ZBA: u32 = 1 << 7;
const FEAT_ZBB: u32 = 1 << 8;
const FEAT_ZICOND: u32 = 1 << 9;
const FEAT_IBT: u32 = 1 << 10;
const FEAT_SHSTK: u32 = 1 << 11;
const FEAT_ZICBOP: u32 = 1 << 12;
const FEAT_V: u32 = 1 << 13;
const FEAT_THREADS: u32 = 1 << 14;

/// Exact feature catalogue matching `crates/hi-mir/src/cpu.rs`.
const FEATURE_CATALOGUE: &[CpuFeatureInfo] = &[
    CpuFeatureInfo { bit: FEAT_POPCNT, name: "popcnt", arch: CpuArch::X86_64, cpuinfo: "popcnt" },
    CpuFeatureInfo { bit: FEAT_LZCNT, name: "lzcnt", arch: CpuArch::X86_64, cpuinfo: "abm" },
    CpuFeatureInfo { bit: FEAT_BMI1, name: "bmi1", arch: CpuArch::X86_64, cpuinfo: "bmi1" },
    CpuFeatureInfo { bit: FEAT_BMI2, name: "bmi2", arch: CpuArch::X86_64, cpuinfo: "bmi2" },
    CpuFeatureInfo { bit: FEAT_AVX2, name: "avx2", arch: CpuArch::X86_64, cpuinfo: "avx2" },
    CpuFeatureInfo { bit: FEAT_LSE, name: "lse", arch: CpuArch::AArch64, cpuinfo: "atomics" },
    CpuFeatureInfo { bit: FEAT_CSSC, name: "cssc", arch: CpuArch::AArch64, cpuinfo: "cssc" },
    CpuFeatureInfo { bit: FEAT_ZBA, name: "zba", arch: CpuArch::RiscV64, cpuinfo: "zba" },
    CpuFeatureInfo { bit: FEAT_ZBB, name: "zbb", arch: CpuArch::RiscV64, cpuinfo: "zbb" },
    CpuFeatureInfo { bit: FEAT_ZICOND, name: "zicond", arch: CpuArch::RiscV64, cpuinfo: "zicond" },
    CpuFeatureInfo { bit: FEAT_IBT, name: "ibt", arch: CpuArch::X86_64, cpuinfo: "ibt" },
    CpuFeatureInfo { bit: FEAT_SHSTK, name: "shstk", arch: CpuArch::X86_64, cpuinfo: "user_shstk" },
    CpuFeatureInfo { bit: FEAT_ZICBOP, name: "zicbop", arch: CpuArch::RiscV64, cpuinfo: "zicbop" },
    CpuFeatureInfo { bit: FEAT_V, name: "v", arch: CpuArch::RiscV64, cpuinfo: "v" },
    CpuFeatureInfo { bit: FEAT_THREADS, name: "threads", arch: CpuArch::Wasm32, cpuinfo: "" },
];

struct CpuProfile {
    name: &'static str,
    arch: CpuArch,
    features: u32,
}

/// Exact named CPU profiles matching `crates/hi-mir/src/cpu.rs`.
const CPU_PROFILES: &[CpuProfile] = &[
    CpuProfile { name: "x86-64", arch: CpuArch::X86_64, features: 0 },
    CpuProfile { name: "x86-64-v2", arch: CpuArch::X86_64, features: FEAT_POPCNT },
    CpuProfile {
        name: "x86-64-v3",
        arch: CpuArch::X86_64,
        features: FEAT_POPCNT | FEAT_LZCNT | FEAT_BMI1 | FEAT_BMI2 | FEAT_AVX2,
    },
    CpuProfile { name: "armv8-a", arch: CpuArch::AArch64, features: 0 },
    CpuProfile { name: "armv8.1-a", arch: CpuArch::AArch64, features: FEAT_LSE },
    CpuProfile {
        name: "armv8.9-a",
        arch: CpuArch::AArch64,
        features: FEAT_LSE | FEAT_CSSC,
    },
    CpuProfile { name: "rv64gc", arch: CpuArch::RiscV64, features: 0 },
    CpuProfile {
        name: "rva22u64",
        arch: CpuArch::RiscV64,
        features: FEAT_ZBA | FEAT_ZBB | FEAT_ZICBOP,
    },
    CpuProfile {
        name: "rva23u64",
        arch: CpuArch::RiscV64,
        features: FEAT_ZBA | FEAT_ZBB | FEAT_ZICOND | FEAT_ZICBOP | FEAT_V,
    },
];

fn parse_triple_arch(triple: &str) -> Result<CpuArch> {
    match triple {
        "x86_64-unknown-linux-gnu" | "x86_64-unknown-none-elf" => Ok(CpuArch::X86_64),
        "aarch64-unknown-linux-gnu" | "aarch64-unknown-none-elf" => Ok(CpuArch::AArch64),
        "riscv64-unknown-linux-gnu" | "riscv64-unknown-none-elf" => Ok(CpuArch::RiscV64),
        "bpfel-unknown-none" => Ok(CpuArch::Bpf),
        "wasm32-wasi" | "wasm32-wasi-threads" => Ok(CpuArch::Wasm32),
        "wasm64-wasi" => Ok(CpuArch::Wasm64),
        _ => Err(BuildError::Graph(format!(
            "unsupported target {triple:?} (supported: {})",
            SUPPORTED_TRIPLES.join(", ")
        ))),
    }
}

fn arch_feature_mask(arch: CpuArch) -> u32 {
    let mut mask = 0u32;
    for info in FEATURE_CATALOGUE {
        if info.arch == arch {
            mask |= info.bit;
        }
    }
    mask
}

fn feature_names(mask: u32) -> Vec<String> {
    let mut out = Vec::new();
    for info in FEATURE_CATALOGUE {
        if (mask & info.bit) != 0 {
            out.push(info.name.to_string());
        }
    }
    out
}

fn lookup_cpu_feature(arch: CpuArch, name: &str) -> Result<u32> {
    for info in FEATURE_CATALOGUE {
        if info.arch == arch && info.name == name {
            return Ok(info.bit);
        }
    }
    let known = feature_names(arch_feature_mask(arch)).join(", ");
    Err(BuildError::Graph(format!(
        "unknown {} CPU feature {name:?} (known: {known})",
        arch.as_str()
    )))
}

fn cpuinfo_word_mask(arch: CpuArch, word: &str) -> u32 {
    let mut out = 0u32;
    for info in FEATURE_CATALOGUE {
        if info.arch == arch && !info.cpuinfo.is_empty() && info.cpuinfo == word {
            out |= info.bit;
        }
    }
    out
}

fn parse_proc_cpuinfo(arch: CpuArch, cpuinfo: &str) -> Result<u32> {
    let key = match arch {
        CpuArch::X86_64 => "flags",
        CpuArch::AArch64 => "Features",
        CpuArch::RiscV64 => "isa",
        _ => {
            return Err(BuildError::Graph(format!(
                "target {} has no CPU choice",
                arch.as_str()
            )));
        }
    };

    let mut mask = arch_feature_mask(arch);
    let mut seen = false;
    let mut previous = "";

    for line in cpuinfo.lines() {
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        if lhs.trim() != key {
            continue;
        }
        if seen && rhs == previous {
            continue;
        }
        seen = true;
        previous = rhs;

        let mut cpu = 0u32;
        if arch == CpuArch::RiscV64 {
            let trimmed = rhs.trim().to_ascii_lowercase();
            let (base, ext) = trimmed.split_once('_').unwrap_or((&trimmed, ""));
            if let Some(letters) = base.strip_prefix("rv64") {
                for ch in letters.chars() {
                    if ch == 'v' {
                        cpu |= FEAT_V;
                    }
                }
            }
            for word in ext.split('_') {
                cpu |= cpuinfo_word_mask(arch, word);
            }
        } else {
            for word in rhs.split_whitespace() {
                cpu |= cpuinfo_word_mask(arch, word);
                if (cpu & mask) == mask {
                    break;
                }
            }
        }
        mask &= cpu;
        if mask == 0 {
            break;
        }
    }

    if !seen {
        return Err(BuildError::Graph(format!(
            "/proc/cpuinfo has no {key:?} line for {}",
            arch.as_str()
        )));
    }
    Ok(mask)
}

/// Resolves target triple and CPU specification into `(triple, features, cpu_spec)`
/// matching `crates/hi-mir/src/cpu.rs` and `hi-compiler::options::resolve_target` exactly.
///
/// - Empty `target` defaults to [`host_triple()`].
/// - Invalid/unsupported target triples are rejected.
/// - Fixed-feature targets (`wasm32-wasi`, `wasm32-wasi-threads`, `wasm64-wasi`,
///   `bpfel-unknown-none`) reject any non-empty `cpu` specification.
/// - CPU-selectable targets resolve named profiles (`x86-64`, `x86-64-v2`,
///   `x86-64-v3`, `armv8-a`, `armv8.1-a`, `armv8.9-a`, `rv64gc`, `rva22u64`,
///   `rva23u64`), `"native"` (from `/proc/cpuinfo`, only on the host Linux triple),
///   and comma-separated `+feat`/`-feat` edits into canonical feature names and
///   an explicit reproducible `--target-cpu` string.
pub fn resolve_target(target: &str, cpu: &str) -> Result<(String, Vec<String>, String)> {
    let triple = if target.is_empty() {
        host_triple().to_string()
    } else {
        target.to_string()
    };

    let arch = parse_triple_arch(&triple)?;
    if !arch.has_cpu() {
        if !cpu.is_empty() {
            return Err(BuildError::Graph(format!(
                "--target-cpu does not apply to {triple}: the triple fixes its instruction set"
            )));
        }
        let fixed = if triple == "wasm32-wasi-threads" {
            FEAT_THREADS
        } else {
            0
        };
        return Ok((triple, feature_names(fixed), String::new()));
    }

    let spec = if cpu.is_empty() { "native" } else { cpu };
    let mut parts = spec.split(',');
    let base = parts.next().unwrap_or("");
    let is_host_linux = triple == host_triple();

    let mut mask = if base == "native" {
        if !is_host_linux {
            return Err(BuildError::Graph(format!(
                "target {triple} is not this machine, so it has no native CPU: name it with --target-cpu (for example {})",
                arch.example_cpu()
            )));
        }
        let text = fs::read_to_string("/proc/cpuinfo")
            .map_err(|e| BuildError::Graph(format!("failed to read /proc/cpuinfo: {e}")))?;
        parse_proc_cpuinfo(arch, &text)? & arch_feature_mask(arch)
    } else if let Some(level) = CPU_PROFILES
        .iter()
        .find(|p| p.arch == arch && p.name == base)
    {
        level.features
    } else {
        let valid: Vec<&str> = CPU_PROFILES
            .iter()
            .filter(|p| p.arch == arch)
            .map(|p| p.name)
            .collect();
        return Err(BuildError::Graph(format!(
            "unknown {} CPU {base:?} (want native or one of {})",
            arch.as_str(),
            valid.join(", ")
        )));
    };

    for edit in parts {
        if edit.len() < 2 || (!edit.starts_with('+') && !edit.starts_with('-')) {
            return Err(BuildError::Graph(format!(
                "CPU feature edit {edit:?} must be +feature or -feature"
            )));
        }
        let bit = lookup_cpu_feature(arch, &edit[1..])?;
        if edit.starts_with('+') {
            mask |= bit;
        } else {
            mask &= !bit;
        }
    }

    let features = feature_names(mask);
    let cpu_spec = match arch.baseline() {
        Some(base_name) => {
            let mut s = base_name.to_string();
            for f in &features {
                s.push_str(",+");
                s.push_str(f);
            }
            s
        }
        None => String::new(),
    };

    Ok((triple, features, cpu_spec))
}

#[allow(dead_code)]
fn _assert_ordering_used() -> Ordering {
    Ordering::Equal
}
