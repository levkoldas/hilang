//! REAPI v2 gRPC client (`tonic` + `prost`), bazel-remote HTTP cache client,
//! dual-hash verification (SHA-256 on wire, BLAKE2b-256 locally + `.hilang/action-record.json`),
//! and local/remote command execution helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command as OsCommand, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use hi_hash::Hash;
use prost::Message;
use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt;
use tonic::client::Grpc;
use tonic::transport::{Channel, Endpoint};

use crate::cas::{ActionRecord, OutputFile as CasOutputFile, Sha256Hash};
use crate::error::{BuildError, Result};
use crate::reapi::{
    self, Action, ActionResult, BatchReadBlobsRequest, BatchReadBlobsResponse,
    BatchUpdateBlobsRequest, BatchUpdateBlobsRequestEntry, BatchUpdateBlobsResponse, Command,
    COMPRESSOR_IDENTITY, DIGEST_FUNCTION_SHA256, Digest, Directory, DirectoryNode,
    EnvironmentVariable, ExecuteRequest, ExecuteResponse, FileNode, FindMissingBlobsRequest,
    FindMissingBlobsResponse, GetActionResultRequest, GetCapabilitiesRequest, Operation,
    OutputFile, Platform, PlatformProperty, ProstCodec, ProtoStruct, ReadRequest, ReadResponse,
    ServerCapabilities, SymlinkNode, TYPE_URL_STRUCT, Tree, UpdateActionResultRequest,
    WaitExecutionRequest, WriteRequest, WriteResponse, operation, paths,
};
use crate::sandbox::{
    BindMount, Enforcement, SandboxSpec, TOOL_DIR, check_symlink, clean_slash_path, env_keys,
    is_local_path, prepare_root, start_sandboxed,
};

/// Largest single blob transmitted through REAPI batch RPCs (1 MiB); larger blobs use ByteStream.
pub const BATCH_LIMIT: usize = 1 << 20;

/// Default maximum total payload bytes per REAPI batch RPC (4 MiB), updated from
/// server `CacheCapabilities.max_batch_total_size_bytes` when available.
pub const DEFAULT_MAX_BATCH_BYTES: usize = 4 << 20;

/// Maximum number of `WaitExecution` reconnect retries in [`RemoteClient::execute_raw`].
const MAX_WAIT_EXECUTION_RETRIES: usize = 8;

/// Default timeout for bazel-remote HTTP/HTTPS cache requests.
const DEFAULT_HTTP_CACHE_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum 3xx redirects followed by [`HttpCacheClient`].
const MAX_HTTP_CACHE_REDIRECTS: u32 = 10;

/// Maximum single blob size read from [`HttpCacheClient`] (1 GiB).
const MAX_HTTP_CACHE_BLOB: u64 = 1 << 30;

/// Auxiliary output path carrying the HILANG action record (solvers + BLAKE2b-256 output digests).
pub const RECORD_PATH: &str = ".hilang/action-record.json";

/// Input filename inside a REAPI cache action holding the canonical CBOR action key material.
pub const ACTION_KEY_FILE: &str = "hilang-action.cbor";

static UPLOAD_UUID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Parses and validates a REAPI SHA-256 [`Digest`].
pub fn parse_wire_digest(d: Option<&Digest>) -> Result<(Sha256Hash, i64)> {
    let d = d.ok_or_else(|| BuildError::Remote("missing digest".into()))?;
    let h = Sha256Hash::from_hex(&d.hash)?;
    if d.size_bytes < 0 {
        return Err(BuildError::Remote(format!(
            "digest {:?}: negative size {}",
            d.hash, d.size_bytes
        )));
    }
    Ok((h, d.size_bytes))
}

/// Computes the REAPI SHA-256 [`Digest`] of `data`.
pub fn wire_digest(data: &[u8]) -> Digest {
    Digest {
        hash: Sha256Hash::bytes(data).to_hex(),
        size_bytes: data.len() as i64,
    }
}

/// Collection of blobs keyed by their SHA-256 wire digest.
#[derive(Debug, Clone, Default)]
pub struct WireBlobs {
    pub map: BTreeMap<Sha256Hash, Vec<u8>>,
}

impl WireBlobs {
    pub fn add(&mut self, data: Vec<u8>) -> Digest {
        let h = Sha256Hash::bytes(&data);
        let size_bytes = data.len() as i64;
        self.map.insert(h, data);
        Digest {
            hash: h.to_hex(),
            size_bytes,
        }
    }

    pub fn add_proto<M: Message>(&mut self, msg: &M) -> Digest {
        self.add(msg.encode_to_vec())
    }
}

/// Builds the deterministic REAPI `Action` keying a HILANG action's cache entry
/// purely from its canonical CBOR `key_blob`.
pub fn cache_action(key_blob: &[u8]) -> (Digest, WireBlobs) {
    let mut blobs = WireBlobs::default();
    let key_digest = blobs.add(key_blob.to_vec());
    let root = blobs.add_proto(&Directory {
        files: vec![FileNode {
            name: ACTION_KEY_FILE.to_string(),
            digest: Some(key_digest),
            is_executable: false,
        }],
        directories: Vec::new(),
        symlinks: Vec::new(),
    });
    let cmd = blobs.add_proto(&Command {
        arguments: vec![
            "hilang-action".to_string(),
            ACTION_KEY_FILE.to_string(),
        ],
        ..Command::default()
    });
    let action = blobs.add_proto(&Action {
        command_digest: Some(cmd),
        input_root_digest: Some(root),
        do_not_cache: false,
        platform: None,
    });
    (action, blobs)
}

/// Serialized content of `.hilang/action-record.json` stored alongside outputs
/// in REAPI / bazel-remote caches for dual SHA-256 + BLAKE2b-256 verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ActionMeta {
    solvers: Vec<String>,
    outputs: BTreeMap<String, Hash>,
}

/// Encodes an [`ActionRecord`] + its output blobs into a REAPI [`ActionResult`]
/// plus all blobs to upload (outputs + `.hilang/action-record.json`).
pub fn record_to_action_result(
    rec: &ActionRecord,
    blobs: &BTreeMap<Hash, Vec<u8>>,
) -> Result<(ActionResult, WireBlobs)> {
    let mut meta = ActionMeta {
        solvers: rec.solvers.clone(),
        outputs: BTreeMap::new(),
    };
    let mut upload = WireBlobs::default();
    let mut output_files = Vec::with_capacity(rec.outputs.len() + 1);
    for o in &rec.outputs {
        let data = blobs.get(&o.digest).ok_or_else(|| {
            BuildError::Remote(format!(
                "output {}: blob {} not supplied",
                o.path, o.digest
            ))
        })?;
        meta.outputs.insert(o.path.clone(), o.digest);
        output_files.push(OutputFile {
            path: o.path.clone(),
            digest: Some(upload.add(data.clone())),
            is_executable: o.executable,
            contents: Vec::new(),
        });
    }
    let meta_bytes = serde_json::to_vec(&meta)?;
    output_files.push(OutputFile {
        path: RECORD_PATH.to_string(),
        digest: Some(upload.add(meta_bytes)),
        is_executable: false,
        contents: Vec::new(),
    });
    output_files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok((
        ActionResult {
            output_files,
            ..ActionResult::default()
        },
        upload,
    ))
}

/// Decodes and dual-verifies a REAPI [`ActionResult`] against both SHA-256 (wire)
/// and BLAKE2b-256 (`.hilang/action-record.json`).
async fn action_result_to_record<F, Fut, H>(
    res: &ActionResult,
    fetch: F,
    have_local: H,
) -> Result<(ActionRecord, BTreeMap<Hash, Vec<u8>>)>
where
    F: Fn(BTreeMap<Sha256Hash, i64>) -> Fut,
    Fut: std::future::Future<Output = Result<BTreeMap<Sha256Hash, Vec<u8>>>>,
    H: Fn(Hash) -> Result<bool>,
{
    if res.exit_code != 0 {
        return Err(BuildError::Remote(format!(
            "cached result of a failed action (exit {})",
            res.exit_code
        )));
    }
    if !res.output_directories.is_empty()
        || !res.output_symlinks.is_empty()
        || !res.output_file_symlinks.is_empty()
        || !res.output_directory_symlinks.is_empty()
    {
        return Err(BuildError::Remote(
            "cached result has outputs other than files, which no HILANG action declares".into(),
        ));
    }

    let record_digest = res
        .output_files
        .iter()
        .find(|f| f.path == RECORD_PATH)
        .and_then(|f| f.digest.as_ref())
        .ok_or_else(|| BuildError::Remote(format!("cached result has no {RECORD_PATH}")))?;
    let (rh, rsize) = parse_wire_digest(Some(record_digest))?;

    let mut want_meta = BTreeMap::new();
    want_meta.insert(rh, rsize);
    let got_meta = fetch(want_meta).await?;
    let meta_bytes = got_meta
        .get(&rh)
        .ok_or_else(|| BuildError::Remote(format!("missing record blob {rh}")))?;
    let meta: ActionMeta = serde_json::from_slice(meta_bytes)
        .map_err(|e| BuildError::Remote(format!("cached record {rh}: {e}")))?;

    let mut rec = ActionRecord {
        outputs: Vec::new(),
        solvers: meta.solvers,
    };
    let mut want = BTreeMap::new();
    let mut expect_blake = BTreeMap::new();

    for f in &res.output_files {
        if f.path == RECORD_PATH {
            continue;
        }
        let (w, size) = parse_wire_digest(f.digest.as_ref())
            .map_err(|e| BuildError::Remote(format!("output {}: {e}", f.path)))?;
        let blake = *meta.outputs.get(&f.path).ok_or_else(|| {
            BuildError::Remote(format!(
                "cached record has no digest of output {}",
                f.path
            ))
        })?;
        rec.outputs.push(CasOutputFile {
            path: f.path.clone(),
            digest: blake,
            size,
            executable: f.is_executable,
        });
        if !have_local(blake)? {
            want.insert(w, size);
            expect_blake.insert(w, blake);
        }
    }
    if rec.outputs.len() != meta.outputs.len() {
        return Err(BuildError::Remote(
            "cached record names outputs the result does not hold".into(),
        ));
    }

    let fetched = if want.is_empty() {
        BTreeMap::new()
    } else {
        fetch(want).await?
    };

    let mut local_blobs = BTreeMap::new();
    for (wire_hash, data) in fetched {
        let expected = *expect_blake
            .get(&wire_hash)
            .ok_or_else(|| BuildError::Remote(format!("unexpected fetched blob {wire_hash}")))?;
        if Hash::bytes(&data) != expected {
            return Err(BuildError::Remote(format!(
                "cached output blob {wire_hash} does not match its BLAKE2b-256 digest {expected}"
            )));
        }
        local_blobs.insert(expected, data);
    }

    Ok((rec, local_blobs))
}

/// One process command executed locally or on a REAPI v2 execution server.
#[derive(Debug, Clone, Default)]
pub struct CommandSpec {
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub inputs: BTreeMap<String, Vec<u8>>,
    pub executable: BTreeSet<String>,
    pub symlinks: BTreeMap<String, String>,
    /// Working directory relative to input root; empty means root.
    pub dir: String,
    pub outputs: Vec<String>,
    /// Required tool digests (`tool_name -> BLAKE2b-256`).
    pub tools: BTreeMap<String, Hash>,
}

/// Kind of node left at a declared output path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputNodeKind {
    File,
    Dir,
    Symlink,
}

/// One collected output node (file, directory, or symlink).
#[derive(Debug, Clone)]
pub struct OutputNode {
    pub kind: OutputNodeKind,
    pub data: Vec<u8>,
    pub executable: bool,
    pub target: String,
}

/// Outcome of executing one [`CommandSpec`].
#[derive(Debug, Clone, Default)]
pub struct CommandResult {
    pub exit_code: i32,
    pub outputs: BTreeMap<String, OutputNode>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub enforced: Enforcement,
    pub worker: String,
}

impl CommandResult {
    pub fn check_exit(&self, argv: &[String]) -> Result<()> {
        if self.exit_code == 0 {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&self.stderr).trim().to_string();
        let msg = if !stderr.is_empty() {
            stderr
        } else {
            String::from_utf8_lossy(&self.stdout).trim().to_string()
        };
        Err(BuildError::Sandbox(format!(
            "{}: exit status {}: {msg}",
            argv.join(" "),
            self.exit_code
        )))
    }

    pub fn output_file(&self, p: &str) -> Result<&[u8]> {
        let clean = clean_slash_path(p);
        let node = self.outputs.get(&clean).ok_or_else(|| {
            BuildError::Sandbox(format!("declared output {p} was not produced"))
        })?;
        if node.kind != OutputNodeKind::File {
            return Err(BuildError::Sandbox(format!(
                "declared output {p} is not a regular file"
            )));
        }
        Ok(&node.data)
    }
}

/// Platform property name pinning a tool's BLAKE2b-256 digest in REAPI execution.
pub fn tool_property(name: &str) -> String {
    format!("hilang-tool:{name}")
}

/// Resolves a tool binary on host `PATH` and computes its BLAKE2b-256 digest.
pub fn host_tool_digest(name: &str) -> Result<(PathBuf, Hash)> {
    let path = if name.contains('/') {
        PathBuf::from(name)
    } else {
        find_on_path(name).ok_or_else(|| {
            BuildError::Sandbox(format!("tool {name:?} not found on PATH"))
        })?
    };
    let data = fs::read(&path)?;
    Ok((path, Hash::bytes(&data)))
}

/// Searches `PATH` for an executable file named `name`.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if let Ok(meta) = fs::metadata(&candidate)
            && meta.is_file()
            && (meta.permissions().mode() & 0o111) != 0
        {
            return Some(candidate);
        }
    }
    None
}

/// Local command executor supporting both `"linux"` (6-namespace + seccomp) and
/// `"none"` sandboxes.
#[derive(Debug, Clone)]
pub struct LocalExecutor {
    pub sandbox: String,
    pub hic: Option<PathBuf>,
    pub hic_digest: Option<Hash>,
}

impl LocalExecutor {
    pub fn check_tools(&self, tools: &BTreeMap<String, Hash>) -> Result<()> {
        for (name, want) in tools {
            let have = if name == "hic" {
                self.hic_digest.ok_or_else(|| {
                    BuildError::Sandbox("action requires hic, but no hic binary is configured".into())
                })?
            } else {
                host_tool_digest(name)?.1
            };
            if have != *want {
                return Err(BuildError::Sandbox(format!(
                    "tool {name} here is {have}, the action needs {want}"
                )));
            }
        }
        Ok(())
    }

    pub fn run(&self, cmd: &CommandSpec) -> Result<CommandResult> {
        self.check_tools(&cmd.tools)?;
        if cmd.argv.is_empty() {
            return Err(BuildError::Sandbox("command has no arguments".into()));
        }
        if !cmd.dir.is_empty() && !is_local_path(&cmd.dir) {
            return Err(BuildError::Sandbox(format!(
                "working directory {:?} is not inside the input root",
                cmd.dir
            )));
        }

        let env_vec: Vec<String> = cmd.env.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let mut extra_binds = Vec::new();
        if cmd.tools.contains_key("hic")
            && let Some(hic) = &self.hic
        {
            let real = fs::canonicalize(hic)?;
            extra_binds.push(BindMount {
                host: real.to_string_lossy().into_owned(),
                target: format!("{TOOL_DIR}/hic"),
            });
        }

        let (root, binds) = prepare_root(&cmd.inputs, &cmd.executable, &cmd.symlinks, &extra_binds)?;
        let run_inner = (|| -> Result<CommandResult> {
            let wd = if cmd.dir.is_empty() {
                root.join("work")
            } else {
                root.join("work").join(&cmd.dir)
            };
            fs::create_dir_all(&wd)?;
            for o in &cmd.outputs {
                if !is_local_path(o) {
                    return Err(BuildError::Sandbox(format!(
                        "output {o:?} is not inside the working directory"
                    )));
                }
                if let Some(parent) = wd.join(o).parent() {
                    fs::create_dir_all(parent)?;
                }
            }

            let (child, enforced) = if self.sandbox == "none" {
                let argv0 = if cmd.argv[0] == "hic" {
                    self.hic
                        .as_ref()
                        .ok_or_else(|| BuildError::Sandbox("hic path not set".into()))?
                        .clone()
                } else if cmd.argv[0].contains('/') && !Path::new(&cmd.argv[0]).is_absolute() {
                    wd.join(&cmd.argv[0])
                } else {
                    PathBuf::from(&cmd.argv[0])
                };
                let mut c = OsCommand::new(&argv0);
                c.args(&cmd.argv[1..])
                    .current_dir(&wd)
                    .env_clear()
                    .envs(&cmd.env)
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                let child = c.spawn().map_err(|e| {
                    BuildError::Sandbox(format!("spawn {}: {e}", argv0.display()))
                })?;
                let enforced = Enforcement {
                    kind: "none".to_string(),
                    env: env_keys(&env_vec),
                    ..Enforcement::default()
                };
                (child, enforced)
            } else {
                let spec = SandboxSpec {
                    root: root.to_string_lossy().into_owned(),
                    binds,
                    argv: cmd.argv.clone(),
                    env: env_vec.clone(),
                    dir: cmd.dir.clone(),
                };
                start_sandboxed(&spec, Stdio::null(), Stdio::piped(), Stdio::piped())?
            };

            let out = child.wait_with_output()?;
            let exit_code = match out.status.code() {
                Some(code) => code,
                None => out.status.signal().map_or(1, |sig| 128 + sig),
            };
            let mut res = CommandResult {
                exit_code,
                outputs: BTreeMap::new(),
                stdout: out.stdout,
                stderr: out.stderr,
                enforced,
                worker: "local".to_string(),
            };
            if exit_code == 0 {
                res.outputs = collect_outputs(&wd, &cmd.outputs)?;
            }
            Ok(res)
        })();

        let _ = fs::remove_dir_all(&root);
        run_inner
    }
}

/// Recursively collects declared output paths (files, symlinks, directories) under `dir`.
pub fn collect_outputs(dir: &Path, declared: &[String]) -> Result<BTreeMap<String, OutputNode>> {
    let mut out = BTreeMap::new();
    fn add(base: &Path, rel: &str, out: &mut BTreeMap<String, OutputNode>) -> Result<()> {
        let full = base.join(rel);
        let meta = fs::symlink_metadata(&full)?;
        let ft = meta.file_type();
        if ft.is_file() {
            let data = fs::read(&full)?;
            let executable = (meta.permissions().mode() & 0o111) != 0;
            out.insert(
                rel.to_string(),
                OutputNode {
                    kind: OutputNodeKind::File,
                    data,
                    executable,
                    target: String::new(),
                },
            );
        } else if ft.is_symlink() {
            let target = fs::read_link(&full)?.to_string_lossy().into_owned();
            out.insert(
                rel.to_string(),
                OutputNode {
                    kind: OutputNodeKind::Symlink,
                    data: Vec::new(),
                    executable: false,
                    target,
                },
            );
        } else if ft.is_dir() {
            out.insert(
                rel.to_string(),
                OutputNode {
                    kind: OutputNodeKind::Dir,
                    data: Vec::new(),
                    executable: false,
                    target: String::new(),
                },
            );
            let mut entries: Vec<fs::DirEntry> = fs::read_dir(&full)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                let child_rel = format!("{rel}/{}", entry.file_name().to_string_lossy());
                add(base, &child_rel, out)?;
            }
        } else {
            return Err(BuildError::Sandbox(format!(
                "output {rel} is not a regular file, directory or symlink"
            )));
        }
        Ok(())
    }

    for o in declared {
        let rel = clean_slash_path(o);
        if fs::symlink_metadata(dir.join(&rel)).is_err() {
            continue;
        }
        add(dir, &rel, &mut out)?;
    }
    Ok(out)
}

/// Encodes an input root into REAPI `Directory` messages, storing every file and
/// directory blob into `blobs` and returning the root `Digest`.
pub fn encode_input_tree(
    inputs: &BTreeMap<String, Vec<u8>>,
    executable: &BTreeSet<String>,
    symlinks: &BTreeMap<String, String>,
    blobs: &mut WireBlobs,
) -> Result<Digest> {
    #[derive(Default)]
    struct DirNode {
        files: BTreeMap<String, FileNode>,
        symlinks: BTreeMap<String, SymlinkNode>,
        dirs: BTreeMap<String, DirNode>,
    }

    let mut root = DirNode::default();
    let insert_parent = |name: &str| -> Result<(Vec<String>, String)> {
        if !is_local_path(name) {
            return Err(BuildError::Remote(format!(
                "input {name:?} is not inside the input root"
            )));
        }
        let cleaned = clean_slash_path(name);
        let parts: Vec<String> = cleaned.split('/').map(ToString::to_string).collect();
        let base = parts
            .last()
            .cloned()
            .ok_or_else(|| BuildError::Remote(format!("empty input path {name:?}")))?;
        Ok((parts[..parts.len() - 1].to_vec(), base))
    };

    for (name, data) in inputs {
        let (parents, base) = insert_parent(name)?;
        let mut cur = &mut root;
        for p in parents {
            cur = cur.dirs.entry(p).or_default();
        }
        let digest = blobs.add(data.clone());
        cur.files.insert(
            base.clone(),
            FileNode {
                name: base,
                digest: Some(digest),
                is_executable: executable.contains(name),
            },
        );
    }

    for (name, target) in symlinks {
        let (parents, base) = insert_parent(name)?;
        let mut cur = &mut root;
        for p in parents {
            cur = cur.dirs.entry(p).or_default();
        }
        cur.symlinks.insert(
            base.clone(),
            SymlinkNode {
                name: base,
                target: target.clone(),
            },
        );
    }

    fn encode_dir(d: &DirNode, blobs: &mut WireBlobs) -> Digest {
        let files: Vec<FileNode> = d.files.values().cloned().collect();
        let directories: Vec<DirectoryNode> = d
            .dirs
            .iter()
            .map(|(name, child)| DirectoryNode {
                name: name.clone(),
                digest: Some(encode_dir(child, blobs)),
            })
            .collect();
        let symlinks: Vec<SymlinkNode> = d.symlinks.values().cloned().collect();
        blobs.add_proto(&Directory {
            files,
            directories,
            symlinks,
        })
    }

    Ok(encode_dir(&root, blobs))
}

/// REAPI v2 gRPC client over `tonic` (`Capabilities`, `CAS`, `ByteStream`,
/// `ActionCache`, `Execution`).
#[derive(Debug, Clone)]
pub struct RemoteClient {
    endpoint: String,
    instance: String,
    channel: Channel,
    max_batch_bytes: Arc<AtomicUsize>,
}

impl RemoteClient {
    /// Connects to a REAPI v2 endpoint `"grpc://host:port[/instance]"`.
    pub async fn connect(endpoint: &str) -> Result<Self> {
        let rest = endpoint.strip_prefix("grpc://").ok_or_else(|| {
            BuildError::Remote(format!(
                "remote {endpoint:?}: want grpc://host:port[/instance]"
            ))
        })?;
        let (authority, instance) = match rest.split_once('/') {
            Some((a, i)) => (a, i.to_string()),
            None => (rest, String::new()),
        };
        let uri = format!("http://{authority}");
        let channel = Endpoint::from_shared(uri)
            .map_err(|e| BuildError::Remote(format!("remote {endpoint}: {e}")))?
            .connect()
            .await
            .map_err(|e| BuildError::Remote(format!("remote {endpoint}: {e}")))?;
        Ok(Self {
            endpoint: endpoint.to_string(),
            instance,
            channel,
            max_batch_bytes: Arc::new(AtomicUsize::new(DEFAULT_MAX_BATCH_BYTES)),
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn instance(&self) -> &str {
        &self.instance
    }

    /// Returns the effective `max_batch_total_size_bytes` limit used to chunk
    /// `BatchUpdateBlobs` and `BatchReadBlobs` requests.
    pub fn max_batch_bytes(&self) -> usize {
        self.max_batch_bytes.load(Ordering::Relaxed)
    }

    /// Overrides the maximum total payload bytes per `BatchUpdateBlobs` / `BatchReadBlobs` RPC.
    pub fn set_max_batch_bytes(&self, limit: usize) {
        self.max_batch_bytes.store(limit.max(1), Ordering::Relaxed);
    }

    fn grpc(&self) -> Grpc<Channel> {
        Grpc::new(self.channel.clone())
            .max_decoding_message_size(16 << 20)
            .max_encoding_message_size(16 << 20)
    }

    fn resource_prefix(&self) -> String {
        if self.instance.is_empty() {
            String::new()
        } else {
            format!("{}/", self.instance)
        }
    }

    /// Queries server capabilities via `Capabilities.GetCapabilities`.
    pub async fn get_capabilities(&self) -> Result<ServerCapabilities> {
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("remote {} ready: {e}", self.endpoint)))?;
        let req = tonic::Request::new(GetCapabilitiesRequest {
            instance_name: self.instance.clone(),
        });
        let path = http::uri::PathAndQuery::from_static(paths::GET_CAPABILITIES);
        let resp = grpc
            .unary(
                req,
                path,
                ProstCodec::<GetCapabilitiesRequest, ServerCapabilities>::default(),
            )
            .await
            .map_err(|e| {
                BuildError::Remote(format!("remote {} capabilities: {e}", self.endpoint))
            })?;
        Ok(resp.into_inner())
    }

    /// Verifies that the server supports SHA-256 CAS and (if `execution`) execution,
    /// and adopts `max_batch_total_size_bytes` from server capabilities when specified.
    pub async fn check_capabilities(&self, execution: bool) -> Result<()> {
        let caps = self.get_capabilities().await?;
        let cache_caps = caps.cache_capabilities.as_ref();
        let has_sha256 =
            cache_caps.is_some_and(|c| c.digest_functions.contains(&DIGEST_FUNCTION_SHA256));
        if !has_sha256 {
            return Err(BuildError::Remote(format!(
                "remote {} does not address blobs by SHA-256",
                self.endpoint
            )));
        }
        if let Some(c) = cache_caps
            && c.max_batch_total_size_bytes > 0
        {
            self.max_batch_bytes
                .store(c.max_batch_total_size_bytes as usize, Ordering::Relaxed);
        }
        if execution {
            let ex = caps.execution_capabilities.as_ref().ok_or_else(|| {
                BuildError::Remote(format!("remote {} does not execute actions", self.endpoint))
            })?;
            if !ex.exec_enabled {
                return Err(BuildError::Remote(format!(
                    "remote {} does not execute actions",
                    self.endpoint
                )));
            }
            if ex.digest_function != DIGEST_FUNCTION_SHA256
                && !ex.digest_functions.contains(&DIGEST_FUNCTION_SHA256)
            {
                return Err(BuildError::Remote(format!(
                    "remote {} does not execute SHA-256 actions",
                    self.endpoint
                )));
            }
        }
        Ok(())
    }

    /// Uploads every blob missing from the remote CAS (batch <= 1 MiB, ByteStream > 1 MiB).
    pub async fn upload(&self, blobs: &WireBlobs) -> Result<()> {
        if blobs.map.is_empty() {
            return Ok(());
        }
        let digests: Vec<Digest> = blobs
            .map
            .iter()
            .map(|(h, data)| Digest {
                hash: h.to_hex(),
                size_bytes: data.len() as i64,
            })
            .collect();

        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("FindMissingBlobs ready: {e}")))?;
        let find_req = FindMissingBlobsRequest {
            instance_name: self.instance.clone(),
            blob_digests: digests,
            digest_function: DIGEST_FUNCTION_SHA256,
        };
        let missing = grpc
            .unary(
                tonic::Request::new(find_req),
                http::uri::PathAndQuery::from_static(paths::FIND_MISSING_BLOBS),
                ProstCodec::<FindMissingBlobsRequest, FindMissingBlobsResponse>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("FindMissingBlobs: {e}")))?
            .into_inner();

        let max_batch = self.max_batch_bytes();
        let single_limit = BATCH_LIMIT.min(max_batch);
        let mut batch_entries = Vec::new();
        for d in missing.missing_blob_digests {
            let (h, _) = parse_wire_digest(Some(&d))?;
            let data = blobs.map.get(&h).ok_or_else(|| {
                BuildError::Remote(format!(
                    "remote reports {} missing, which was not offered",
                    d.hash
                ))
            })?;
            if data.len() > single_limit {
                self.bytestream_write(h, data).await?;
            } else {
                batch_entries.push(BatchUpdateBlobsRequestEntry {
                    digest: Some(d),
                    data: data.clone(),
                    compressor: COMPRESSOR_IDENTITY,
                });
            }
        }

        let mut chunk = Vec::new();
        let mut chunk_bytes = 0usize;
        for entry in batch_entries {
            let entry_len = entry.data.len();
            if !chunk.is_empty() && chunk_bytes.saturating_add(entry_len) > max_batch {
                self.send_batch_update(std::mem::take(&mut chunk)).await?;
                chunk_bytes = 0;
            }
            chunk_bytes = chunk_bytes.saturating_add(entry_len);
            chunk.push(entry);
        }
        if !chunk.is_empty() {
            self.send_batch_update(chunk).await?;
        }
        Ok(())
    }

    async fn send_batch_update(&self, requests: Vec<BatchUpdateBlobsRequestEntry>) -> Result<()> {
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("BatchUpdateBlobs ready: {e}")))?;
        let resp = grpc
            .unary(
                tonic::Request::new(BatchUpdateBlobsRequest {
                    instance_name: self.instance.clone(),
                    requests,
                    digest_function: DIGEST_FUNCTION_SHA256,
                }),
                http::uri::PathAndQuery::from_static(paths::BATCH_UPDATE_BLOBS),
                ProstCodec::<BatchUpdateBlobsRequest, BatchUpdateBlobsResponse>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("BatchUpdateBlobs: {e}")))?
            .into_inner();
        for entry in resp.responses {
            if let Some(st) = entry.status
                && st.code != 0
            {
                let hash = entry.digest.map(|d| d.hash).unwrap_or_default();
                return Err(BuildError::Remote(format!(
                    "remote upload {hash}: {}",
                    st.message
                )));
            }
        }
        Ok(())
    }

    async fn bytestream_write(&self, h: Sha256Hash, data: &[u8]) -> Result<()> {
        let seq = UPLOAD_UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
        let uuid = format!(
            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
            std::process::id(),
            (seq >> 16) as u16,
            (seq & 0x0fff) as u16,
            ((seq ^ 0x5a5a) & 0x0fff) as u16,
            seq.wrapping_mul(0x9e37_79b9) & 0xffff_ffff_ffff
        );
        let resource_name = format!(
            "{}uploads/{uuid}/blobs/{}/{}",
            self.resource_prefix(),
            h.to_hex(),
            data.len()
        );

        let mut chunks = Vec::new();
        let mut off = 0usize;
        loop {
            let end = (off + BATCH_LIMIT).min(data.len());
            chunks.push(WriteRequest {
                resource_name: if off == 0 {
                    resource_name.clone()
                } else {
                    String::new()
                },
                write_offset: off as i64,
                finish_write: end == data.len(),
                data: data[off..end].to_vec(),
            });
            off = end;
            if off == data.len() {
                break;
            }
        }

        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("ByteStream.Write ready: {e}")))?;
        let stream = tokio_stream::iter(chunks);
        let resp = grpc
            .client_streaming(
                tonic::Request::new(stream),
                http::uri::PathAndQuery::from_static(paths::BYTESTREAM_WRITE),
                ProstCodec::<WriteRequest, WriteResponse>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("ByteStream.Write {h}: {e}")))?
            .into_inner();
        if resp.committed_size != data.len() as i64 {
            return Err(BuildError::Remote(format!(
                "remote committed {} of {} bytes of {h}",
                resp.committed_size,
                data.len()
            )));
        }
        Ok(())
    }

    async fn bytestream_read(&self, h: Sha256Hash, size: i64) -> Result<Vec<u8>> {
        let resource_name = format!("{}blobs/{}/{}", self.resource_prefix(), h.to_hex(), size);
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("ByteStream.Read ready: {e}")))?;
        let mut stream = grpc
            .server_streaming(
                tonic::Request::new(ReadRequest {
                    resource_name,
                    read_offset: 0,
                    read_limit: 0,
                }),
                http::uri::PathAndQuery::from_static(paths::BYTESTREAM_READ),
                ProstCodec::<ReadRequest, ReadResponse>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("ByteStream.Read {h}: {e}")))?
            .into_inner();

        let mut data = Vec::with_capacity(size.max(0) as usize);
        while let Some(chunk) = stream
            .message()
            .await
            .map_err(|e| BuildError::Remote(format!("ByteStream.Read {h}: {e}")))?
        {
            data.extend_from_slice(&chunk.data);
        }
        Ok(data)
    }

    /// Downloads blobs by SHA-256 wire digest, chunking `BatchReadBlobs` requests
    /// to respect `max_batch_total_size_bytes` and verifying every blob's digest and size.
    pub async fn fetch(
        &self,
        want: BTreeMap<Sha256Hash, i64>,
    ) -> Result<BTreeMap<Sha256Hash, Vec<u8>>> {
        let mut out = BTreeMap::new();
        let max_batch = self.max_batch_bytes();
        let single_limit = BATCH_LIMIT.min(max_batch);
        let mut batch_digests = Vec::new();
        for (&h, &size) in &want {
            if size < 0 {
                return Err(BuildError::Remote(format!(
                    "remote read {h}: negative size {size}"
                )));
            }
            if (size as usize) > single_limit {
                let data = self.bytestream_read(h, size).await?;
                out.insert(h, data);
            } else {
                batch_digests.push(Digest {
                    hash: h.to_hex(),
                    size_bytes: size,
                });
            }
        }

        let mut chunk = Vec::new();
        let mut chunk_bytes = 0usize;
        for d in batch_digests {
            let sz = d.size_bytes as usize;
            if !chunk.is_empty() && chunk_bytes.saturating_add(sz) > max_batch {
                self.send_batch_read(std::mem::take(&mut chunk), &mut out)
                    .await?;
                chunk_bytes = 0;
            }
            chunk_bytes = chunk_bytes.saturating_add(sz);
            chunk.push(d);
        }
        if !chunk.is_empty() {
            self.send_batch_read(chunk, &mut out).await?;
        }

        for (h, size) in want {
            let data = out
                .get(&h)
                .ok_or_else(|| BuildError::Remote(format!("remote did not return blob {h}")))?;
            if Sha256Hash::bytes(data) != h || data.len() as i64 != size {
                return Err(BuildError::Remote(format!(
                    "remote blob {h} does not match its SHA-256 digest"
                )));
            }
        }
        Ok(out)
    }

    async fn send_batch_read(
        &self,
        digests: Vec<Digest>,
        out: &mut BTreeMap<Sha256Hash, Vec<u8>>,
    ) -> Result<()> {
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("BatchReadBlobs ready: {e}")))?;
        let resp = grpc
            .unary(
                tonic::Request::new(BatchReadBlobsRequest {
                    instance_name: self.instance.clone(),
                    digests,
                    digest_function: DIGEST_FUNCTION_SHA256,
                }),
                http::uri::PathAndQuery::from_static(paths::BATCH_READ_BLOBS),
                ProstCodec::<BatchReadBlobsRequest, BatchReadBlobsResponse>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("BatchReadBlobs: {e}")))?
            .into_inner();
        for entry in resp.responses {
            if let Some(st) = entry.status
                && st.code != 0
            {
                let hash = entry.digest.map(|d| d.hash).unwrap_or_default();
                return Err(BuildError::Remote(format!(
                    "remote read {hash}: {}",
                    st.message
                )));
            }
            let (h, _) = parse_wire_digest(entry.digest.as_ref())?;
            out.insert(h, entry.data);
        }
        Ok(())
    }

    /// Looks up a cached HILANG action in the remote ActionCache and fetches missing
    /// outputs with dual SHA-256 + BLAKE2b-256 verification.
    pub async fn get_action<H>(
        &self,
        key: Hash,
        key_blob: &[u8],
        have_local: H,
    ) -> Result<Option<(ActionRecord, BTreeMap<Hash, Vec<u8>>)>>
    where
        H: Fn(Hash) -> Result<bool>,
    {
        let (action_digest, _) = cache_action(key_blob);
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("GetActionResult ready: {e}")))?;
        let resp = grpc
            .unary(
                tonic::Request::new(GetActionResultRequest {
                    instance_name: self.instance.clone(),
                    action_digest: Some(action_digest),
                    digest_function: DIGEST_FUNCTION_SHA256,
                }),
                http::uri::PathAndQuery::from_static(paths::GET_ACTION_RESULT),
                ProstCodec::<GetActionResultRequest, ActionResult>::default(),
            )
            .await;
        let action_result = match resp {
            Ok(r) => r.into_inner(),
            Err(status) if status.code() == tonic::Code::NotFound => return Ok(None),
            Err(status) => {
                return Err(BuildError::Remote(format!(
                    "remote action cache: {status}"
                )));
            }
        };
        let (rec, blobs) =
            action_result_to_record(&action_result, |w| self.fetch(w), have_local)
                .await
                .map_err(|e| BuildError::Remote(format!("remote {key}: {e}")))?;
        Ok(Some((rec, blobs)))
    }

    /// Uploads action key material, output blobs, and `.hilang/action-record.json`,
    /// then updates the remote ActionCache.
    pub async fn put_action(
        &self,
        key: Hash,
        key_blob: &[u8],
        rec: &ActionRecord,
        blobs: &BTreeMap<Hash, Vec<u8>>,
    ) -> Result<()> {
        let (result, mut upload) = record_to_action_result(rec, blobs)?;
        let (action_digest, action_blobs) = cache_action(key_blob);
        upload.map.extend(action_blobs.map);
        self.upload(&upload).await?;

        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("UpdateActionResult ready: {e}")))?;
        grpc.unary(
            tonic::Request::new(UpdateActionResultRequest {
                instance_name: self.instance.clone(),
                action_digest: Some(action_digest),
                action_result: Some(result),
                digest_function: DIGEST_FUNCTION_SHA256,
            }),
            http::uri::PathAndQuery::from_static(paths::UPDATE_ACTION_RESULT),
            ProstCodec::<UpdateActionResultRequest, ActionResult>::default(),
        )
        .await
        .map_err(|e| BuildError::Remote(format!("remote action cache update {key}: {e}")))?;
        Ok(())
    }

    /// Executes an [`Action`] via `Execution.Execute`, resuming via `WaitExecution`
    /// (bounded to 8 retries) if the stream disconnects after naming an operation.
    pub async fn execute_raw(&self, req: ExecuteRequest) -> Result<Operation> {
        let mut grpc = self.grpc();
        grpc.ready()
            .await
            .map_err(|e| BuildError::Remote(format!("Execute ready: {e}")))?;
        let mut stream = grpc
            .server_streaming(
                tonic::Request::new(req),
                http::uri::PathAndQuery::from_static(paths::EXECUTE),
                ProstCodec::<ExecuteRequest, Operation>::default(),
            )
            .await
            .map_err(|e| BuildError::Remote(format!("remote Execute on {}: {e}", self.endpoint)))?
            .into_inner();

        let mut op_name = String::new();
        let mut wait_retries = 0usize;
        loop {
            match stream.next().await {
                Some(Ok(op)) => {
                    if op.done {
                        return Ok(op);
                    }
                    if !op.name.is_empty() {
                        op_name = op.name;
                    }
                }
                Some(Err(status))
                    if !op_name.is_empty() && status.code() == tonic::Code::Unavailable =>
                {
                    wait_retries += 1;
                    if wait_retries > MAX_WAIT_EXECUTION_RETRIES {
                        return Err(BuildError::Remote(format!(
                            "remote WaitExecution on {} for {op_name}: exceeded {MAX_WAIT_EXECUTION_RETRIES} retries without completion",
                            self.endpoint
                        )));
                    }
                    let mut grpc = self.grpc();
                    grpc.ready()
                        .await
                        .map_err(|e| BuildError::Remote(format!("WaitExecution ready: {e}")))?;
                    stream = grpc
                        .server_streaming(
                            tonic::Request::new(WaitExecutionRequest {
                                name: op_name.clone(),
                            }),
                            http::uri::PathAndQuery::from_static(paths::WAIT_EXECUTION),
                            ProstCodec::<WaitExecutionRequest, Operation>::default(),
                        )
                        .await
                        .map_err(|e| {
                            BuildError::Remote(format!(
                                "remote WaitExecution on {}: {e}",
                                self.endpoint
                            ))
                        })?
                        .into_inner();
                }
                Some(Err(status)) => {
                    return Err(BuildError::Remote(format!(
                        "remote Execute on {}: {status}",
                        self.endpoint
                    )));
                }
                None => {
                    if op_name.is_empty() {
                        return Err(BuildError::Remote(format!(
                            "remote Execute on {}: stream ended without result",
                            self.endpoint
                        )));
                    }
                    wait_retries += 1;
                    if wait_retries > MAX_WAIT_EXECUTION_RETRIES {
                        return Err(BuildError::Remote(format!(
                            "remote WaitExecution on {} for {op_name}: exceeded {MAX_WAIT_EXECUTION_RETRIES} retries without completion",
                            self.endpoint
                        )));
                    }
                    let mut grpc = self.grpc();
                    grpc.ready()
                        .await
                        .map_err(|e| BuildError::Remote(format!("WaitExecution ready: {e}")))?;
                    stream = grpc
                        .server_streaming(
                            tonic::Request::new(WaitExecutionRequest {
                                name: op_name.clone(),
                            }),
                            http::uri::PathAndQuery::from_static(paths::WAIT_EXECUTION),
                            ProstCodec::<WaitExecutionRequest, Operation>::default(),
                        )
                        .await
                        .map_err(|e| {
                            BuildError::Remote(format!(
                                "remote WaitExecution on {}: {e}",
                                self.endpoint
                            ))
                        })?
                        .into_inner();
                }
            }
        }
    }

    /// Uploads a [`CommandSpec`], runs it on the remote execution server, and
    /// fetches its outputs and stdout/stderr.
    pub async fn execute_command(&self, cmd: &CommandSpec) -> Result<CommandResult> {
        let mut blobs = WireBlobs::default();
        let root_digest =
            encode_input_tree(&cmd.inputs, &cmd.executable, &cmd.symlinks, &mut blobs)?;
        let mut props = vec![PlatformProperty {
            name: "OSFamily".to_string(),
            value: "linux".to_string(),
        }];
        for (name, digest) in &cmd.tools {
            props.push(PlatformProperty {
                name: tool_property(name),
                value: digest.to_hex(),
            });
        }
        props.sort_by(|a, b| a.name.cmp(&b.name));
        let platform = Platform { properties: props };

        let mut output_paths = cmd.outputs.clone();
        output_paths.sort();
        let environment_variables: Vec<EnvironmentVariable> = cmd
            .env
            .iter()
            .map(|(k, v)| EnvironmentVariable {
                name: k.clone(),
                value: v.clone(),
            })
            .collect();

        let command_digest = blobs.add_proto(&Command {
            arguments: cmd.argv.clone(),
            environment_variables,
            output_paths,
            platform: Some(platform.clone()),
            working_directory: cmd.dir.clone(),
            ..Command::default()
        });
        let action_digest = blobs.add_proto(&Action {
            command_digest: Some(command_digest),
            input_root_digest: Some(root_digest),
            do_not_cache: false,
            platform: Some(platform),
        });
        self.upload(&blobs).await?;

        let op = self
            .execute_raw(ExecuteRequest {
                instance_name: self.instance.clone(),
                skip_cache_lookup: false,
                action_digest: Some(action_digest),
                digest_function: DIGEST_FUNCTION_SHA256,
            })
            .await?;

        let any = match op.result {
            Some(operation::Result::Error(st)) => {
                return Err(BuildError::Remote(format!(
                    "remote execution on {}: {}",
                    self.endpoint,
                    st.into_tonic()
                )));
            }
            Some(operation::Result::Response(any)) => any,
            None => {
                return Err(BuildError::Remote(format!(
                    "remote execution on {} returned empty operation",
                    self.endpoint
                )));
            }
        };
        let exec_resp: ExecuteResponse = any.unpack().map_err(|e| {
            BuildError::Remote(format!(
                "remote execution on {}: decode ExecuteResponse: {e}",
                self.endpoint
            ))
        })?;
        if let Some(st) = exec_resp.status
            && st.code != 0
        {
            return Err(BuildError::Remote(format!(
                "remote execution on {}: {}",
                self.endpoint,
                st.into_tonic()
            )));
        }
        let ar = exec_resp.result.ok_or_else(|| {
            BuildError::Remote(format!(
                "remote execution on {} returned no result",
                self.endpoint
            ))
        })?;

        let mut want = BTreeMap::new();
        let mut files_map = BTreeMap::new();
        for f in &ar.output_files {
            let (h, sz) = parse_wire_digest(f.digest.as_ref())?;
            want.insert(h, sz);
            files_map.insert(f.path.clone(), h);
        }
        let mut dir_trees = Vec::new();
        for od in &ar.output_directories {
            if let Some(td) = &od.tree_digest {
                let (h, sz) = parse_wire_digest(Some(td))?;
                want.insert(h, sz);
                dir_trees.push((od.path.clone(), true, h));
            } else if let Some(rd) = &od.root_directory_digest {
                let (h, sz) = parse_wire_digest(Some(rd))?;
                want.insert(h, sz);
                dir_trees.push((od.path.clone(), false, h));
            }
        }
        let stdout_h = if let Some(d) = &ar.stdout_digest {
            let (h, sz) = parse_wire_digest(Some(d))?;
            want.insert(h, sz);
            Some(h)
        } else {
            None
        };
        let stderr_h = if let Some(d) = &ar.stderr_digest {
            let (h, sz) = parse_wire_digest(Some(d))?;
            want.insert(h, sz);
            Some(h)
        } else {
            None
        };

        let fetched = if want.is_empty() {
            BTreeMap::new()
        } else {
            self.fetch(want).await?
        };

        let mut res = CommandResult {
            exit_code: ar.exit_code,
            outputs: BTreeMap::new(),
            stdout: stdout_h
                .and_then(|h| fetched.get(&h).cloned())
                .unwrap_or_else(|| ar.stdout_raw.clone()),
            stderr: stderr_h
                .and_then(|h| fetched.get(&h).cloned())
                .unwrap_or_else(|| ar.stderr_raw.clone()),
            enforced: Enforcement::default(),
            worker: self.endpoint.clone(),
        };

        if let Some(meta) = ar.execution_metadata {
            if !meta.worker.is_empty() {
                res.worker = meta.worker;
            }
            for aux in meta.auxiliary_metadata {
                if aux.type_url == TYPE_URL_STRUCT
                    && let Ok(s) = aux.unpack::<ProtoStruct>()
                    && let Ok(enforced) = serde_json::from_value::<Enforcement>(s.to_json())
                {
                    res.enforced = enforced;
                }
            }
        }

        if res.exit_code == 0 {
            for f in &ar.output_files {
                let h = files_map[&f.path];
                res.outputs.insert(
                    clean_slash_path(&f.path),
                    OutputNode {
                        kind: OutputNodeKind::File,
                        data: fetched[&h].clone(),
                        executable: f.is_executable,
                        target: String::new(),
                    },
                );
            }

            for sym in ar
                .output_symlinks
                .iter()
                .chain(&ar.output_file_symlinks)
                .chain(&ar.output_directory_symlinks)
            {
                let p = clean_slash_path(&sym.path);
                check_symlink(&p, &sym.target)?;
                res.outputs.insert(
                    p,
                    OutputNode {
                        kind: OutputNodeKind::Symlink,
                        data: Vec::new(),
                        executable: false,
                        target: sym.target.clone(),
                    },
                );
            }

            // Decode every OutputDirectory (Tree or root Directory) and fetch all its file blobs.
            let mut dir_file_wants: BTreeMap<Sha256Hash, i64> = BTreeMap::new();
            let mut pending_files: Vec<(String, Sha256Hash, bool)> = Vec::new();
            for (raw_path, is_tree, digest_hash) in dir_trees {
                let base_path = clean_slash_path(&raw_path);
                res.outputs.insert(
                    base_path.clone(),
                    OutputNode {
                        kind: OutputNodeKind::Dir,
                        data: Vec::new(),
                        executable: false,
                        target: String::new(),
                    },
                );
                let raw_blob = &fetched[&digest_hash];
                let (root_dir, mut children_by_hash) = if is_tree {
                    let tree = Tree::decode(raw_blob.as_slice()).map_err(|e| {
                        BuildError::Remote(format!("decode output tree {base_path}: {e}"))
                    })?;
                    let mut map = BTreeMap::new();
                    for child in tree.children {
                        let ch = Sha256Hash::bytes(&child.encode_to_vec());
                        map.insert(ch, child);
                    }
                    let root = tree.root.unwrap_or_default();
                    (root, map)
                } else {
                    let root = Directory::decode(raw_blob.as_slice()).map_err(|e| {
                        BuildError::Remote(format!("decode output directory {base_path}: {e}"))
                    })?;
                    (root, BTreeMap::new())
                };

                let mut queue: Vec<(String, Directory)> = vec![(base_path, root_dir)];
                while let Some((prefix, dir)) = queue.pop() {
                    for f in dir.files {
                        if !is_local_path(&f.name) || f.name.contains('/') {
                            return Err(BuildError::Remote(format!(
                                "invalid output file name {:?}",
                                f.name
                            )));
                        }
                        let full = format!("{prefix}/{}", f.name);
                        let (h, sz) = parse_wire_digest(f.digest.as_ref())?;
                        dir_file_wants.insert(h, sz);
                        pending_files.push((full, h, f.is_executable));
                    }
                    for l in dir.symlinks {
                        if !is_local_path(&l.name) || l.name.contains('/') {
                            return Err(BuildError::Remote(format!(
                                "invalid output symlink name {:?}",
                                l.name
                            )));
                        }
                        let full = format!("{prefix}/{}", l.name);
                        check_symlink(&full, &l.target)?;
                        res.outputs.insert(
                            full,
                            OutputNode {
                                kind: OutputNodeKind::Symlink,
                                data: Vec::new(),
                                executable: false,
                                target: l.target,
                            },
                        );
                    }
                    for sub in dir.directories {
                        if !is_local_path(&sub.name) || sub.name.contains('/') {
                            return Err(BuildError::Remote(format!(
                                "invalid output directory name {:?}",
                                sub.name
                            )));
                        }
                        let full = format!("{prefix}/{}", sub.name);
                        res.outputs.insert(
                            full.clone(),
                            OutputNode {
                                kind: OutputNodeKind::Dir,
                                data: Vec::new(),
                                executable: false,
                                target: String::new(),
                            },
                        );
                        let (sub_h, sub_sz) = parse_wire_digest(sub.digest.as_ref())?;
                        let sub_dir = if let Some(d) = children_by_hash.remove(&sub_h) {
                            d
                        } else {
                            let fetched_sub =
                                self.fetch(BTreeMap::from([(sub_h, sub_sz)])).await?;
                            Directory::decode(fetched_sub[&sub_h].as_slice()).map_err(|e| {
                                BuildError::Remote(format!(
                                    "decode output subdirectory {full}: {e}"
                                ))
                            })?
                        };
                        queue.push((full, sub_dir));
                    }
                }
            }
            if !dir_file_wants.is_empty() {
                let dir_blobs = self.fetch(dir_file_wants).await?;
                for (full, h, executable) in pending_files {
                    res.outputs.insert(
                        full,
                        OutputNode {
                            kind: OutputNodeKind::File,
                            data: dir_blobs[&h].clone(),
                            executable,
                            target: String::new(),
                        },
                    );
                }
            }
        }

        Ok(res)
    }
}

/// Bazel-remote HTTP/HTTPS cache client speaking `GET`/`PUT` on `/ac/<sha256>` and
/// `/cas/<sha256>` over `ureq` (`rustls`), supporting TLS, capped redirects,
/// deterministic timeouts, and dual SHA-256 + BLAKE2b-256 verification.
#[derive(Clone)]
pub struct HttpCacheClient {
    base: String,
    agent: ureq::Agent,
}

impl std::fmt::Debug for HttpCacheClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpCacheClient")
            .field("base", &self.base)
            .finish()
    }
}

impl HttpCacheClient {
    pub fn new(base: &str) -> Result<Self> {
        Self::with_timeout(base, DEFAULT_HTTP_CACHE_TIMEOUT)
    }

    pub fn with_timeout(base: &str, timeout: Duration) -> Result<Self> {
        let trimmed = base.trim_end_matches('/');
        if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
            return Err(BuildError::Http(format!(
                "http cache endpoint {base:?}: want http(s)://..."
            )));
        }
        let uri: http::Uri = trimmed
            .parse()
            .map_err(|e| BuildError::Http(format!("invalid url {base:?}: {e}")))?;
        if uri.host().is_none() {
            return Err(BuildError::Http(format!("missing host in {base:?}")));
        }
        let agent = ureq::Agent::config_builder()
            .max_redirects(MAX_HTTP_CACHE_REDIRECTS)
            .max_redirects_will_error(true)
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .build()
            .new_agent();
        Ok(Self {
            base: trimmed.to_string(),
            agent,
        })
    }

    async fn request_raw(
        &self,
        is_put: bool,
        kind: &str,
        h: Sha256Hash,
        body: Option<Vec<u8>>,
    ) -> Result<(http::StatusCode, Vec<u8>)> {
        let full_url = format!("{}/{kind}/{}", self.base, h.to_hex());
        let agent = self.agent.clone();
        tokio::task::spawn_blocking(move || -> Result<(http::StatusCode, Vec<u8>)> {
            let mut resp = if is_put {
                let payload = body.unwrap_or_default();
                agent
                    .put(&full_url)
                    .send(&payload[..])
                    .map_err(|e| BuildError::Http(format!("http cache PUT {full_url}: {e}")))?
            } else {
                agent
                    .get(&full_url)
                    .call()
                    .map_err(|e| BuildError::Http(format!("http cache GET {full_url}: {e}")))?
            };
            let status = resp.status();
            let mut bytes = Vec::new();
            resp.body_mut()
                .as_reader()
                .take(MAX_HTTP_CACHE_BLOB.saturating_add(1))
                .read_to_end(&mut bytes)
                .map_err(|e| BuildError::Http(format!("http cache body {full_url}: {e}")))?;
            if bytes.len() as u64 > MAX_HTTP_CACHE_BLOB {
                return Err(BuildError::Http(format!(
                    "http cache {full_url}: response exceeds {MAX_HTTP_CACHE_BLOB} bytes"
                )));
            }
            Ok((status, bytes))
        })
        .await
        .map_err(|e| BuildError::Http(format!("http cache worker join: {e}")))?
    }

    async fn get(&self, kind: &str, h: Sha256Hash) -> Result<Option<Vec<u8>>> {
        let (status, bytes) = self.request_raw(false, kind, h, None).await?;
        if status == http::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if status != http::StatusCode::OK {
            return Err(BuildError::Http(format!(
                "http cache GET /{kind}/{h}: HTTP {status}"
            )));
        }
        Ok(Some(bytes))
    }

    async fn put(&self, kind: &str, h: Sha256Hash, data: Vec<u8>) -> Result<()> {
        let (status, _) = self.request_raw(true, kind, h, Some(data)).await?;
        if !status.is_success() {
            return Err(BuildError::Http(format!(
                "http cache PUT /{kind}/{h}: HTTP {status}"
            )));
        }
        Ok(())
    }

    async fn fetch(&self, want: BTreeMap<Sha256Hash, i64>) -> Result<BTreeMap<Sha256Hash, Vec<u8>>> {
        let mut out = BTreeMap::new();
        for (h, size) in want {
            let data = self
                .get("cas", h)
                .await?
                .ok_or_else(|| BuildError::Http(format!("http cache has no blob {h}")))?;
            if Sha256Hash::bytes(&data) != h || data.len() as i64 != size {
                return Err(BuildError::Http(format!(
                    "http cache blob {h} does not match its SHA-256 digest"
                )));
            }
            out.insert(h, data);
        }
        Ok(out)
    }

    pub async fn get_action<H>(
        &self,
        key: Hash,
        key_blob: &[u8],
        have_local: H,
    ) -> Result<Option<(ActionRecord, BTreeMap<Hash, Vec<u8>>)>>
    where
        H: Fn(Hash) -> Result<bool>,
    {
        let (action_digest, _) = cache_action(key_blob);
        let (ah, _) = parse_wire_digest(Some(&action_digest))?;
        let Some(data) = self.get("ac", ah).await? else {
            return Ok(None);
        };
        let res = ActionResult::decode(data.as_slice())
            .map_err(|e| BuildError::Http(format!("http cache /ac/{ah}: {e}")))?;
        let (rec, blobs) = action_result_to_record(&res, |w| self.fetch(w), have_local)
            .await
            .map_err(|e| BuildError::Http(format!("http cache {key}: {e}")))?;
        Ok(Some((rec, blobs)))
    }

    pub async fn put_action(
        &self,
        _key: Hash,
        key_blob: &[u8],
        rec: &ActionRecord,
        blobs: &BTreeMap<Hash, Vec<u8>>,
    ) -> Result<()> {
        let (result, mut upload) = record_to_action_result(rec, blobs)?;
        let (action_digest, action_blobs) = cache_action(key_blob);
        upload.map.extend(action_blobs.map);
        for (h, data) in upload.map {
            self.put("cas", h, data).await?;
        }
        let (ah, _) = parse_wire_digest(Some(&action_digest))?;
        self.put("ac", ah, result.encode_to_vec()).await
    }
}

/// Unified remote cache backend: either REAPI v2 gRPC (`grpc://`) or
/// bazel-remote HTTP (`http(s)://`).
#[derive(Debug, Clone)]
pub enum RemoteCache {
    Reapi(RemoteClient),
    Http(HttpCacheClient),
}

impl RemoteCache {
    pub async fn dial(endpoint: &str) -> Result<Self> {
        if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
            Ok(Self::Http(HttpCacheClient::new(endpoint)?))
        } else {
            let client = RemoteClient::connect(endpoint).await?;
            client.check_capabilities(false).await?;
            Ok(Self::Reapi(client))
        }
    }

    pub async fn get_action<H>(
        &self,
        key: Hash,
        key_blob: &[u8],
        have_local: H,
    ) -> Result<Option<(ActionRecord, BTreeMap<Hash, Vec<u8>>)>>
    where
        H: Fn(Hash) -> Result<bool>,
    {
        match self {
            Self::Reapi(c) => c.get_action(key, key_blob, have_local).await,
            Self::Http(c) => c.get_action(key, key_blob, have_local).await,
        }
    }

    pub async fn put_action(
        &self,
        key: Hash,
        key_blob: &[u8],
        rec: &ActionRecord,
        blobs: &BTreeMap<Hash, Vec<u8>>,
    ) -> Result<()> {
        match self {
            Self::Reapi(c) => c.put_action(key, key_blob, rec, blobs).await,
            Self::Http(c) => c.put_action(key, key_blob, rec, blobs).await,
        }
    }
}

/// Helper to pack an [`Enforcement`] struct into a REAPI auxiliary metadata `Any`.
pub fn enforcement_to_any(enforced: &Enforcement) -> Result<reapi::Any> {
    let val = serde_json::to_value(enforced)?;
    let proto_struct = ProtoStruct::from_json(&val);
    Ok(reapi::Any::pack(TYPE_URL_STRUCT, &proto_struct))
}
