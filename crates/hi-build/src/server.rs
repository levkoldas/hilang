//! Complete REAPI v2 gRPC server (`Capabilities`, `ContentAddressableStorage`,
//! `ByteStream`, `ActionCache`, `Execution`) powered by `tonic` + `prost`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::task::{Context, Poll};

use hi_hash::Hash;
use parking_lot::Mutex;
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::body::Body;
use tonic::codegen::{BoxFuture, BoxStream, Service};
use tonic::server::{ClientStreamingService, Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::{Request, Response, Status, Streaming};

use crate::cas::{BlobStore, Sha256Hash, write_atomic};
use crate::error::{BuildError, Result};
use crate::reapi::{
    Action, ActionCacheUpdateCapabilities, ActionResult, Any, BatchReadBlobsRequest,
    BatchReadBlobsResponse, BatchReadBlobsResponseEntry, BatchUpdateBlobsRequest,
    BatchUpdateBlobsResponse, BatchUpdateBlobsResponseEntry, COMPRESSOR_IDENTITY,
    CacheCapabilities, Command, DIGEST_FUNCTION_SHA256, DIGEST_FUNCTION_UNKNOWN, Digest, Directory,
    DirectoryNode, EXECUTION_STAGE_EXECUTING, ExecuteOperationMetadata, ExecuteRequest,
    ExecuteResponse, ExecutedActionMetadata, ExecutionCapabilities, FileNode,
    FindMissingBlobsRequest, FindMissingBlobsResponse, GetActionResultRequest,
    GetCapabilitiesRequest, GetTreeRequest, GetTreeResponse, Operation, OutputDirectory,
    OutputFile, OutputSymlink, PlatformProperty, ProstCodec, QueryWriteStatusRequest,
    QueryWriteStatusResponse, ReadRequest, ReadResponse, RpcStatus,
    SYMLINK_ABSOLUTE_PATH_DISALLOWED, SemVer, ServerCapabilities, SymlinkNode,
    TYPE_URL_EXECUTE_METADATA, TYPE_URL_EXECUTE_RESPONSE, Tree, UpdateActionResultRequest,
    WaitExecutionRequest, WriteRequest, WriteResponse, operation, paths,
};
use crate::remote::{
    BATCH_LIMIT, CommandSpec, LocalExecutor, OutputNode, OutputNodeKind, WireBlobs,
    enforcement_to_any, find_on_path, parse_wire_digest,
};
use crate::sandbox::{check_symlink, clean_slash_path, is_local_path};

/// Complete REAPI v2 server storing SHA-256 zstd blobs under `<root>/cas-sha256`
/// and action results under `<root>/reapi-ac`.
pub struct ReapiServer {
    name: String,
    blobs: BlobStore<Sha256Hash>,
    root: PathBuf,
    exec: LocalExecutor,
    ops: Mutex<BTreeMap<String, watch::Sender<Operation>>>,
    seq: AtomicU64,
    executed: AtomicI64,
}

impl ReapiServer {
    /// Creates a new REAPI v2 server storing CAS and ActionCache under `root`.
    /// `hic` is optional when serving cache-only or generic shell commands.
    pub fn new(
        name: impl Into<String>,
        root: impl Into<PathBuf>,
        hic: Option<PathBuf>,
        sandbox: impl Into<String>,
    ) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(root.join("reapi-ac"))?;
        let blobs = BlobStore::open(root.join("cas-sha256"));
        let hic_digest = match &hic {
            Some(p) => Some(Hash::bytes(&fs::read(p)?)),
            None => None,
        };
        Ok(Self {
            name: name.into(),
            blobs,
            root,
            exec: LocalExecutor {
                sandbox: sandbox.into(),
                hic,
                hic_digest,
            },
            ops: Mutex::new(BTreeMap::new()),
            seq: AtomicU64::new(0),
            executed: AtomicI64::new(0),
        })
    }

    /// Number of actions actually executed (cache misses) by this server.
    pub fn executed_count(&self) -> i64 {
        self.executed.load(Ordering::Relaxed)
    }

    /// Builds a `tonic::transport::server::Router` hosting all 5 REAPI v2 services.
    pub fn router(self: Arc<Self>) -> tonic::transport::server::Router {
        tonic::transport::Server::builder()
            .add_service(CapabilitiesSvc(Arc::clone(&self)))
            .add_service(CasSvc(Arc::clone(&self)))
            .add_service(ByteStreamSvc(Arc::clone(&self)))
            .add_service(ActionCacheSvc(Arc::clone(&self)))
            .add_service(ExecutionSvc(self))
    }

    /// Serves all REAPI v2 services on an already-bound [`TcpListener`].
    pub async fn serve_incoming(self: Arc<Self>, listener: TcpListener) -> Result<()> {
        let incoming = TcpListenerStream::new(listener);
        self.router()
            .serve_with_incoming(incoming)
            .await
            .map_err(|e| BuildError::Remote(format!("reapi serve: {e}")))
    }

    fn check_digest_function(f: i32) -> std::result::Result<(), Status> {
        if f != DIGEST_FUNCTION_SHA256 && f != DIGEST_FUNCTION_UNKNOWN {
            return Err(Status::invalid_argument(format!(
                "digest function {f}: this server addresses blobs by SHA-256"
            )));
        }
        Ok(())
    }

    fn read_blob(&self, d: Option<&Digest>) -> std::result::Result<Vec<u8>, Status> {
        let (h, size) = parse_wire_digest(d).map_err(|e| Status::invalid_argument(e.to_string()))?;
        let data = self
            .blobs
            .get(h)
            .map_err(|e| Status::internal(e.to_string()))?
            .ok_or_else(|| Status::not_found(format!("blob {h}")))?;
        if data.len() as i64 != size {
            return Err(Status::invalid_argument(format!(
                "blob {h} has {} bytes, not {size}",
                data.len()
            )));
        }
        Ok(data)
    }

    fn read_input_blob(&self, d: Option<&Digest>) -> std::result::Result<Vec<u8>, Status> {
        match self.read_blob(d) {
            Ok(data) => Ok(data),
            Err(status) if status.code() == tonic::Code::NotFound => {
                let hash = d.map(|x| x.hash.as_str()).unwrap_or("");
                let sz = d.map(|x| x.size_bytes).unwrap_or(0);
                Err(Status::failed_precondition(format!(
                    "missing blob {hash}/{sz}"
                )))
            }
            Err(e) => Err(e),
        }
    }

    fn put_blob(&self, d: Option<&Digest>, data: &[u8]) -> std::result::Result<(), Status> {
        let (h, size) = parse_wire_digest(d).map_err(|e| Status::invalid_argument(e.to_string()))?;
        if Sha256Hash::bytes(data) != h || data.len() as i64 != size {
            return Err(Status::invalid_argument(format!(
                "blob does not match digest {h}/{size}"
            )));
        }
        self.blobs
            .put(data)
            .map_err(|e| Status::internal(e.to_string()))?;
        Ok(())
    }

    fn ac_path(&self, d: Option<&Digest>) -> std::result::Result<PathBuf, Status> {
        let (h, _) = parse_wire_digest(d).map_err(|e| Status::invalid_argument(e.to_string()))?;
        Ok(self.root.join("reapi-ac").join(h.to_hex()))
    }

    fn get_capabilities_impl(&self) -> ServerCapabilities {
        ServerCapabilities {
            cache_capabilities: Some(CacheCapabilities {
                digest_functions: vec![DIGEST_FUNCTION_SHA256],
                action_cache_update_capabilities: Some(ActionCacheUpdateCapabilities {
                    update_enabled: true,
                }),
                max_batch_total_size_bytes: 4 << 20,
                symlink_absolute_path_strategy: SYMLINK_ABSOLUTE_PATH_DISALLOWED,
            }),
            execution_capabilities: Some(ExecutionCapabilities {
                digest_function: DIGEST_FUNCTION_SHA256,
                exec_enabled: true,
                digest_functions: vec![DIGEST_FUNCTION_SHA256],
            }),
            low_api_version: Some(SemVer {
                major: 2,
                minor: 0,
                patch: 0,
                prerelease: String::new(),
            }),
            high_api_version: Some(SemVer {
                major: 2,
                minor: 3,
                patch: 0,
                prerelease: String::new(),
            }),
        }
    }

    fn find_missing_blobs_impl(
        &self,
        req: FindMissingBlobsRequest,
    ) -> std::result::Result<FindMissingBlobsResponse, Status> {
        Self::check_digest_function(req.digest_function)?;
        let mut missing = Vec::new();
        for d in req.blob_digests {
            let (h, _) =
                parse_wire_digest(Some(&d)).map_err(|e| Status::invalid_argument(e.to_string()))?;
            let exists = self
                .blobs
                .has(h)
                .map_err(|e| Status::internal(e.to_string()))?;
            if !exists {
                missing.push(d);
            }
        }
        Ok(FindMissingBlobsResponse {
            missing_blob_digests: missing,
        })
    }

    fn batch_update_blobs_impl(
        &self,
        req: BatchUpdateBlobsRequest,
    ) -> std::result::Result<BatchUpdateBlobsResponse, Status> {
        Self::check_digest_function(req.digest_function)?;
        let mut responses = Vec::with_capacity(req.requests.len());
        for r in req.requests {
            if r.compressor != COMPRESSOR_IDENTITY {
                return Err(Status::invalid_argument(
                    "only identity-compressed blobs are accepted",
                ));
            }
            let st = match self.put_blob(r.digest.as_ref(), &r.data) {
                Ok(()) => RpcStatus::ok(),
                Err(s) => RpcStatus::from_tonic(&s),
            };
            responses.push(BatchUpdateBlobsResponseEntry {
                digest: r.digest,
                status: Some(st),
            });
        }
        Ok(BatchUpdateBlobsResponse { responses })
    }

    fn batch_read_blobs_impl(
        &self,
        req: BatchReadBlobsRequest,
    ) -> std::result::Result<BatchReadBlobsResponse, Status> {
        Self::check_digest_function(req.digest_function)?;
        let mut responses = Vec::with_capacity(req.digests.len());
        for d in req.digests {
            match self.read_blob(Some(&d)) {
                Ok(data) => responses.push(BatchReadBlobsResponseEntry {
                    digest: Some(d),
                    data,
                    compressor: COMPRESSOR_IDENTITY,
                    status: Some(RpcStatus::ok()),
                }),
                Err(s) => responses.push(BatchReadBlobsResponseEntry {
                    digest: Some(d),
                    data: Vec::new(),
                    compressor: COMPRESSOR_IDENTITY,
                    status: Some(RpcStatus::from_tonic(&s)),
                }),
            }
        }
        Ok(BatchReadBlobsResponse { responses })
    }

    fn get_tree_impl(
        &self,
        req: GetTreeRequest,
    ) -> std::result::Result<Vec<Directory>, Status> {
        Self::check_digest_function(req.digest_function)?;
        let mut dirs = Vec::new();
        fn walk(
            srv: &ReapiServer,
            d: Option<&Digest>,
            dirs: &mut Vec<Directory>,
        ) -> std::result::Result<(), Status> {
            let data = srv.read_blob(d)?;
            let dir = Directory::decode(data.as_slice())
                .map_err(|e| Status::invalid_argument(format!("directory: {e}")))?;
            let children: Vec<Option<Digest>> =
                dir.directories.iter().map(|c| c.digest.clone()).collect();
            dirs.push(dir);
            for c in children {
                walk(srv, c.as_ref(), dirs)?;
            }
            Ok(())
        }
        walk(self, req.root_digest.as_ref(), &mut dirs)?;
        Ok(dirs)
    }

    fn get_action_result_impl(
        &self,
        req: GetActionResultRequest,
    ) -> std::result::Result<ActionResult, Status> {
        Self::check_digest_function(req.digest_function)?;
        let path = self.ac_path(req.action_digest.as_ref())?;
        let data = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(Status::not_found("no action result"));
            }
            Err(e) => return Err(Status::internal(e.to_string())),
        };
        ActionResult::decode(data.as_slice()).map_err(|e| Status::internal(e.to_string()))
    }

    fn store_result(
        &self,
        d: Option<&Digest>,
        res: &ActionResult,
    ) -> std::result::Result<(), Status> {
        for f in &res.output_files {
            let (h, _) = parse_wire_digest(f.digest.as_ref())
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
            if !self
                .blobs
                .has(h)
                .map_err(|e| Status::internal(e.to_string()))?
            {
                return Err(Status::failed_precondition(format!(
                    "output {} is not in the CAS",
                    f.path
                )));
            }
        }
        for o in &res.output_directories {
            let (h, _) = parse_wire_digest(o.tree_digest.as_ref())
                .map_err(|e| Status::invalid_argument(e.to_string()))?;
            if !self
                .blobs
                .has(h)
                .map_err(|e| Status::internal(e.to_string()))?
            {
                return Err(Status::failed_precondition(format!(
                    "output {} is not in the CAS",
                    o.path
                )));
            }
        }
        let path = self.ac_path(d)?;
        write_atomic(&path, &res.encode_to_vec(), 0o644)
            .map_err(|e| Status::internal(e.to_string()))?;
        Ok(())
    }

    fn update_action_result_impl(
        &self,
        req: UpdateActionResultRequest,
    ) -> std::result::Result<ActionResult, Status> {
        Self::check_digest_function(req.digest_function)?;
        let res = req
            .action_result
            .ok_or_else(|| Status::invalid_argument("missing action_result"))?;
        self.store_result(req.action_digest.as_ref(), &res)?;
        Ok(res)
    }

    fn read_tree_into_cmd(
        &self,
        d: Option<&Digest>,
        prefix: &str,
        cmd: &mut CommandSpec,
    ) -> std::result::Result<(), Status> {
        let data = self.read_input_blob(d)?;
        let dir = Directory::decode(data.as_slice())
            .map_err(|e| Status::invalid_argument(format!("directory: {e}")))?;
        let join_name = |n: &str| -> std::result::Result<String, Status> {
            if !is_local_path(n) || n.contains('/') {
                return Err(Status::invalid_argument(format!(
                    "invalid directory entry name {n:?}"
                )));
            }
            if prefix.is_empty() {
                Ok(n.to_string())
            } else {
                Ok(format!("{prefix}/{n}"))
            }
        };

        for f in dir.files {
            let p = join_name(&f.name)?;
            let content = self.read_input_blob(f.digest.as_ref())?;
            if f.is_executable {
                cmd.executable.insert(p.clone());
            }
            cmd.inputs.insert(p, content);
        }
        for l in dir.symlinks {
            let p = join_name(&l.name)?;
            check_symlink(&p, &l.target)
                .map_err(|e| Status::invalid_argument(format!("input symlink {p}: {e}")))?;
            cmd.symlinks.insert(p, l.target);
        }
        for c in dir.directories {
            let p = join_name(&c.name)?;
            self.read_tree_into_cmd(c.digest.as_ref(), &p, cmd)?;
        }
        Ok(())
    }

    fn execute_impl(&self, req: &ExecuteRequest) -> std::result::Result<ExecuteResponse, Status> {
        if !req.skip_cache_lookup {
            match self.get_action_result_impl(GetActionResultRequest {
                instance_name: req.instance_name.clone(),
                action_digest: req.action_digest.clone(),
                digest_function: DIGEST_FUNCTION_SHA256,
            }) {
                Ok(res) => {
                    return Ok(ExecuteResponse {
                        result: Some(res),
                        cached_result: true,
                        status: None,
                        message: String::new(),
                    });
                }
                Err(s) if s.code() == tonic::Code::NotFound => {}
                Err(s) => return Err(s),
            }
        }

        let action_bytes = self.read_input_blob(req.action_digest.as_ref())?;
        let action = Action::decode(action_bytes.as_slice())
            .map_err(|e| Status::invalid_argument(format!("action: {e}")))?;
        let cmd_bytes = self.read_input_blob(action.command_digest.as_ref())?;
        let command = Command::decode(cmd_bytes.as_slice())
            .map_err(|e| Status::invalid_argument(format!("command: {e}")))?;

        let (mut cmd, outs) = action_command(&command)?;
        self.read_tree_into_cmd(action.input_root_digest.as_ref(), "", &mut cmd)?;

        for p in platform_properties(&action, &command) {
            if let Some(tool_name) = p.name.strip_prefix("hilang-tool:") {
                let h = Hash::from_hex(&p.value).map_err(|e| {
                    Status::invalid_argument(format!("tool {tool_name} digest: {e}"))
                })?;
                cmd.tools.insert(tool_name.to_string(), h);
            } else if p.name != "OSFamily" || p.value != "linux" {
                return Err(Status::invalid_argument(format!(
                    "unsupported platform property {}={}",
                    p.name, p.value
                )));
            }
        }

        self.exec
            .check_tools(&cmd.tools)
            .map_err(|e| Status::failed_precondition(e.to_string()))?;

        let run = self
            .exec
            .run(&cmd)
            .map_err(|e| Status::internal(e.to_string()))?;
        self.executed.fetch_add(1, Ordering::Relaxed);

        let aux_any =
            enforcement_to_any(&run.enforced).map_err(|e| Status::internal(e.to_string()))?;
        let mut blobs = WireBlobs::default();
        let stdout_digest = blobs.add(run.stdout);
        let stderr_digest = blobs.add(run.stderr);

        let mut res = ActionResult {
            exit_code: run.exit_code,
            stdout_digest: Some(stdout_digest),
            stderr_digest: Some(stderr_digest),
            execution_metadata: Some(ExecutedActionMetadata {
                worker: self.name.clone(),
                auxiliary_metadata: vec![aux_any],
            }),
            ..ActionResult::default()
        };

        if run.exit_code == 0 {
            output_result(&outs, &run.outputs, &mut res, &mut blobs)
                .map_err(|e| Status::internal(e.to_string()))?;
        }
        for data in blobs.map.values() {
            self.blobs
                .put(data)
                .map_err(|e| Status::internal(e.to_string()))?;
        }
        if run.exit_code == 0 && !action.do_not_cache {
            self.store_result(req.action_digest.as_ref(), &res)?;
        }

        Ok(ExecuteResponse {
            result: Some(res),
            cached_result: false,
            status: None,
            message: String::new(),
        })
    }
}

/// Discovers `hic` beside the running executable, then on `PATH`.
pub fn discover_hic() -> Option<PathBuf> {
    if let Ok(self_exe) = std::env::current_exe()
        && let Some(dir) = self_exe.parent()
    {
        let beside = dir.join("hic");
        if beside.is_file() {
            return Some(beside);
        }
    }
    find_on_path("hic")
}

/// Starts a standalone REAPI v2 gRPC server listening on `listen` (e.g. `"127.0.0.1:8980"`)
/// storing CAS & ActionCache under `root`. Auto-discovers `hic` beside `current_exe()`
/// or on `PATH` so remote compiler actions execute seamlessly.
pub async fn serve(listen: &str, root: &Path) -> Result<()> {
    let addr: SocketAddr = listen
        .parse()
        .map_err(|e| BuildError::Remote(format!("invalid listen address {listen:?}: {e}")))?;
    let listener = TcpListener::bind(addr).await?;
    let hic = discover_hic();
    let srv = Arc::new(ReapiServer::new(
        format!("hibuild {listen}"),
        root,
        hic,
        "linux",
    )?);
    srv.serve_incoming(listener).await
}

fn resource_digest(name: &str) -> std::result::Result<Digest, Status> {
    let parts: Vec<&str> = name.split('/').collect();
    if parts.len() < 3 || parts[parts.len() - 3] != "blobs" {
        return Err(Status::invalid_argument(format!(
            "resource name {name:?} is not [instance/]blobs/{{hash}}/{{size}} or [instance/]uploads/{{uuid}}/blobs/{{hash}}/{{size}}"
        )));
    }
    let size = parts[parts.len() - 1].parse::<i64>().map_err(|_| {
        Status::invalid_argument(format!(
            "resource name {name:?}: invalid size {:?}",
            parts[parts.len() - 1]
        ))
    })?;
    if size < 0 {
        return Err(Status::invalid_argument(format!(
            "resource name {name:?}: negative size"
        )));
    }
    Ok(Digest {
        hash: parts[parts.len() - 2].to_string(),
        size_bytes: size,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeclaredKind {
    Path,
    File,
    Dir,
}

struct DeclaredOutput {
    path: String,
    kind: DeclaredKind,
}

fn action_command(
    c: &Command,
) -> std::result::Result<(CommandSpec, Vec<DeclaredOutput>), Status> {
    if c.arguments.is_empty() {
        return Err(Status::invalid_argument("command has no arguments"));
    }
    if !c.working_directory.is_empty() && !is_local_path(&c.working_directory) {
        return Err(Status::invalid_argument(format!(
            "working directory {:?} is not inside the input root",
            c.working_directory
        )));
    }
    let mut env = BTreeMap::new();
    for e in &c.environment_variables {
        env.insert(e.name.clone(), e.value.clone());
    }
    let mut outs = Vec::new();
    if !c.output_paths.is_empty() {
        for p in &c.output_paths {
            outs.push(DeclaredOutput {
                path: p.clone(),
                kind: DeclaredKind::Path,
            });
        }
    } else {
        for p in &c.output_files {
            outs.push(DeclaredOutput {
                path: p.clone(),
                kind: DeclaredKind::File,
            });
        }
        for p in &c.output_directories {
            outs.push(DeclaredOutput {
                path: p.clone(),
                kind: DeclaredKind::Dir,
            });
        }
    }
    let mut outputs = Vec::with_capacity(outs.len());
    for o in &outs {
        if !is_local_path(&o.path) {
            return Err(Status::invalid_argument(format!(
                "output path {:?} is not inside the working directory",
                o.path
            )));
        }
        outputs.push(o.path.clone());
    }

    Ok((
        CommandSpec {
            argv: c.arguments.clone(),
            env,
            inputs: BTreeMap::new(),
            executable: BTreeSet::new(),
            symlinks: BTreeMap::new(),
            dir: c.working_directory.clone(),
            outputs,
            tools: BTreeMap::new(),
        },
        outs,
    ))
}

fn platform_properties<'a>(a: &'a Action, c: &'a Command) -> &'a [PlatformProperty] {
    if let Some(p) = &a.platform {
        &p.properties
    } else if let Some(p) = &c.platform {
        &p.properties
    } else {
        &[]
    }
}

fn output_result(
    outs: &[DeclaredOutput],
    nodes: &BTreeMap<String, OutputNode>,
    res: &mut ActionResult,
    blobs: &mut WireBlobs,
) -> Result<()> {
    for o in outs {
        let p = clean_slash_path(&o.path);
        let Some(node) = nodes.get(&p) else {
            continue;
        };
        match node.kind {
            OutputNodeKind::File => {
                if o.kind == DeclaredKind::Dir {
                    return Err(BuildError::Remote(format!(
                        "output directory {p} is a file"
                    )));
                }
                res.output_files.push(OutputFile {
                    path: o.path.clone(),
                    digest: Some(blobs.add(node.data.clone())),
                    is_executable: node.executable,
                    contents: Vec::new(),
                });
            }
            OutputNodeKind::Dir => {
                if o.kind == DeclaredKind::File {
                    return Err(BuildError::Remote(format!(
                        "output file {p} is a directory"
                    )));
                }
                let (tree_digest, root_digest) = encode_output_tree(&p, nodes, blobs);
                res.output_directories.push(OutputDirectory {
                    path: o.path.clone(),
                    tree_digest: Some(tree_digest),
                    is_topologically_sorted: true,
                    root_directory_digest: Some(root_digest),
                });
            }
            OutputNodeKind::Symlink => {
                let link = OutputSymlink {
                    path: o.path.clone(),
                    target: node.target.clone(),
                };
                match o.kind {
                    DeclaredKind::Path => res.output_symlinks.push(link),
                    DeclaredKind::File => res.output_file_symlinks.push(link),
                    DeclaredKind::Dir => res.output_directory_symlinks.push(link),
                }
            }
        }
    }
    Ok(())
}

fn encode_output_tree(
    prefix: &str,
    nodes: &BTreeMap<String, OutputNode>,
    blobs: &mut WireBlobs,
) -> (Digest, Digest) {
    #[derive(Default)]
    struct DirNode {
        files: BTreeMap<String, FileNode>,
        symlinks: BTreeMap<String, SymlinkNode>,
        dirs: BTreeMap<String, DirNode>,
    }

    let mut root = DirNode::default();
    let pfx = format!("{prefix}/");
    for (p, n) in nodes {
        let Some(rel) = p.strip_prefix(&pfx) else {
            continue;
        };
        let parts: Vec<&str> = rel.split('/').collect();
        let mut cur = &mut root;
        for part in &parts[..parts.len() - 1] {
            cur = cur.dirs.entry((*part).to_string()).or_default();
        }
        let base = parts[parts.len() - 1].to_string();
        match n.kind {
            OutputNodeKind::File => {
                let digest = blobs.add(n.data.clone());
                cur.files.insert(
                    base.clone(),
                    FileNode {
                        name: base,
                        digest: Some(digest),
                        is_executable: n.executable,
                    },
                );
            }
            OutputNodeKind::Symlink => {
                cur.symlinks.insert(
                    base.clone(),
                    SymlinkNode {
                        name: base,
                        target: n.target.clone(),
                    },
                );
            }
            OutputNodeKind::Dir => {
                cur.dirs.entry(base).or_default();
            }
        }
    }

    let mut post: Vec<Directory> = Vec::new();
    fn encode_post(d: &DirNode, blobs: &mut WireBlobs, post: &mut Vec<Directory>) -> (Directory, Digest) {
        let files: Vec<FileNode> = d.files.values().cloned().collect();
        let directories: Vec<DirectoryNode> = d
            .dirs
            .iter()
            .map(|(name, child)| {
                let (_, digest) = encode_post(child, blobs, post);
                DirectoryNode {
                    name: name.clone(),
                    digest: Some(digest),
                }
            })
            .collect();
        let symlinks: Vec<SymlinkNode> = d.symlinks.values().cloned().collect();
        let msg = Directory {
            files,
            directories,
            symlinks,
        };
        let digest = blobs.add_proto(&msg);
        post.push(msg.clone());
        (msg, digest)
    }

    let (root_msg, root_digest) = encode_post(&root, blobs, &mut post);
    let mut seen = BTreeSet::new();
    seen.insert(root_digest.hash.clone());
    let mut children = Vec::new();
    for dir in post.into_iter().rev().skip(1) {
        let h = Sha256Hash::bytes(&dir.encode_to_vec()).to_hex();
        if seen.insert(h) {
            children.push(dir);
        }
    }
    let tree = Tree {
        root: Some(root_msg),
        children,
    };
    let tree_digest = blobs.add_proto(&tree);
    (tree_digest, root_digest)
}

// --- Tonic gRPC Service Wrappers ---

fn unimplemented_response() -> http::Response<Body> {
    let mut resp = http::Response::new(Body::empty());
    let headers = resp.headers_mut();
    headers.insert(
        tonic::Status::GRPC_STATUS,
        (tonic::Code::Unimplemented as i32).into(),
    );
    headers.insert(
        http::header::CONTENT_TYPE,
        tonic::metadata::GRPC_CONTENT_TYPE,
    );
    resp
}

fn new_grpc<T, U>() -> Grpc<ProstCodec<T, U>>
where
    T: Message + Send + 'static,
    U: Message + Default + Send + 'static,
{
    Grpc::new(ProstCodec::<T, U>::default())
        .max_decoding_message_size(16 << 20)
        .max_encoding_message_size(16 << 20)
}

// 1. Capabilities service
#[derive(Clone)]
struct CapabilitiesSvc(Arc<ReapiServer>);

impl NamedService for CapabilitiesSvc {
    const NAME: &'static str = "build.bazel.remote.execution.v2.Capabilities";
}

impl Service<http::Request<Body>> for CapabilitiesSvc {
    type Response = http::Response<Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let srv = Arc::clone(&self.0);
        match req.uri().path() {
            paths::GET_CAPABILITIES => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<GetCapabilitiesRequest> for Svc {
                    type Response = ServerCapabilities;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, _: Request<GetCapabilitiesRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move { Ok(Response::new(srv.get_capabilities_impl())) })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<ServerCapabilities, GetCapabilitiesRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            _ => Box::pin(async { Ok(unimplemented_response()) }),
        }
    }
}

// 2. ContentAddressableStorage service
#[derive(Clone)]
struct CasSvc(Arc<ReapiServer>);

impl NamedService for CasSvc {
    const NAME: &'static str = "build.bazel.remote.execution.v2.ContentAddressableStorage";
}

impl Service<http::Request<Body>> for CasSvc {
    type Response = http::Response<Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let srv = Arc::clone(&self.0);
        match req.uri().path() {
            paths::FIND_MISSING_BLOBS => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<FindMissingBlobsRequest> for Svc {
                    type Response = FindMissingBlobsResponse;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<FindMissingBlobsRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            srv.find_missing_blobs_impl(r.into_inner()).map(Response::new)
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<FindMissingBlobsResponse, FindMissingBlobsRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            paths::BATCH_UPDATE_BLOBS => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<BatchUpdateBlobsRequest> for Svc {
                    type Response = BatchUpdateBlobsResponse;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<BatchUpdateBlobsRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            srv.batch_update_blobs_impl(r.into_inner()).map(Response::new)
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<BatchUpdateBlobsResponse, BatchUpdateBlobsRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            paths::BATCH_READ_BLOBS => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<BatchReadBlobsRequest> for Svc {
                    type Response = BatchReadBlobsResponse;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<BatchReadBlobsRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            srv.batch_read_blobs_impl(r.into_inner()).map(Response::new)
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<BatchReadBlobsResponse, BatchReadBlobsRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            paths::GET_TREE => {
                struct Svc(Arc<ReapiServer>);
                impl ServerStreamingService<GetTreeRequest> for Svc {
                    type Response = GetTreeResponse;
                    type ResponseStream = BoxStream<GetTreeResponse>;
                    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                    fn call(&mut self, r: Request<GetTreeRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let dirs = srv.get_tree_impl(r.into_inner())?;
                            let stream: BoxStream<GetTreeResponse> =
                                Box::pin(tokio_stream::iter(vec![Ok(GetTreeResponse {
                                    directories: dirs,
                                    next_page_token: String::new(),
                                })]));
                            Ok(Response::new(stream))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<GetTreeResponse, GetTreeRequest>();
                    Ok(grpc.server_streaming(Svc(srv), req).await)
                })
            }
            _ => Box::pin(async { Ok(unimplemented_response()) }),
        }
    }
}

// 3. ByteStream service
#[derive(Clone)]
struct ByteStreamSvc(Arc<ReapiServer>);

impl NamedService for ByteStreamSvc {
    const NAME: &'static str = "google.bytestream.ByteStream";
}

impl Service<http::Request<Body>> for ByteStreamSvc {
    type Response = http::Response<Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let srv = Arc::clone(&self.0);
        match req.uri().path() {
            paths::BYTESTREAM_READ => {
                struct Svc(Arc<ReapiServer>);
                impl ServerStreamingService<ReadRequest> for Svc {
                    type Response = ReadResponse;
                    type ResponseStream = BoxStream<ReadResponse>;
                    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                    fn call(&mut self, r: Request<ReadRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let inner = r.into_inner();
                            let d = resource_digest(&inner.resource_name)?;
                            let data = srv.read_blob(Some(&d))?;
                            if inner.read_offset < 0 || inner.read_offset as usize > data.len() {
                                return Err(Status::out_of_range("read offset"));
                            }
                            let mut slice = &data[inner.read_offset as usize..];
                            if inner.read_limit > 0 && (inner.read_limit as usize) < slice.len() {
                                slice = &slice[..inner.read_limit as usize];
                            }
                            let chunks: Vec<std::result::Result<ReadResponse, Status>> = slice
                                .chunks(BATCH_LIMIT)
                                .map(|c| Ok(ReadResponse { data: c.to_vec() }))
                                .collect();
                            let stream: BoxStream<ReadResponse> =
                                Box::pin(tokio_stream::iter(chunks));
                            Ok(Response::new(stream))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<ReadResponse, ReadRequest>();
                    Ok(grpc.server_streaming(Svc(srv), req).await)
                })
            }
            paths::BYTESTREAM_WRITE => {
                struct Svc(Arc<ReapiServer>);
                impl ClientStreamingService<WriteRequest> for Svc {
                    type Response = WriteResponse;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<Streaming<WriteRequest>>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let mut stream = r.into_inner();
                            let mut resource_name = String::new();
                            let mut data = Vec::new();
                            let mut finished = false;
                            while let Some(msg) = stream.message().await? {
                                if resource_name.is_empty() && !msg.resource_name.is_empty() {
                                    resource_name = msg.resource_name;
                                }
                                if msg.write_offset != data.len() as i64 {
                                    return Err(Status::invalid_argument(format!(
                                        "write offset {}, want {}",
                                        msg.write_offset,
                                        data.len()
                                    )));
                                }
                                data.extend_from_slice(&msg.data);
                                if msg.finish_write {
                                    finished = true;
                                    break;
                                }
                            }
                            if !finished {
                                return Err(Status::invalid_argument(
                                    "write ended before finish_write",
                                ));
                            }
                            let d = resource_digest(&resource_name)?;
                            srv.put_blob(Some(&d), &data)?;
                            Ok(Response::new(WriteResponse {
                                committed_size: data.len() as i64,
                            }))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<WriteResponse, WriteRequest>();
                    Ok(grpc.client_streaming(Svc(srv), req).await)
                })
            }
            paths::BYTESTREAM_QUERY_WRITE_STATUS => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<QueryWriteStatusRequest> for Svc {
                    type Response = QueryWriteStatusResponse;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<QueryWriteStatusRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let d = resource_digest(&r.into_inner().resource_name)?;
                            let (h, sz) = parse_wire_digest(Some(&d))
                                .map_err(|e| Status::invalid_argument(e.to_string()))?;
                            let complete = srv
                                .blobs
                                .has(h)
                                .map_err(|e| Status::internal(e.to_string()))?;
                            Ok(Response::new(QueryWriteStatusResponse {
                                committed_size: if complete { sz } else { 0 },
                                complete,
                            }))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc =
                        new_grpc::<QueryWriteStatusResponse, QueryWriteStatusRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            _ => Box::pin(async { Ok(unimplemented_response()) }),
        }
    }
}

// 4. ActionCache service
#[derive(Clone)]
struct ActionCacheSvc(Arc<ReapiServer>);

impl NamedService for ActionCacheSvc {
    const NAME: &'static str = "build.bazel.remote.execution.v2.ActionCache";
}

impl Service<http::Request<Body>> for ActionCacheSvc {
    type Response = http::Response<Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let srv = Arc::clone(&self.0);
        match req.uri().path() {
            paths::GET_ACTION_RESULT => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<GetActionResultRequest> for Svc {
                    type Response = ActionResult;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<GetActionResultRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            srv.get_action_result_impl(r.into_inner()).map(Response::new)
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<ActionResult, GetActionResultRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            paths::UPDATE_ACTION_RESULT => {
                struct Svc(Arc<ReapiServer>);
                impl UnaryService<UpdateActionResultRequest> for Svc {
                    type Response = ActionResult;
                    type Future = BoxFuture<Response<Self::Response>, Status>;
                    fn call(&mut self, r: Request<UpdateActionResultRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            srv.update_action_result_impl(r.into_inner())
                                .map(Response::new)
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<ActionResult, UpdateActionResultRequest>();
                    Ok(grpc.unary(Svc(srv), req).await)
                })
            }
            _ => Box::pin(async { Ok(unimplemented_response()) }),
        }
    }
}

// 5. Execution service
#[derive(Clone)]
struct ExecutionSvc(Arc<ReapiServer>);

impl NamedService for ExecutionSvc {
    const NAME: &'static str = "build.bazel.remote.execution.v2.Execution";
}

impl Service<http::Request<Body>> for ExecutionSvc {
    type Response = http::Response<Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let srv = Arc::clone(&self.0);
        match req.uri().path() {
            paths::EXECUTE => {
                struct Svc(Arc<ReapiServer>);
                impl ServerStreamingService<ExecuteRequest> for Svc {
                    type Response = Operation;
                    type ResponseStream = BoxStream<Operation>;
                    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                    fn call(&mut self, r: Request<ExecuteRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let inner = r.into_inner();
                            ReapiServer::check_digest_function(inner.digest_function)?;
                            let hash = inner
                                .action_digest
                                .as_ref()
                                .map(|d| d.hash.as_str())
                                .unwrap_or("");
                            let seq = srv.seq.fetch_add(1, Ordering::Relaxed) + 1;
                            let op_name = format!("operations/{hash}/{seq}");
                            let meta = Any::pack(
                                TYPE_URL_EXECUTE_METADATA,
                                &ExecuteOperationMetadata {
                                    stage: EXECUTION_STAGE_EXECUTING,
                                    action_digest: inner.action_digest.clone(),
                                    digest_function: DIGEST_FUNCTION_SHA256,
                                },
                            );
                            let started = Operation {
                                name: op_name.clone(),
                                metadata: Some(meta),
                                done: false,
                                result: None,
                            };

                            let (watch_tx, _watch_rx) = watch::channel(started.clone());
                            srv.ops.lock().insert(op_name.clone(), watch_tx.clone());

                            let (tx, rx) = mpsc::channel::<std::result::Result<Operation, Status>>(4);
                            let _ = tx.send(Ok(started)).await;

                            let srv_bg = Arc::clone(&srv);
                            let op_name_bg = op_name.clone();
                            tokio::spawn(async move {
                                let join_res = tokio::task::spawn_blocking(move || {
                                    let result = match srv_bg.execute_impl(&inner) {
                                        Ok(resp) => Some(operation::Result::Response(Any::pack(
                                            TYPE_URL_EXECUTE_RESPONSE,
                                            &resp,
                                        ))),
                                        Err(st) => Some(operation::Result::Error(
                                            RpcStatus::from_tonic(&st),
                                        )),
                                    };
                                    Operation {
                                        name: op_name_bg,
                                        metadata: None,
                                        done: true,
                                        result,
                                    }
                                })
                                .await;

                                let done_op = match join_res {
                                    Ok(op) => op,
                                    Err(e) => Operation {
                                        name: op_name,
                                        metadata: None,
                                        done: true,
                                        result: Some(operation::Result::Error(
                                            RpcStatus::from_tonic(&Status::internal(format!(
                                                "execute task join: {e}"
                                            ))),
                                        )),
                                    },
                                };
                                watch_tx.send_replace(done_op.clone());
                                let _ = tx.send(Ok(done_op)).await;
                            });

                            let stream: BoxStream<Operation> = Box::pin(ReceiverStream::new(rx));
                            Ok(Response::new(stream))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<Operation, ExecuteRequest>();
                    Ok(grpc.server_streaming(Svc(srv), req).await)
                })
            }
            paths::WAIT_EXECUTION => {
                struct Svc(Arc<ReapiServer>);
                impl ServerStreamingService<WaitExecutionRequest> for Svc {
                    type Response = Operation;
                    type ResponseStream = BoxStream<Operation>;
                    type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                    fn call(&mut self, r: Request<WaitExecutionRequest>) -> Self::Future {
                        let srv = Arc::clone(&self.0);
                        Box::pin(async move {
                            let name = r.into_inner().name;
                            let mut watch_rx = srv
                                .ops
                                .lock()
                                .get(&name)
                                .map(watch::Sender::subscribe)
                                .ok_or_else(|| Status::not_found(format!("operation {name}")))?;

                            let (tx, rx) =
                                mpsc::channel::<std::result::Result<Operation, Status>>(4);
                            let current = watch_rx.borrow_and_update().clone();
                            let is_done = current.done;
                            let _ = tx.send(Ok(current)).await;

                            if !is_done {
                                tokio::spawn(async move {
                                    while watch_rx.changed().await.is_ok() {
                                        let op = watch_rx.borrow_and_update().clone();
                                        let done = op.done;
                                        if tx.send(Ok(op)).await.is_err() || done {
                                            break;
                                        }
                                    }
                                });
                            }

                            let stream: BoxStream<Operation> = Box::pin(ReceiverStream::new(rx));
                            Ok(Response::new(stream))
                        })
                    }
                }
                Box::pin(async move {
                    let mut grpc = new_grpc::<Operation, WaitExecutionRequest>();
                    Ok(grpc.server_streaming(Svc(srv), req).await)
                })
            }
            _ => Box::pin(async { Ok(unimplemented_response()) }),
        }
    }
}
