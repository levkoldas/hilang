//! Hermetic Content-Addressed Build System (`hi-build`):
//! - Starlark `BUILD.hi` & `hi.pkg` evaluator (`starlark_eval`) backed by `starlark = "0.14"`
//! - SemVer 2.0.0 package manager, Go-style MVS, `path`/`git`/`url` fetchers,
//!   CAS tree vendoring, `hi.lock` v2, and offline discovery (`pkgs`)
//! - Zstd-compressed local CAS, Action Cache & SLSA v1.1 provenance (`cas`)
//! - Content-addressed action keys & Rayon-parallel topological DAG scheduler (`graph`)
//! - Persistent `hic --worker` pool & 4-byte BE JSON framing (`worker`)
//! - Linux 6-namespace + 9-instruction cBPF seccomp sandbox via `nix` (`sandbox`)
//! - REAPI v2 gRPC client/server (`reapi`, `remote`, `server`) & bazel-remote HTTP cache
//! - Release bundle builder, CycloneDX 1.5 SBOM & SLSA v1.1 verifier (`release`)

pub mod cas;
pub mod error;
pub mod graph;
pub mod pkgs;
pub mod reapi;
pub mod release;
pub mod remote;
pub mod sandbox;
pub mod server;
pub mod starlark_eval;
pub mod worker;

pub use cas::{ActionRecord, BlobStore, Cas, DigestKey, OutputFile, Sha256Hash, write_atomic};
pub use error::{BuildError, Result};
pub use graph::{
    ActionReport, BuildNode, KeyMaterial, Options, Platform, Report, TOOLCHAIN_VERSION, action_key,
    build, build_with_stdout, code_size, host_triple, parse_size, program_root, resolve_graph,
    resolve_target,
};
pub use pkgs::{
    DEFAULT_CACHE, DEFAULT_HTTP_TIMEOUT, LOCK_FILE, LOCK_VERSION, Lockfile, MANIFEST_FILE,
    MAX_HTTP_REDIRECTS, Package, PackageGraph, Pin, PkgManifest, PkgRoot, Requirement,
    SolverVersion, Source, Version, Workspace, cache_path, discover, encode_tree, extract_archive,
    fetch_archive, fetch_git, get_tree, http_get_bytes, http_get_bytes_with_timeout, put_tree,
    read_lockfile, read_pins, resolve, store_for_cache, verify_lockfile, write_lockfile,
};
pub use release::{
    CLI_TOOL_NAMES, ReleaseSubject, ReleaseSummary, ToolReproCheck, build_release, discover_tools,
    verify_release,
};
pub use remote::{
    ACTION_KEY_FILE, BATCH_LIMIT, CommandResult, CommandSpec, DEFAULT_MAX_BATCH_BYTES,
    HttpCacheClient, LocalExecutor, OutputNode, OutputNodeKind, RECORD_PATH, RemoteCache,
    RemoteClient, WireBlobs, cache_action, encode_input_tree,
};
pub use sandbox::{
    BindMount, Enforcement, SANDBOX_CHILD_ENV, SandboxSpec, TOOL_DIR, check_symlink, is_local_path,
    maybe_run_sandbox_child, prepare_root, start_sandboxed, user_namespaces_available,
    workspace_path,
};
pub use server::{ReapiServer, discover_hic, serve};
pub use starlark_eval::{Config, PRELUDE_HI, Rule, load_config, parse_manifest};
pub use worker::{
    DEFAULT_WORKER_TIMEOUT, ForeignInput, MAX_FRAME, PassSummary, Worker, WorkerKey, WorkerLease,
    WorkerPool, WorkerRequest, WorkerResponse, read_frame, read_request_file, read_response_file,
    write_frame, write_request_file, write_response_file,
};
