use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Cursor, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use flate2::Compression;
use flate2::write::GzEncoder;
use hi_build::cas::{ActionRecord, Cas, OutputFile, Sha256Hash};
use hi_build::graph::{
    KeyMaterial, Options, Platform, action_key, build, build_with_stdout, host_triple, parse_size,
    resolve_graph, resolve_target,
};
use hi_build::pkgs::{
    DEFAULT_CACHE, LOCK_FILE, LOCK_VERSION, Lockfile, Version, cache_path, discover,
    extract_archive, http_get_bytes_with_timeout, read_lockfile, read_pins, resolve,
    store_for_cache, verify_lockfile, write_lockfile,
};
use hi_build::reapi::{
    Action, Command as ReapiCommand, DIGEST_FUNCTION_SHA256, Directory, EnvironmentVariable,
    ExecuteRequest, ExecuteResponse, Operation, ProstCodec, Tree, WaitExecutionRequest, operation,
    paths,
};
use hi_build::release::{
    CLI_TOOL_NAMES, build_release, discover_tools, verify_release,
};
use hi_build::remote::{
    CommandSpec, HttpCacheClient, OutputNodeKind, RemoteClient, WireBlobs, encode_input_tree,
    parse_wire_digest,
};
use hi_build::sandbox::user_namespaces_available;
use hi_build::server::ReapiServer;
use hi_build::starlark_eval::{load_config, parse_manifest};
use hi_build::worker::{
    ForeignInput, MAX_FRAME, PassSummary, WorkerKey, WorkerPool, WorkerRequest, WorkerResponse,
    read_frame, read_request_file, read_response_file, write_frame, write_request_file,
    write_response_file,
};
use hi_build::BuildError;
use hi_hash::Hash;
use hi_manifest::check_statement;
use parking_lot::Mutex;
use prost::Message;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_stream::StreamExt;

fn write_tree(root: &Path, files: &[(&str, &str)]) {
    for (rel, content) in files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
    }
}

/// Builds a minimal valid ustar `.tar.gz` archive containing `files` under `prefix/`.
fn make_tar_gz(prefix: &str, files: &[(&str, &str)]) -> Vec<u8> {
    let mut tar_data = Vec::new();
    for (rel, content) in files {
        let full_name = if prefix.is_empty() {
            (*rel).to_string()
        } else {
            format!("{prefix}/{rel}")
        };
        let bytes = content.as_bytes();
        let mut header = [0u8; 512];
        let name_bytes = full_name.as_bytes();
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{:011o}\0", bytes.len());
        header[124..136].copy_from_slice(size_oct.as_bytes());
        header[136..148].copy_from_slice(b"00000000000\0");
        header[148..156].fill(b' ');
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let cksum: u32 = header.iter().map(|&b| b as u32).sum();
        let cksum_str = format!("{cksum:06o}\0 ");
        header[148..156].copy_from_slice(cksum_str.as_bytes());

        tar_data.extend_from_slice(&header);
        tar_data.extend_from_slice(bytes);
        let pad = (512 - (bytes.len() % 512)) % 512;
        tar_data.resize(tar_data.len() + pad, 0);
    }
    tar_data.resize(tar_data.len() + 1024, 0);

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&tar_data).unwrap();
    enc.finish().unwrap()
}

/// Builds a minimal stored ZIP archive containing `files`.
fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in files {
        let local_off = out.len() as u32;
        let name_b = name.as_bytes();
        // Local file header
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method=stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&0u32.to_le_bytes()); // crc32
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        // Central directory header
        cd.extend_from_slice(b"PK\x01\x02");
        cd.extend_from_slice(&((3u16 << 8) | 20u16).to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&(0o100644u32 << 16).to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_offset = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);

    // EOCD
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Tiny HTTP/1.1 test server supporting GET and PUT (for both archive fetches and bazel-remote HTTP cache).
struct TestHttpServer {
    url: String,
    store: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
    requests: Arc<AtomicUsize>,
    _handle: tokio::task::JoinHandle<()>,
}

impl TestHttpServer {
    async fn start(validate_cas_sha256: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let store: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let requests = Arc::new(AtomicUsize::new(0));
        let store_bg = Arc::clone(&store);
        let req_bg = Arc::clone(&requests);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let store = Arc::clone(&store_bg);
                let requests = Arc::clone(&req_bg);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let Ok(n) = sock.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let header_text = String::from_utf8_lossy(&buf[..header_end]);
                    let mut lines = header_text.lines();
                    let req_line = lines.next().unwrap_or("");
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET").to_string();
                    let path = parts.next().unwrap_or("/").to_string();
                    let mut content_len = 0usize;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body = buf[header_end..].to_vec();
                    while body.len() < content_len {
                        let Ok(n) = sock.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        body.extend_from_slice(&tmp[..n]);
                    }
                    body.truncate(content_len);
                    requests.fetch_add(1, Ordering::Relaxed);

                    match method.as_str() {
                        "GET" => {
                            let found = store.lock().get(&path).cloned();
                            match found {
                                Some(data) => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        data.len()
                                    );
                                    let _ = sock.write_all(hdr.as_bytes()).await;
                                    let _ = sock.write_all(&data).await;
                                }
                                None => {
                                    let _ = sock
                                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                        .await;
                                }
                            }
                        }
                        "PUT" => {
                            if validate_cas_sha256
                                && let Some(hex_hash) = path.strip_prefix("/cas/")
                                && Sha256Hash::bytes(&body).to_hex() != hex_hash
                            {
                                let _ = sock
                                    .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                    .await;
                                return;
                            }
                            store.lock().insert(path, body);
                            let _ = sock
                                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                        }
                        _ => {
                            let _ = sock
                                .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                        }
                    }
                });
            }
        });

        Self {
            url: format!("http://{addr}"),
            store,
            requests,
            _handle: handle,
        }
    }

    fn serve(&self, path: &str, data: Vec<u8>) {
        self.store.lock().insert(path.to_string(), data);
    }

    fn request_count(&self) -> usize {
        self.requests.load(Ordering::Relaxed)
    }
}

// =========================================================================
// 1. Starlark BUILD.hi & @std//rules:hi.bzl tests
// =========================================================================

#[test]
fn test_starlark_build_rules_and_prelude() {
    let dir = TempDir::new().unwrap();
    write_tree(
        dir.path(),
        &[(
            "BUILD.hi",
            r#"load("@std//rules:hi.bzl", "hi_library", "hi_binary", "hi_test")

hi_library(
    name = "search",
    srcs = ["search.hi"],
    solver = "both",
    budgets = {"size": "64KiB"},
)

hi_binary(
    name = "tool",
    srcs = ["main.hi"],
    deps = [":search"],
    opt = 4,
    solver = "kernel",
    link = ["helper.o"],
)

hi_test(
    name = "tool_test",
    srcs = ["test.hi"],
    deps = [":search"],
    opt = 2,
)

action(
    name = "gen",
    srcs = ["in.txt"],
    outs = ["out.txt"],
    cmd = ["cp", "in.txt", "out.txt"],
    env = {"FOO": "bar"},
)
"#,
        )],
    );

    let cfg = load_config(&dir.path().join("BUILD.hi"), None).unwrap();
    assert_eq!(cfg.names(), vec!["gen", "search", "tool", "tool_test"]);
    let search = &cfg.rules["search"];
    assert_eq!(search.kind, "hi_library");
    assert_eq!(search.budgets.get("size").map(String::as_str), Some("64KiB"));
    let tool = &cfg.rules["tool"];
    assert_eq!(tool.kind, "hi_binary");
    assert_eq!(tool.opt, 4);
    assert_eq!(tool.link, vec!["helper.o"]);
    let gen_rule = &cfg.rules["gen"];
    assert_eq!(gen_rule.kind, "action");
    assert_eq!(gen_rule.env.get("FOO").map(String::as_str), Some("bar"));
    assert_eq!(parse_size("64KiB").unwrap(), 65536);
}

#[test]
fn test_starlark_loads_visibility_cycles_and_escapes() {
    let root = TempDir::new().unwrap();
    let ws = root.path().join("ws");
    let geom = root.path().join("geom");

    write_tree(
        &ws,
        &[
            (
                "hi.pkg",
                r#"package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
"#,
            ),
            (
                "sub/local.bzl",
                r#"def make_copy(name, src, dst):
    return {"name": name, "srcs": [src], "outs": [dst]}
"#,
            ),
            (
                "BUILD.hi",
                r#"load("@geom//rules:defs.bzl", "geom_binary")
load("//sub:local.bzl", "make_copy")

geom_binary(name = "app_bin", srcs = ["main.hi"])
spec = make_copy("c", "a.txt", "b.txt")
action(name = spec["name"], srcs = spec["srcs"], outs = spec["outs"], cmd = ["cp", "a.txt", "b.txt"])
"#,
            ),
        ],
    );
    write_tree(
        &geom,
        &[
            ("hi.pkg", "package(name = \"geom\", version = \"1.0.0\")\n"),
            (
                "rules/defs.bzl",
                r#"load("@std//rules:hi.bzl", "hi_binary")

def geom_binary(name, srcs):
    hi_binary(name = name, srcs = srcs, opt = 1, solver = "kernel")
"#,
            ),
        ],
    );

    let cas = Cas::open(root.path().join("cas")).unwrap();
    let graph = resolve(&ws, cas.blobs(), &[], true).unwrap();
    let cfg = load_config(&ws.join("BUILD.hi"), Some(&graph)).unwrap();
    assert_eq!(cfg.names(), vec!["app_bin", "c"]);
    assert_eq!(cfg.rules["app_bin"].opt, 1);

    // Cycle detection
    let cyc_dir = TempDir::new().unwrap();
    write_tree(
        cyc_dir.path(),
        &[
            ("a.bzl", "load(\"b.bzl\", \"x\")\ny = x\n"),
            ("b.bzl", "load(\"a.bzl\", \"y\")\nx = y\n"),
            ("BUILD.hi", "load(\"a.bzl\", \"y\")\n"),
        ],
    );
    let err = load_config(&cyc_dir.path().join("BUILD.hi"), None).unwrap_err();
    assert!(
        err.to_string().contains("load cycle"),
        "expected cycle error, got: {err}"
    );

    // Path escape prevention
    let esc_dir = TempDir::new().unwrap();
    write_tree(
        esc_dir.path(),
        &[("BUILD.hi", "load(\"//../outside.bzl\", \"x\")\n")],
    );
    let err = load_config(&esc_dir.path().join("BUILD.hi"), None).unwrap_err();
    assert!(
        err.to_string().contains("leaves its repository"),
        "expected escape error, got: {err}"
    );

    // Unrequired repository visibility check
    let vis_dir = TempDir::new().unwrap();
    write_tree(
        vis_dir.path(),
        &[("BUILD.hi", "load(\"@secret//rules:defs.bzl\", \"x\")\n")],
    );
    let err = load_config(&vis_dir.path().join("BUILD.hi"), Some(&graph)).unwrap_err();
    assert!(
        err.to_string().contains("unknown repository @secret"),
        "expected visibility error, got: {err}"
    );

    // hi.pkg forbids load()
    let err = parse_manifest(
        "hi.pkg",
        b"load(\"@std//rules:hi.bzl\", \"hi_binary\")\npackage(name = \"a\", version = \"1.0.0\")\n",
    )
    .unwrap_err();
    assert!(err.to_string().contains("load"), "got: {err}");
}

// =========================================================================
// 2. Package Manager, SemVer 2.0.0, MVS, Fetchers, Tamper Detection & hi.lock v2
// =========================================================================

#[test]
fn test_semver_parsing_and_compatibility() {
    let v100_alpha = Version::parse("1.0.0-alpha").unwrap();
    let v100_alpha1 = Version::parse("1.0.0-alpha.1").unwrap();
    let v100_beta = Version::parse("1.0.0-beta").unwrap();
    let v100 = Version::parse("1.0.0").unwrap();
    let v130 = Version::parse("1.3.0").unwrap();
    let v200 = Version::parse("2.0.0").unwrap();
    let v020 = Version::parse("0.2.0").unwrap();
    let v025 = Version::parse("0.2.5").unwrap();
    let v030 = Version::parse("0.3.0").unwrap();

    assert!(v100_alpha < v100_alpha1);
    assert!(v100_alpha1 < v100_beta);
    assert!(v100_beta < v100);
    assert!(v100.compatible(&v130));
    assert!(!v100.compatible(&v200));
    assert!(v020.compatible(&v025));
    assert!(!v020.compatible(&v030));

    assert!(Version::parse("01.0.0").is_err());
    assert!(Version::parse("1.0.0-01").is_err());
    assert!(Version::parse("1.0").is_err());
}

#[test]
fn test_mvs_resolution_pruning_conflicts_and_namespaces() {
    let pkg = |name: &str, ver: &str, reqs: &[&str]| -> Vec<(String, String)> {
        let mut m = format!("package(name = {name:?}, version = {ver:?})\n");
        for r in reqs {
            m.push_str(r);
            m.push('\n');
        }
        vec![
            ("hi.pkg".to_string(), m),
            (
                format!("{name}/lib.hi"),
                format!("module {name}::lib where\n  total fn one : Int\n    = 1\n"),
            ),
        ]
    };

    let build_layout = |b_req_c: &str| -> TempDir {
        let root = TempDir::new().unwrap();
        let write_pkg = |sub: &str, files: Vec<(String, String)>| {
            let refs: Vec<(&str, &str)> = files
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            write_tree(&root.path().join(sub), &refs);
        };
        write_tree(
            &root.path().join("ws"),
            &[(
                "hi.pkg",
                r#"package(name = "app", version = "1.0.0")
require(name = "a", version = "1.0.0", path = "../a")
require(name = "b", version = "1.0.0", path = "../b")
"#,
            )],
        );
        write_pkg(
            "a",
            pkg(
                "a",
                "1.0.0",
                &[r#"require(name = "c", version = "1.1.0", path = "../c11")"#],
            ),
        );
        write_pkg("b", pkg("b", "1.0.0", &[b_req_c]));
        // c11 requires `oldonly`, which c13 does NOT require -> must be pruned!
        write_pkg(
            "c11",
            pkg(
                "c",
                "1.1.0",
                &[r#"require(name = "oldonly", version = "1.0.0", path = "../oldonly")"#],
            ),
        );
        write_pkg("oldonly", pkg("oldonly", "1.0.0", &[]));
        write_pkg("c13", pkg("c", "1.3.0", &[]));
        write_pkg("c20", pkg("c", "2.0.0", &[]));
        root
    };

    let cas = Cas::open(TempDir::new().unwrap().path()).unwrap();
    let layout = build_layout(r#"require(name = "c", version = "1.3.0", path = "../c13")"#);
    let g = resolve(&layout.path().join("ws"), cas.blobs(), &[], true).unwrap();

    assert_eq!(g.selected["c"].version.to_string(), "1.3.0");
    assert!(
        !g.selected.contains_key("oldonly"),
        "superseded dependency oldonly must be pruned"
    );

    let pins_str: Vec<String> = g
        .pins()
        .iter()
        .map(|p| format!("{}@{}:{}", p.name, p.version, p.selected))
        .collect();
    assert_eq!(
        pins_str.join(" "),
        "a@1.0.0:true b@1.0.0:true c@1.1.0:false c@1.3.0:true"
    );

    // Namespace & visibility enforcement
    let mut bad_imp = BTreeMap::new();
    bad_imp.insert(
        "m.hi".to_string(),
        b"module app::m where\n  import c::lib\n".to_vec(),
    );
    let err = g.workspace_imports(&bad_imp).unwrap_err();
    assert!(err.to_string().contains("does not require package c"));

    let mut bad_ns = BTreeMap::new();
    bad_ns.insert("m.hi".to_string(), b"module a::m where\n".to_vec());
    let err = g.workspace_imports(&bad_ns).unwrap_err();
    assert!(err.to_string().contains("belongs to package a"));

    // Incompatible major version rejection
    let conflict = build_layout(r#"require(name = "c", version = "2.0.0", path = "../c20")"#);
    let err = resolve(&conflict.path().join("ws"), cas.blobs(), &[], true).unwrap_err();
    assert!(
        err.to_string().contains("incompatible versions"),
        "expected incompatible versions error, got: {err}"
    );

    // Lockfile v2 round-trip + tamper rejection
    let lock_path = layout.path().join("ws").join(LOCK_FILE);
    let lock = Lockfile {
        version: LOCK_VERSION,
        packages: g.pins(),
        sources: BTreeMap::new(),
        tools: BTreeMap::new(),
        solvers: Vec::new(),
        targets: vec!["x86_64-unknown-linux-gnu".to_string()],
        law_set: Hash::bytes(b"std"),
        actions: BTreeMap::new(),
    };
    write_lockfile(&lock_path, &lock).unwrap();
    assert_eq!(read_lockfile(&lock_path).unwrap(), lock);
    assert_eq!(read_pins(&lock_path, false).unwrap(), g.pins());
    verify_lockfile(&lock_path, &lock).unwrap();

    let mut altered = lock.clone();
    altered.targets.push("aarch64-unknown-linux-gnu".to_string());
    assert!(verify_lockfile(&lock_path, &altered).is_err());
}

#[test]
fn test_archive_fetch_zip_tar_tamper_and_offline_discovery() {
    // Also verify ZIP extraction directly.
    let zip_bytes = make_zip(&[
        ("pkg-1.0/hi.pkg", b"package(name = \"z\", version = \"1.0.0\")\n"),
        ("pkg-1.0/z/a.hi", b"module z::a where\n"),
    ]);
    let extracted = extract_archive(&zip_bytes).unwrap();
    assert_eq!(extracted.len(), 2);
    assert!(extracted.contains_key("pkg-1.0/hi.pkg"));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let srv = rt.block_on(TestHttpServer::start(false));

    let util_files = [
        ("hi.pkg", "package(name = \"util\", version = \"1.1.0\")\n"),
        (
            "util/math.hi",
            "module util::math where\n  total fn mul (a : Int) (b : Int) : Int\n    = a * b\n",
        ),
    ];
    let archive = make_tar_gz("util-1.1.0", &util_files);
    let sha = Sha256Hash::bytes(&archive).to_hex();
    srv.serve("/util-1.1.0.tar.gz", archive.clone());

    let root = TempDir::new().unwrap();
    let ws = root.path().join("ws");
    write_tree(
        &ws,
        &[
            (
                "hi.pkg",
                r#"package(name = "app", version = "0.1.0")
require(name = "geom", version = "1.0.0", path = "../geom")
workspace(cache = "../shared_cache")
"#,
            ),
            (
                "app/main.hi",
                "module app::main where\n  import geom::shapes\n\n  total fn main : Int\n    = geom::shapes::area 3 4\n",
            ),
        ],
    );
    write_tree(
        &root.path().join("geom"),
        &[
            (
                "hi.pkg",
                &format!(
                    "package(name = \"geom\", version = \"1.0.0\")\nrequire(name = \"util\", version = \"1.1.0\", url = \"{}/util-1.1.0.tar.gz\", sha256 = \"{sha}\", strip_prefix = \"util-1.1.0\")\n",
                    srv.url
                ),
            ),
            (
                "geom/shapes.hi",
                "module geom::shapes where\n  import util::math\n\n  total fn area (w : Int) (h : Int) : Int\n    = util::math::mul w h + 1\n",
            ),
        ],
    );

    let configured_cache = cache_path(&ws).unwrap();
    assert_eq!(configured_cache, root.path().join("shared_cache"));
    assert!(!ws.join(DEFAULT_CACHE).exists());

    // Offline discovery before vendoring must fail naming hibuild and make 0 HTTP calls.
    let err = discover(&ws.join("app/main.hi")).unwrap_err();
    assert!(err.to_string().contains("run hibuild"));
    assert_eq!(srv.request_count(), 0);

    // Online resolve fetches once and vendors into configured cache.
    let store = store_for_cache(&configured_cache);
    let g = resolve(&ws, &store, &[], true).unwrap();
    assert_eq!(srv.request_count(), 1);

    let lock = serde_json::json!({
        "version": LOCK_VERSION,
        "packages": g.pins(),
    });
    fs::write(ws.join(LOCK_FILE), serde_json::to_vec(&lock).unwrap()).unwrap();

    // Offline discovery now succeeds with 0 additional HTTP fetches.
    let discovered = discover(&ws.join("app/main.hi")).unwrap().unwrap();
    assert_eq!(discovered.dir, ws);
    assert_eq!(srv.request_count(), 1);
    let roots = discovered.graph.roots();
    let (data, vname) = roots["util"].read_file("util", "util/math.hi").unwrap();
    assert_eq!(String::from_utf8(data).unwrap(), util_files[1].1);
    assert_eq!(vname, "@util//util/math.hi");

    // Tampered archive fails SHA-256 verification.
    let bad_archive = make_tar_gz(
        "util-1.1.0",
        &[
            ("hi.pkg", "package(name = \"util\", version = \"1.1.0\")\n"),
            ("util/math.hi", "module util::math where\n"),
        ],
    );
    srv.serve("/util-1.1.0.tar.gz", bad_archive);
    let fresh_store = store_for_cache(TempDir::new().unwrap().path());
    let err = resolve(&ws, &fresh_store, &g.pins(), true).unwrap_err();
    assert!(err.to_string().contains("SHA-256"), "got: {err}");
    srv.serve("/util-1.1.0.tar.gz", archive);

    // Tampered hi.lock pin fails tree digest verification.
    let mut bad_pins = g.pins();
    for p in &mut bad_pins {
        if p.name == "util" {
            p.digest = Hash::bytes(b"tampered tree");
        }
    }
    let err = resolve(&ws, &fresh_store, &bad_pins, true).unwrap_err();
    assert!(err.to_string().contains("hi.lock pins"), "got: {err}");
}

#[test]
fn test_git_fetcher_pinned_commit() {
    if Command::new("git").arg("--version").output().is_err() {
        return;
    }
    let root = TempDir::new().unwrap();
    let repo = root.path().join("repo");
    write_tree(
        &repo,
        &[
            ("hi.pkg", "package(name = \"bits\", version = \"0.2.0\")\n"),
            (
                "bits/ops.hi",
                "module bits::ops where\n  total fn low (x : Int) : Int\n    = x\n",
            ),
        ],
    );
    let run_git = |args: &[&str]| -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    run_git(&["init", "-q"]);
    run_git(&["add", "."]);
    run_git(&["commit", "-q", "-m", "bits 0.2.0"]);
    let commit = run_git(&["rev-parse", "HEAD"]);

    let ws = root.path().join("ws");
    write_tree(
        &ws,
        &[(
            "hi.pkg",
            &format!(
                "package(name = \"app\", version = \"1.0.0\")\nrequire(name = \"bits\", version = \"0.2.0\", git = \"file://{}\", commit = \"{commit}\")\n",
                repo.display()
            ),
        )],
    );
    let store = store_for_cache(TempDir::new().unwrap().path());
    let g = resolve(&ws, &store, &[], true).unwrap();
    let bits = &g.selected["bits"];
    assert_eq!(bits.version.to_string(), "0.2.0");
    assert!(bits.files.contains_key("bits/ops.hi"));

    // Refetch into a fresh CAS with pins produces the exact same tree digest.
    let fresh = store_for_cache(TempDir::new().unwrap().path());
    let again = resolve(&ws, &fresh, &g.pins(), true).unwrap();
    assert_eq!(again.selected["bits"].digest, bits.digest);
}

// =========================================================================
// 3. Zstd CAS Atomic Write, Mode 0444 & Corruption Detection
// =========================================================================

#[test]
fn test_zstd_cas_atomic_write_and_corruption_detection() {
    let dir = TempDir::new().unwrap();
    let cas = Cas::open(dir.path()).unwrap();

    let payload = b"hermetic content-addressed payload\n";
    let h = cas.put(payload).unwrap();
    assert!(cas.has(h).unwrap());

    let blob_path = cas.blobs().blob_path(h);
    assert!(blob_path.ends_with(format!("{}.zst", h.to_hex())));
    let mode = fs::metadata(&blob_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o444, "CAS blobs must be mode 0444");
    assert_eq!(cas.get(h).unwrap().unwrap(), payload);

    // Action cache round-trip
    let rec = ActionRecord {
        outputs: vec![OutputFile {
            path: "out.bin".to_string(),
            digest: h,
            size: payload.len() as i64,
            executable: true,
        }],
        solvers: vec!["kernel".to_string()],
    };
    let key = Hash::bytes(b"action-key-1");
    cas.put_action(key, &rec).unwrap();
    assert_eq!(cas.get_action(key).unwrap().unwrap(), rec);

    // Replace stored blob with another valid zstd stream -> re-hash must catch corruption!
    let other_zst = zstd::bulk::compress(b"corrupted contents", 3).unwrap();
    fs::set_permissions(&blob_path, fs::Permissions::from_mode(0o644)).unwrap();
    fs::write(&blob_path, other_zst).unwrap();
    let err = cas.get(h).unwrap_err();
    assert!(
        matches!(err, BuildError::CasCorrupt { .. }),
        "expected CasCorrupt, got: {err:?}"
    );
}

#[test]
fn test_action_key_sensitivity_and_location_invariance() {
    let mut k = KeyMaterial {
        inputs: BTreeMap::from([("a.hi".to_string(), Hash::bytes(b"a"))]),
        outputs: vec!["a".to_string()],
        tools: BTreeMap::from([("hic".to_string(), Hash::bytes(b"hic"))]),
        env: BTreeMap::new(),
        platform: Platform {
            target: "x86_64-unknown-linux-gnu".to_string(),
            cpu: vec!["avx2".to_string()],
        },
        flags: BTreeMap::from([("opt".to_string(), serde_json::json!(4))]),
    };
    let (h1, blob1) = action_key(&k);
    let (h1_again, blob1_again) = action_key(&k);
    assert_eq!(h1, h1_again);
    assert_eq!(blob1, blob1_again);

    k.platform.cpu.clear();
    let (h2, _) = action_key(&k);
    assert_ne!(h1, h2, "CPU features must affect the action key");
}

// =========================================================================
// 4. Rayon DAG Build Scheduler, Caching, Dry Run & Linux Sandbox Isolation
// =========================================================================

#[test]
fn test_dag_parallel_execution_caching_dry_run_and_lockfile() {
    let ws = TempDir::new().unwrap();
    write_tree(
        ws.path(),
        &[
            ("seed.txt", "hello"),
            (
                "BUILD.hi",
                r#"action(
    name = "left",
    srcs = ["seed.txt"],
    outs = ["left.txt"],
    cmd = ["sh", "-c", "tr a-z A-Z < seed.txt > left.txt"],
)
action(
    name = "right",
    srcs = ["seed.txt"],
    outs = ["right.txt"],
    cmd = ["sh", "-c", "cat seed.txt seed.txt > right.txt"],
)
action(
    name = "join",
    srcs = ["left.txt", "right.txt"],
    outs = ["final.txt"],
    cmd = ["sh", "-c", "cat left.txt right.txt > final.txt"],
)
"#,
            ),
        ],
    );

    // Dry run on empty cache must return Err(DryRun).
    let dry_opts = Options {
        config_path: ws.path().join("BUILD.hi"),
        sandbox: "none".to_string(),
        dry_run: true,
        ..Options::default()
    };
    assert!(matches!(build(&dry_opts), Err(BuildError::DryRun)));

    // First build executes all 3 targets (left & right in parallel wave 1, join in wave 2).
    let opts = Options {
        config_path: ws.path().join("BUILD.hi"),
        sandbox: "none".to_string(),
        lock: true,
        plan_path: Some(ws.path().join("plan.json")),
        ..Options::default()
    };
    let rep1 = build(&opts).unwrap();
    assert_eq!(rep1.executed, 3);
    assert_eq!(rep1.cached, 0);
    assert_eq!(
        fs::read_to_string(ws.path().join("final.txt")).unwrap(),
        "HELLOhellohello"
    );
    assert!(ws.path().join("plan.json").exists());

    // Validate SLSA v1.1 provenance statements written for every action.
    for ar in &rep1.actions {
        let raw = fs::read(&ar.provenance).unwrap();
        let st: hi_manifest::Statement = serde_json::from_slice(&raw).unwrap();
        check_statement(&st).unwrap();
    }

    // Second build with verify_lock hits local cache on all 3 targets.
    let opts2 = Options {
        config_path: ws.path().join("BUILD.hi"),
        sandbox: "none".to_string(),
        verify_lock: true,
        ..Options::default()
    };
    let rep2 = build(&opts2).unwrap();
    assert_eq!(rep2.executed, 0);
    assert_eq!(rep2.cached, 3);

    // Cycle detection in resolve_graph.
    let cyc = TempDir::new().unwrap();
    write_tree(
        cyc.path(),
        &[(
            "BUILD.hi",
            r#"action(name = "a", deps = [":b"], outs = ["a.out"], cmd = ["true"])
action(name = "b", deps = [":a"], outs = ["b.out"], cmd = ["true"])
"#,
        )],
    );
    let cfg = load_config(&cyc.path().join("BUILD.hi"), None).unwrap();
    assert!(
        resolve_graph(&cfg)
            .unwrap_err()
            .to_string()
            .contains("dependency cycle")
    );
}

#[test]
fn test_linux_namespace_and_seccomp_sandbox_isolation() {
    if !user_namespaces_available() {
        return;
    }
    let ws = TempDir::new().unwrap();
    write_tree(
        ws.path(),
        &[
            ("input.txt", "declared\n"),
            ("secret.txt", "undeclared\n"),
            (
                "BUILD.hi",
                r#"action(
    name = "copy",
    srcs = ["input.txt"],
    outs = ["out.txt"],
    cmd = ["sh", "-c", "cat input.txt > out.txt"],
)
action(
    name = "leak",
    srcs = [],
    outs = ["leak.txt"],
    cmd = ["sh", "-c", "cat secret.txt > leak.txt"],
)
action(
    name = "net",
    srcs = [],
    outs = ["net.txt"],
    cmd = ["sh", "-c", "python3 -c 'import socket; socket.socket(socket.AF_INET, socket.SOCK_STREAM)' > net.txt 2>&1 || bash -c 'exec 3<>/dev/tcp/127.0.0.1/1' > net.txt 2>&1"],
)
"#,
            ),
        ],
    );

    // First verify declared copy succeeds in Linux sandbox and records sandbox enforcement in provenance.
    let copy_ws = TempDir::new().unwrap();
    write_tree(
        copy_ws.path(),
        &[
            ("input.txt", "declared\n"),
            ("secret.txt", "undeclared\n"),
            (
                "BUILD.hi",
                r#"action(
    name = "copy",
    srcs = ["input.txt"],
    outs = ["out.txt"],
    cmd = ["sh", "-c", "cat input.txt > out.txt"],
)
"#,
            ),
        ],
    );
    let rep = build(&Options {
        config_path: copy_ws.path().join("BUILD.hi"),
        sandbox: "linux".to_string(),
        ..Options::default()
    })
    .unwrap();
    assert_eq!(rep.executed, 1);
    assert_eq!(
        fs::read_to_string(copy_ws.path().join("out.txt")).unwrap(),
        "declared\n"
    );
    let prov = fs::read_to_string(&rep.actions[0].provenance).unwrap();
    assert!(prov.contains("\"name\": \"sandbox\""), "prov: {prov}");
    assert!(prov.contains("linux-namespaces"), "prov: {prov}");

    // Now verify undeclared file read and network socket fail under Linux sandbox!
    let err = build(&Options {
        config_path: ws.path().join("BUILD.hi"),
        sandbox: "linux".to_string(),
        ..Options::default()
    });
    assert!(
        err.is_err(),
        "undeclared read and AF_INET socket must fail in sandbox"
    );
    assert!(!ws.path().join("leak.txt").exists());
    assert!(!ws.path().join("net.txt").exists());
}

// =========================================================================
// 5. Persistent Worker Framing & Pool Tests
// =========================================================================

#[test]
fn test_worker_framing_oneshot_and_persistent_pool() {
    let req = WorkerRequest {
        source: b"module app where\n".to_vec(),
        source_path: "app.hi".to_string(),
        modules: BTreeMap::from([("app.hi".to_string(), b"module app where\n".to_vec())]),
        packages: BTreeMap::from([(
            "util".to_string(),
            BTreeMap::from([("util/m.hi".to_string(), b"module util::m where\n".to_vec())]),
        )]),
        target: "x86_64-unknown-linux-gnu".to_string(),
        target_cpu: "x86-64".to_string(),
        emit: "check".to_string(),
        opt: 4,
        solver: "kernel".to_string(),
        provenance: b"{}".to_vec(),
        link: vec![ForeignInput {
            name: "c.o".to_string(),
            data: vec![0x7f, b'E', b'L', b'F'],
        }],
    };
    let resp = WorkerResponse {
        output: b"ok-output".to_vec(),
        obligations: 3,
        proofs_erased: 2,
        passes: PassSummary {
            count: 5,
            transformed: 2,
            checked: 5,
            declined: 0,
            unverified: 0,
        },
        diagnostics: Vec::new(),
        solvers: vec!["kernel".to_string()],
        error: String::new(),
    };

    // Frame round-trip + clean EOF
    let mut wire = Vec::new();
    write_frame(&mut wire, &req).unwrap();
    write_frame(&mut wire, &resp).unwrap();
    let mut cur = Cursor::new(&wire);
    let got_req: WorkerRequest = read_frame(&mut cur).unwrap().unwrap();
    let got_resp: WorkerResponse = read_frame(&mut cur).unwrap().unwrap();
    let eof: Option<WorkerResponse> = read_frame(&mut cur).unwrap();
    assert_eq!(got_req, req);
    assert_eq!(got_resp, resp);
    assert!(eof.is_none());

    // Frame > MAX_FRAME rejected
    let huge_hdr = ((MAX_FRAME as u32) + 1).to_be_bytes();
    let mut bad_cur = Cursor::new(&huge_hdr[..]);
    assert!(read_frame::<_, WorkerResponse>(&mut bad_cur).is_err());

    // One-shot JSON helpers
    let tmp = TempDir::new().unwrap();
    let req_path = tmp.path().join("request.json");
    let resp_path = tmp.path().join("response.json");
    write_request_file(&req_path, &req).unwrap();
    write_response_file(&resp_path, &resp).unwrap();
    assert_eq!(read_request_file(&req_path).unwrap(), req);
    assert_eq!(read_response_file(&resp_path).unwrap(), resp);

    // Persistent worker pool test using a mock python3 worker if available
    if Command::new("python3").arg("--version").output().is_ok() {
        let script = tmp.path().join("mock-hic");
        fs::write(
            &script,
            r#"#!/usr/bin/env python3
import base64, json, os, struct, sys
pid = str(os.getpid()).encode()
while True:
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(sys.stdin.buffer.read(n))
    resp = {
        "output": base64.b64encode(pid + b":" + req["sourcePath"].encode()).decode(),
        "obligations": 1,
        "proofsErased": 0,
        "passes": {},
        "diagnostics": [],
        "solvers": ["kernel"],
    }
    payload = json.dumps(resp).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(payload)) + payload)
    sys.stdout.buffer.flush()
"#,
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let pool = WorkerPool::new();
        let key = WorkerKey {
            hic_digest: Hash::bytes(b"mock-hic"),
            target: "x86_64-unknown-linux-gnu".to_string(),
            cpu: vec![],
        };
        let (r1, enf1) = pool.compile(key.clone(), &script, "none", &req).unwrap();
        assert_eq!(enf1.env, vec!["PATH".to_string()]);
        let mut req2 = req.clone();
        req2.source_path = "second.hi".to_string();
        let (r2, _) = pool.compile(key, &script, "none", &req2).unwrap();

        // Both sequential responses reused the exact same persistent worker PID!
        let out1 = String::from_utf8(r1.output).unwrap();
        let out2 = String::from_utf8(r2.output).unwrap();
        let (pid1, path1) = out1.split_once(':').unwrap();
        let (pid2, path2) = out2.split_once(':').unwrap();
        assert_eq!(pid1, pid2);
        assert_eq!(path1, "app.hi");
        assert_eq!(path2, "second.hi");
        pool.stop_all().unwrap();
    }
}

// =========================================================================
// 6. REAPI v2 In-Process Tonic Server <-> Client & Bazel-Remote HTTP Cache
// =========================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_reapi_v2_server_client_cas_ac_bytestream_and_execute() {
    let srv_root = TempDir::new().unwrap();
    let srv = Arc::new(ReapiServer::new("test-worker", srv_root.path(), None, "none").unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_bg = Arc::clone(&srv);
    let server_task = tokio::spawn(async move {
        let _ = srv_bg.serve_incoming(listener).await;
    });

    let endpoint = format!("grpc://{addr}");
    let client = RemoteClient::connect(&endpoint).await.unwrap();
    client.check_capabilities(true).await.unwrap();

    // 1. ActionCache + CAS dual-hash round-trip including a > 1 MiB blob (exercises ByteStream!).
    let small_blob = b"small-output".to_vec();
    let large_blob = vec![0x5Au8; (1 << 20) + 137];
    let h_small = Hash::bytes(&small_blob);
    let h_large = Hash::bytes(&large_blob);
    let rec = ActionRecord {
        outputs: vec![
            OutputFile {
                path: "small.bin".to_string(),
                digest: h_small,
                size: small_blob.len() as i64,
                executable: false,
            },
            OutputFile {
                path: "large.bin".to_string(),
                digest: h_large,
                size: large_blob.len() as i64,
                executable: true,
            },
        ],
        solvers: vec!["kernel".to_string()],
    };
    let key_blob = b"canonical-action-key-cbor";
    let key = Hash::bytes(key_blob);
    let mut local_blobs = BTreeMap::new();
    local_blobs.insert(h_small, small_blob.clone());
    local_blobs.insert(h_large, large_blob.clone());

    assert!(
        client
            .get_action(key, key_blob, |_| Ok(false))
            .await
            .unwrap()
            .is_none()
    );
    client
        .put_action(key, key_blob, &rec, &local_blobs)
        .await
        .unwrap();
    let (got_rec, got_blobs) = client
        .get_action(key, key_blob, |_| Ok(false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(got_rec.solvers, vec!["kernel"]);
    assert_eq!(got_blobs[&h_small], small_blob);
    assert_eq!(got_blobs[&h_large], large_blob);

    // 2. REAPI Execute with working directory, valid input symlink, OutputFile, OutputSymlink, and OutputDirectory (Tree).
    let script = [
        "mkdir -p out/sub",
        "cat ../src/link > out/sub/copy.txt",
        "printf '#!/bin/sh\\n' > out/run.sh",
        "chmod +x out/run.sh",
        "ln -s sub/copy.txt out/alias",
        "pwd > single.txt",
        "ln -s single.txt lone",
    ]
    .join(" && ");

    let mut blobs = WireBlobs::default();
    let mut inputs = BTreeMap::new();
    inputs.insert("src/data.txt".to_string(), b"payload".to_vec());
    inputs.insert("work/.keep".to_string(), Vec::new());
    let mut symlinks = BTreeMap::new();
    symlinks.insert("src/link".to_string(), "data.txt".to_string());
    let root_d = encode_input_tree(&inputs, &BTreeSet::new(), &symlinks, &mut blobs).unwrap();

    let cmd_d = blobs.add_proto(&ReapiCommand {
        arguments: vec!["sh".to_string(), "-c".to_string(), script],
        environment_variables: vec![EnvironmentVariable {
            name: "PATH".to_string(),
            value: "/usr/bin:/bin".to_string(),
        }],
        working_directory: "work".to_string(),
        output_paths: vec![
            "lone".to_string(),
            "missing".to_string(),
            "out".to_string(),
            "single.txt".to_string(),
        ],
        ..ReapiCommand::default()
    });
    let action_d = blobs.add_proto(&Action {
        command_digest: Some(cmd_d),
        input_root_digest: Some(root_d),
        do_not_cache: false,
        platform: None,
    });
    client.upload(&blobs).await.unwrap();

    let op = client
        .execute_raw(ExecuteRequest {
            instance_name: String::new(),
            skip_cache_lookup: false,
            action_digest: Some(action_d.clone()),
            digest_function: DIGEST_FUNCTION_SHA256,
        })
        .await
        .unwrap();
    let any = match op.result.unwrap() {
        operation::Result::Response(a) => a,
        operation::Result::Error(st) => panic!("execute failed: {}", st.message),
    };
    let exec_resp: ExecuteResponse = any.unpack().unwrap();
    let ar = exec_resp.result.unwrap();
    assert_eq!(ar.exit_code, 0);
    assert_eq!(ar.output_files.len(), 1);
    assert_eq!(ar.output_files[0].path, "single.txt");
    assert_eq!(ar.output_symlinks.len(), 1);
    assert_eq!(ar.output_symlinks[0].path, "lone");
    assert_eq!(ar.output_symlinks[0].target, "single.txt");
    assert_eq!(ar.output_directories.len(), 1);
    let od = &ar.output_directories[0];
    assert!(od.is_topologically_sorted);
    assert_eq!(od.path, "out");

    // Fetch and validate Tree + RootDirectoryDigest
    let (tree_h, tree_sz) = parse_wire_digest(od.tree_digest.as_ref()).unwrap();
    let (root_h, root_sz) = parse_wire_digest(od.root_directory_digest.as_ref()).unwrap();
    let fetched = client
        .fetch(BTreeMap::from([(tree_h, tree_sz), (root_h, root_sz)]))
        .await
        .unwrap();
    let tree = Tree::decode(fetched[&tree_h].as_slice()).unwrap();
    let stored_root = Directory::decode(fetched[&root_h].as_slice()).unwrap();
    assert_eq!(tree.root.as_ref().unwrap(), &stored_root);
    assert_eq!(tree.children.len(), 1);
    assert_eq!(srv.executed_count(), 1);

    // Second execute hits server ActionCache (executed_count remains 1).
    let op2 = client
        .execute_raw(ExecuteRequest {
            instance_name: String::new(),
            skip_cache_lookup: false,
            action_digest: Some(action_d),
            digest_function: DIGEST_FUNCTION_SHA256,
        })
        .await
        .unwrap();
    let any2 = match op2.result.unwrap() {
        operation::Result::Response(a) => a,
        operation::Result::Error(st) => panic!("cached execute failed: {}", st.message),
    };
    let exec_resp2: ExecuteResponse = any2.unpack().unwrap();
    assert!(exec_resp2.cached_result);
    assert_eq!(srv.executed_count(), 1);

    // 3. Escaping input symlinks MUST be rejected with InvalidArgument.
    for bad_target in ["/etc/passwd", "../../etc/passwd"] {
        let mut bad_blobs = WireBlobs::default();
        let bad_root = encode_input_tree(
            &BTreeMap::from([("a/b".to_string(), Vec::new())]),
            &BTreeSet::new(),
            &BTreeMap::from([("a/link".to_string(), bad_target.to_string())]),
            &mut bad_blobs,
        )
        .unwrap();
        let bad_cmd = bad_blobs.add_proto(&ReapiCommand {
            arguments: vec!["true".to_string()],
            ..ReapiCommand::default()
        });
        let bad_act = bad_blobs.add_proto(&Action {
            command_digest: Some(bad_cmd),
            input_root_digest: Some(bad_root),
            do_not_cache: false,
            platform: None,
        });
        client.upload(&bad_blobs).await.unwrap();
        let bad_op = client
            .execute_raw(ExecuteRequest {
                instance_name: String::new(),
                skip_cache_lookup: true,
                action_digest: Some(bad_act),
                digest_function: DIGEST_FUNCTION_SHA256,
            })
            .await
            .unwrap();
        match bad_op.result.unwrap() {
            operation::Result::Error(st) => {
                assert_eq!(st.code, tonic::Code::InvalidArgument as i32);
            }
            operation::Result::Response(_) => {
                panic!("escaping symlink {bad_target} should have been rejected");
            }
        }
    }

    // 4. Relocated workspace build gets 100% remote hits from the REAPI server!
    let build_files = [
        ("in.txt", "relocatable\n"),
        (
            "BUILD.hi",
            r#"action(name = "up", srcs = ["in.txt"], outs = ["out.txt"], cmd = ["sh", "-c", "tr a-z A-Z < in.txt > out.txt"])
"#,
        ),
    ];
    let ws_a = TempDir::new().unwrap();
    let ws_b = TempDir::new().unwrap();
    write_tree(ws_a.path(), &build_files);
    write_tree(ws_b.path(), &build_files);

    let ep_a = endpoint.clone();
    let path_a = ws_a.path().join("BUILD.hi");
    let rep_a = tokio::task::spawn_blocking(move || {
        build(&Options {
            config_path: path_a,
            remote: Some(ep_a),
            sandbox: "none".to_string(),
            ..Options::default()
        })
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(rep_a.executed, 1);

    let ep_b = endpoint.clone();
    let path_b = ws_b.path().join("BUILD.hi");
    let rep_b = tokio::task::spawn_blocking(move || {
        build(&Options {
            config_path: path_b,
            remote: Some(ep_b),
            sandbox: "none".to_string(),
            ..Options::default()
        })
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(rep_b.executed, 0);
    assert_eq!(rep_b.remote_hits, 1);
    assert_eq!(
        fs::read_to_string(ws_b.path().join("out.txt")).unwrap(),
        "RELOCATABLE\n"
    );

    server_task.abort();
}

#[test]
fn test_bazel_remote_http_cache_roundtrip() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let srv = rt.block_on(TestHttpServer::start(true));

    let files = [
        ("in.txt", "http-cached\n"),
        (
            "BUILD.hi",
            r#"action(name = "copy", srcs = ["in.txt"], outs = ["out.txt"], cmd = ["sh", "-c", "cat in.txt > out.txt"])
"#,
        ),
    ];
    let ws_a = TempDir::new().unwrap();
    let ws_b = TempDir::new().unwrap();
    write_tree(ws_a.path(), &files);
    write_tree(ws_b.path(), &files);

    let rep_a = build(&Options {
        config_path: ws_a.path().join("BUILD.hi"),
        remote: Some(srv.url.clone()),
        sandbox: "none".to_string(),
        ..Options::default()
    })
    .unwrap();
    assert_eq!(rep_a.executed, 1);

    let rep_b = build(&Options {
        config_path: ws_b.path().join("BUILD.hi"),
        remote: Some(srv.url.clone()),
        sandbox: "none".to_string(),
        ..Options::default()
    })
    .unwrap();
    assert_eq!(rep_b.executed, 0);
    assert_eq!(rep_b.remote_hits, 1);
    assert_eq!(
        fs::read_to_string(ws_b.path().join("out.txt")).unwrap(),
        "http-cached\n"
    );
}

// =========================================================================
// 7. Release Bundle, CycloneDX 1.5 SBOM & SLSA v1.1 Provenance
// =========================================================================

#[test]
fn test_release_bundle_build_verify_and_tamper_detection() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_tmp = TempDir::new().unwrap();
    let out_dir = out_tmp.path().join("release");

    let summary = build_release(&repo_root, &out_dir).unwrap();
    assert!(summary.reproducible);
    assert_eq!(summary.tool_count, 54);
    assert_eq!(discover_tools(&repo_root).len(), 54);
    assert!(!CLI_TOOL_NAMES.contains(&"hiboot"));
    assert!(summary.std_file_count >= 1);
    assert!(summary.repro_checks.len() >= 2);
    assert!(summary.repro_checks.iter().all(|c| c.identical));
    assert!(!summary.subjects.is_empty());

    for expected in [
        "SHA256SUMS",
        "BLAKE2BSUMS",
        "bin/hilang",
        "freestanding/uart.elf",
        "freestanding/uart.bin",
        "freestanding/uart.hex",
        "sbom.cdx.json",
        "provenance.slsa.json",
        "std-manifest.json",
        "repro-report.json",
    ] {
        assert!(out_dir.join(expected).is_file(), "missing {expected}");
    }
    for tool in CLI_TOOL_NAMES {
        let link = fs::read_link(out_dir.join("bin").join(tool)).unwrap();
        assert_eq!(link, Path::new("hilang"));
    }

    // Independent verification passes on untampered bundle (including strict
    // manifest verification and hi-emu boot of freestanding/uart.{elf,bin,hex}).
    verify_release(&out_dir).unwrap();

    // Removing a single CLI symlink must fail verify_release!
    let hic_link = out_dir.join("bin/hic");
    fs::remove_file(&hic_link).unwrap();
    assert!(
        verify_release(&out_dir).is_err(),
        "verify_release must reject a missing CLI tool symlink"
    );
    std::os::unix::fs::symlink("hilang", &hic_link).unwrap();
    verify_release(&out_dir).unwrap();

    // Corrupting a single byte of any bundled file must fail verify_release!
    let target = out_dir.join("std-manifest.json");
    let mut raw = fs::read(&target).unwrap();
    raw[0] ^= 0xff;
    fs::write(&target, raw).unwrap();
    assert!(
        verify_release(&out_dir).is_err(),
        "verify_release must reject a tampered bundle"
    );
}

// =========================================================================
// 8. Wave 2 Tests: CPU Profiles, Stdout Forwarding, Streaming REAPI,
//    Batch Chunking, Output Directories, Worker Pool Parallel/Recovery, HTTP
// =========================================================================

#[test]
fn test_cpu_profile_resolution_and_rejections() {
    // x86-64 profiles and +/- feature edits
    let (t, feats, spec) = resolve_target("x86_64-unknown-linux-gnu", "x86-64").unwrap();
    assert_eq!(t, "x86_64-unknown-linux-gnu");
    assert!(feats.is_empty());
    assert_eq!(spec, "x86-64");

    let (_, feats_v2, spec_v2) = resolve_target("x86_64-unknown-linux-gnu", "x86-64-v2").unwrap();
    assert_eq!(feats_v2, vec!["popcnt"]);
    assert_eq!(spec_v2, "x86-64,+popcnt");

    let (_, feats_v3, spec_v3) = resolve_target("x86_64-unknown-linux-gnu", "x86-64-v3").unwrap();
    assert_eq!(feats_v3, vec!["popcnt", "lzcnt", "bmi1", "bmi2", "avx2"]);
    assert_eq!(spec_v3, "x86-64,+popcnt,+lzcnt,+bmi1,+bmi2,+avx2");

    // -feat edit produces canonical feature set equivalent to building up with +feat
    let (_, feats_minus, spec_minus) =
        resolve_target("x86_64-unknown-linux-gnu", "x86-64-v3,-avx2").unwrap();
    let (_, feats_plus, spec_plus) =
        resolve_target("x86_64-unknown-linux-gnu", "x86-64-v2,+lzcnt,+bmi1,+bmi2").unwrap();
    assert_eq!(feats_minus, feats_plus);
    assert_eq!(spec_minus, spec_plus);

    // AArch64 and RISC-V profiles
    let (_, a_feats, a_spec) = resolve_target("aarch64-unknown-linux-gnu", "armv8.1-a").unwrap();
    assert_eq!(a_feats, vec!["lse"]);
    assert_eq!(a_spec, "armv8-a,+lse");

    let (_, r_feats, r_spec) = resolve_target("riscv64-unknown-none-elf", "rva22u64").unwrap();
    assert_eq!(r_feats, vec!["zba", "zbb", "zicbop"]);
    assert_eq!(r_spec, "rv64gc,+zba,+zbb,+zicbop");

    // `native` on host Linux reads `/proc/cpuinfo` cleanly
    let (host_t, _host_feats, host_spec) = resolve_target("", "native").unwrap();
    assert_eq!(host_t, host_triple());
    assert!(!host_spec.is_empty());

    // Fixed-feature targets (Wasm / eBPF)
    let (wt, wf, ws) = resolve_target("wasm32-wasi-threads", "").unwrap();
    assert_eq!(wt, "wasm32-wasi-threads");
    assert_eq!(wf, vec!["threads"]);
    assert_eq!(ws, "");

    let (bt, bf, bs) = resolve_target("bpfel-unknown-none", "").unwrap();
    assert_eq!(bt, "bpfel-unknown-none");
    assert!(bf.is_empty());
    assert_eq!(bs, "");

    // Invalid rejections: unknown target, unknown profile, --target-cpu on Wasm/eBPF,
    // native on freestanding/cross target, wrong-arch feature.
    assert!(resolve_target("mips64-unknown-linux-gnu", "x86-64").is_err());
    assert!(resolve_target("x86_64-unknown-linux-gnu", "x86-64-v9").is_err());
    assert!(resolve_target("x86_64-unknown-linux-gnu", "x86-64,+lse").is_err());
    assert!(resolve_target("wasm32-wasi", "x86-64").is_err());
    assert!(resolve_target("bpfel-unknown-none", "x86-64").is_err());
    assert!(resolve_target("x86_64-unknown-none-elf", "native").is_err());
    assert!(resolve_target("x86_64-unknown-none-elf", "").is_err());
}

#[test]
fn test_execute_command_forwards_stdout() {
    let ws = TempDir::new().unwrap();
    write_tree(
        ws.path(),
        &[
            ("in.txt", "hello-action-stdout\n"),
            (
                "BUILD.hi",
                r#"action(
    name = "emit",
    srcs = ["in.txt"],
    outs = ["out.txt"],
    cmd = ["sh", "-c", "cat in.txt && cp in.txt out.txt"],
)
"#,
            ),
        ],
    );
    let captured: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let sink: Arc<Mutex<dyn Write + Send>> = captured.clone();
    let rep = build_with_stdout(
        &Options {
            config_path: ws.path().join("BUILD.hi"),
            sandbox: "none".to_string(),
            ..Options::default()
        },
        Some(sink),
    )
    .unwrap();
    assert_eq!(rep.executed, 1);
    let text = String::from_utf8(captured.lock().clone()).unwrap();
    assert_eq!(text, "hello-action-stdout\n");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_reapi_streaming_execute_wait_batch_chunking_and_output_dirs() {
    let srv_root = TempDir::new().unwrap();
    let srv = Arc::new(ReapiServer::new("test-stream", srv_root.path(), None, "none").unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("grpc://{addr}");
    let srv_bg = Arc::clone(&srv);
    let server_task = tokio::spawn(async move {
        let _ = srv_bg.serve_incoming(listener).await;
    });

    let client = RemoteClient::connect(&endpoint).await.unwrap();
    client.check_capabilities(true).await.unwrap();
    assert_eq!(client.max_batch_bytes(), 4 << 20);

    // 1. Batch chunking: cap max_batch_bytes to 256 and upload+fetch 10 blobs of 100 bytes each.
    client.set_max_batch_bytes(256);
    let mut blobs = WireBlobs::default();
    let mut want = BTreeMap::new();
    for i in 0..10u8 {
        let payload = vec![i.wrapping_add(0x41); 100];
        let d = blobs.add(payload.clone());
        let (h, sz) = parse_wire_digest(Some(&d)).unwrap();
        want.insert(h, sz);
    }
    client.upload(&blobs).await.unwrap();
    let fetched = client.fetch(want).await.unwrap();
    assert_eq!(fetched.len(), 10);
    for (h, orig) in &blobs.map {
        assert_eq!(&fetched[h], orig);
    }
    client.set_max_batch_bytes(4 << 20);

    // 2. Streaming Execute returns initial `done=false` BEFORE the command finishes,
    //    and concurrent WaitExecution awaits the in-flight operation until completion.
    let mut slow_blobs = WireBlobs::default();
    let root_d =
        encode_input_tree(&BTreeMap::new(), &BTreeSet::new(), &BTreeMap::new(), &mut slow_blobs)
            .unwrap();
    let cmd_d = slow_blobs.add_proto(&ReapiCommand {
        arguments: vec![
            "sh".to_string(),
            "-c".to_string(),
            "sleep 0.35 && echo done > res.txt".to_string(),
        ],
        environment_variables: vec![EnvironmentVariable {
            name: "PATH".to_string(),
            value: "/usr/bin:/bin".to_string(),
        }],
        output_paths: vec!["res.txt".to_string()],
        ..ReapiCommand::default()
    });
    let action_d = slow_blobs.add_proto(&Action {
        command_digest: Some(cmd_d),
        input_root_digest: Some(root_d),
        do_not_cache: true,
        platform: None,
    });
    client.upload(&slow_blobs).await.unwrap();

    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut exec_grpc = tonic::client::Grpc::new(channel.clone());
    exec_grpc.ready().await.unwrap();
    let t0 = Instant::now();
    let mut exec_stream = exec_grpc
        .server_streaming(
            tonic::Request::new(ExecuteRequest {
                instance_name: String::new(),
                skip_cache_lookup: true,
                action_digest: Some(action_d),
                digest_function: DIGEST_FUNCTION_SHA256,
            }),
            http::uri::PathAndQuery::from_static(paths::EXECUTE),
            ProstCodec::<ExecuteRequest, Operation>::default(),
        )
        .await
        .unwrap()
        .into_inner();

    let first_op = exec_stream.next().await.unwrap().unwrap();
    let first_elapsed = t0.elapsed();
    assert!(!first_op.done, "first streamed Operation must be in-flight (done=false)");
    assert!(
        first_elapsed < Duration::from_millis(250),
        "started Operation should stream immediately before 350ms command completes (took {first_elapsed:?})"
    );
    let op_name = first_op.name.clone();

    // Call WaitExecution while the operation is still in-flight!
    let mut wait_grpc = tonic::client::Grpc::new(channel);
    wait_grpc.ready().await.unwrap();
    let mut wait_stream = wait_grpc
        .server_streaming(
            tonic::Request::new(WaitExecutionRequest { name: op_name }),
            http::uri::PathAndQuery::from_static(paths::WAIT_EXECUTION),
            ProstCodec::<WaitExecutionRequest, Operation>::default(),
        )
        .await
        .unwrap()
        .into_inner();

    let mut saw_in_flight = false;
    let mut wait_done_op = None;
    while let Some(item) = wait_stream.next().await {
        let op = item.unwrap();
        if !op.done {
            saw_in_flight = true;
        } else {
            wait_done_op = Some(op);
            break;
        }
    }
    assert!(saw_in_flight, "WaitExecution should observe in-flight operation");
    let wait_done = wait_done_op.expect("WaitExecution must stream completion");
    let exec_done = exec_stream.next().await.unwrap().unwrap();
    assert!(exec_done.done);
    assert_eq!(wait_done.name, exec_done.name);

    // 3. RemoteClient::execute_command decodes output_directories, output_symlinks, and output_files.
    let cmd = CommandSpec {
        argv: vec![
            "sh".to_string(),
            "-c".to_string(),
            "mkdir -p tree/nested && echo hi > tree/nested/file.txt && ln -s nested/file.txt tree/link && echo top > top.txt && ln -s top.txt top_link".to_string(),
        ],
        env: BTreeMap::from([("PATH".to_string(), "/usr/bin:/bin".to_string())]),
        inputs: BTreeMap::new(),
        executable: BTreeSet::new(),
        symlinks: BTreeMap::new(),
        dir: String::new(),
        outputs: vec![
            "tree".to_string(),
            "top.txt".to_string(),
            "top_link".to_string(),
        ],
        tools: BTreeMap::new(),
    };
    let res = client.execute_command(&cmd).await.unwrap();
    assert_eq!(res.exit_code, 0);
    assert_eq!(res.output_file("top.txt").unwrap(), b"top\n");
    assert_eq!(res.output_file("tree/nested/file.txt").unwrap(), b"hi\n");
    assert_eq!(res.outputs["tree"].kind, OutputNodeKind::Dir);
    assert_eq!(res.outputs["tree/nested"].kind, OutputNodeKind::Dir);
    assert_eq!(res.outputs["tree/link"].kind, OutputNodeKind::Symlink);
    assert_eq!(res.outputs["tree/link"].target, "nested/file.txt");
    assert_eq!(res.outputs["top_link"].kind, OutputNodeKind::Symlink);
    assert_eq!(res.outputs["top_link"].target, "top.txt");

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_reapi_execute_raw_bounds_wait_execution_retries() {
    use std::task::{Context, Poll};
    use tonic::body::Body;
    use tonic::codegen::{BoxFuture, BoxStream, Service};
    use tonic::server::{Grpc, NamedService, ServerStreamingService};
    use tonic::{Request, Response, Status};

    // Misbehaving REAPI Execution server that always sends a non-done Operation
    // and closes the stream (both on Execute and WaitExecution).
    #[derive(Clone)]
    struct MisbehavingExec(Arc<AtomicUsize>);

    impl NamedService for MisbehavingExec {
        const NAME: &'static str = "build.bazel.remote.execution.v2.Execution";
    }

    impl Service<http::Request<Body>> for MisbehavingExec {
        type Response = http::Response<Body>;
        type Error = std::convert::Infallible;
        type Future = BoxFuture<Self::Response, Self::Error>;

        fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn call(&mut self, req: http::Request<Body>) -> Self::Future {
            let calls = Arc::clone(&self.0);
            match req.uri().path() {
                paths::EXECUTE => {
                    struct Svc;
                    impl ServerStreamingService<ExecuteRequest> for Svc {
                        type Response = Operation;
                        type ResponseStream = BoxStream<Operation>;
                        type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                        fn call(&mut self, _: Request<ExecuteRequest>) -> Self::Future {
                            Box::pin(async move {
                                let op = Operation {
                                    name: "operations/stuck/1".to_string(),
                                    metadata: None,
                                    done: false,
                                    result: None,
                                };
                                let stream: BoxStream<Operation> =
                                    Box::pin(tokio_stream::iter(vec![Ok(op)]));
                                Ok(Response::new(stream))
                            })
                        }
                    }
                    Box::pin(async move {
                        let mut grpc = Grpc::new(ProstCodec::<Operation, ExecuteRequest>::default());
                        Ok(grpc.server_streaming(Svc, req).await)
                    })
                }
                paths::WAIT_EXECUTION => {
                    struct Svc(Arc<AtomicUsize>);
                    impl ServerStreamingService<WaitExecutionRequest> for Svc {
                        type Response = Operation;
                        type ResponseStream = BoxStream<Operation>;
                        type Future = BoxFuture<Response<Self::ResponseStream>, Status>;
                        fn call(&mut self, r: Request<WaitExecutionRequest>) -> Self::Future {
                            let calls = Arc::clone(&self.0);
                            Box::pin(async move {
                                calls.fetch_add(1, Ordering::Relaxed);
                                let op = Operation {
                                    name: r.into_inner().name,
                                    metadata: None,
                                    done: false,
                                    result: None,
                                };
                                let stream: BoxStream<Operation> =
                                    Box::pin(tokio_stream::iter(vec![Ok(op)]));
                                Ok(Response::new(stream))
                            })
                        }
                    }
                    Box::pin(async move {
                        let mut grpc =
                            Grpc::new(ProstCodec::<Operation, WaitExecutionRequest>::default());
                        Ok(grpc.server_streaming(Svc(calls), req).await)
                    })
                }
                _ => Box::pin(async move {
                    let mut resp = http::Response::new(Body::empty());
                    resp.headers_mut()
                        .insert(Status::GRPC_STATUS, (tonic::Code::Unimplemented as i32).into());
                    Ok(resp)
                }),
            }
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let wait_calls = Arc::new(AtomicUsize::new(0));
    let svc = MisbehavingExec(Arc::clone(&wait_calls));
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let srv_task = tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming(incoming)
            .await;
    });

    let client = RemoteClient::connect(&format!("grpc://{addr}")).await.unwrap();
    let err = client
        .execute_raw(ExecuteRequest {
            instance_name: String::new(),
            skip_cache_lookup: true,
            action_digest: None,
            digest_function: DIGEST_FUNCTION_SHA256,
        })
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("exceeded 8 retries"),
        "expected bounded retry error, got: {err}"
    );
    assert_eq!(wait_calls.load(Ordering::Relaxed), 8);

    srv_task.abort();
}

#[test]
fn test_worker_pool_parallel_checkout_crash_recovery_and_timeout() {
    if Command::new("python3").arg("--version").output().is_err() {
        return;
    }
    let tmp = TempDir::new().unwrap();

    // 1. Parallel checkout: 3 concurrent threads compile in parallel (distinct PIDs)
    //    and overlap in flight (each worker waits at a filesystem rendezvous until at
    //    least 2 distinct workers are simultaneously active; serial execution would
    //    never observe overlap and would fail the assertion).
    let barrier_dir = tmp.path().join("barrier");
    fs::create_dir_all(&barrier_dir).unwrap();
    let slow_script = tmp.path().join("slow-worker");
    fs::write(
        &slow_script,
        format!(
            r#"#!/usr/bin/env python3
import base64, json, os, struct, sys, time
pid = str(os.getpid())
barrier = {barrier:?}
while True:
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(sys.stdin.buffer.read(n))
    marker = os.path.join(barrier, pid)
    with open(marker, "w") as f:
        f.write(pid)
    try:
        deadline = time.monotonic() + 2.0
        peak = 1
        while time.monotonic() < deadline:
            peak = max(peak, len(os.listdir(barrier)))
            if peak >= 2:
                time.sleep(0.05)
                break
            time.sleep(0.01)
    finally:
        try:
            os.remove(marker)
        except FileNotFoundError:
            pass
    resp = {{"output": base64.b64encode(f"{{pid}}:{{peak}}".encode()).decode(), "solvers": ["kernel"]}}
    payload = json.dumps(resp).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(payload)) + payload)
    sys.stdout.buffer.flush()
"#,
            barrier = barrier_dir.to_string_lossy(),
        ),
    )
    .unwrap();
    fs::set_permissions(&slow_script, fs::Permissions::from_mode(0o755)).unwrap();

    let pool = Arc::new(WorkerPool::with_limits(4, Duration::from_secs(5)));
    let key = WorkerKey {
        hic_digest: Hash::bytes(b"slow-worker"),
        target: "x86_64-unknown-linux-gnu".to_string(),
        cpu: vec![],
    };
    let req = WorkerRequest {
        source: b"module m where\n".to_vec(),
        source_path: "m.hi".to_string(),
        ..WorkerRequest::default()
    };

    let handles: Vec<_> = (0..3)
        .map(|_| {
            let p = Arc::clone(&pool);
            let k = key.clone();
            let s = slow_script.clone();
            let r = req.clone();
            std::thread::spawn(move || {
                let (resp, _) = p.compile(k, &s, "none", &r).unwrap();
                String::from_utf8(resp.output).unwrap()
            })
        })
        .collect();
    let results: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let mut pids = BTreeSet::new();
    let mut max_concurrent = 0usize;
    for r in &results {
        let (pid, peak) = r.split_once(':').unwrap();
        pids.insert(pid.to_string());
        max_concurrent = max_concurrent.max(peak.parse::<usize>().unwrap());
    }
    assert!(
        pids.len() >= 2,
        "expected parallel worker PIDs, got {pids:?}"
    );
    assert!(
        max_concurrent >= 2,
        "expected >=2 workers simultaneously in flight, got {results:?}"
    );
    pool.stop_all().unwrap();

    // 2. Crash recovery: first request crashes worker; pool evicts it and next request succeeds!
    let crash_script = tmp.path().join("crash-worker");
    fs::write(
        &crash_script,
        r#"#!/usr/bin/env python3
import base64, json, os, struct, sys
while True:
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(sys.stdin.buffer.read(n))
    if req["sourcePath"] == "crash.hi":
        os._exit(2)
    resp = {"output": base64.b64encode(b"ok").decode(), "solvers": ["kernel"]}
    payload = json.dumps(resp).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(payload)) + payload)
    sys.stdout.buffer.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&crash_script, fs::Permissions::from_mode(0o755)).unwrap();

    let crash_pool = WorkerPool::with_limits(1, Duration::from_secs(5));
    let crash_key = WorkerKey {
        hic_digest: Hash::bytes(b"crash-worker"),
        target: "x86_64-unknown-linux-gnu".to_string(),
        cpu: vec![],
    };
    let mut bad_req = req.clone();
    bad_req.source_path = "crash.hi".to_string();
    assert!(
        crash_pool
            .compile(crash_key.clone(), &crash_script, "none", &bad_req)
            .is_err()
    );
    let (ok_resp, _) = crash_pool
        .compile(crash_key, &crash_script, "none", &req)
        .unwrap();
    assert_eq!(ok_resp.output, b"ok");
    crash_pool.stop_all().unwrap();

    // 3. Per-request timeout: hung worker times out cleanly and is evicted so next request succeeds!
    let hang_script = tmp.path().join("hang-worker");
    fs::write(
        &hang_script,
        r#"#!/usr/bin/env python3
import base64, json, struct, sys, time
while True:
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        break
    (n,) = struct.unpack(">I", hdr)
    req = json.loads(sys.stdin.buffer.read(n))
    if req["sourcePath"] == "hang.hi":
        time.sleep(10)
    resp = {"output": base64.b64encode(b"fast").decode(), "solvers": ["kernel"]}
    payload = json.dumps(resp).encode()
    sys.stdout.buffer.write(struct.pack(">I", len(payload)) + payload)
    sys.stdout.buffer.flush()
"#,
    )
    .unwrap();
    fs::set_permissions(&hang_script, fs::Permissions::from_mode(0o755)).unwrap();

    let timeout_pool = WorkerPool::with_limits(1, Duration::from_millis(200));
    let timeout_key = WorkerKey {
        hic_digest: Hash::bytes(b"hang-worker"),
        target: "x86_64-unknown-linux-gnu".to_string(),
        cpu: vec![],
    };
    let mut hang_req = req.clone();
    hang_req.source_path = "hang.hi".to_string();
    let err = timeout_pool
        .compile(timeout_key.clone(), &hang_script, "none", &hang_req)
        .unwrap_err();
    assert!(
        err.to_string().contains("timed out"),
        "expected timeout error, got {err}"
    );
    let (fast_resp, _) = timeout_pool
        .compile(timeout_key, &hang_script, "none", &req)
        .unwrap();
    assert_eq!(fast_resp.output, b"fast");
    timeout_pool.stop_all().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_http_redirects_redirect_cap_and_timeouts() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 2048];
                let Ok(n) = sock.read(&mut buf).await else {
                    return;
                };
                let req_text = String::from_utf8_lossy(&buf[..n]);
                let path = req_text
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                match path {
                    "/redirect" => {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    }
                    "/final" => {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nredirect!",
                            )
                            .await;
                    }
                    "/loop" => {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                    }
                    p if p == "/slow" || p.starts_with("/slow/") => {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                            .await;
                    }
                    _ => {
                        let _ = sock
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                    }
                }
            });
        }
    });

    // 1. 302 redirect followed cleanly.
    let base_ok = base.clone();
    let body = tokio::task::spawn_blocking(move || {
        http_get_bytes_with_timeout(&format!("{base_ok}/redirect"), 1024, Duration::from_secs(5))
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(body, b"redirect!");

    // 2. Infinite redirect loop rejected at max_redirects cap.
    let base_loop = base.clone();
    let loop_res = tokio::task::spawn_blocking(move || {
        http_get_bytes_with_timeout(&format!("{base_loop}/loop"), 1024, Duration::from_secs(5))
    })
    .await
    .unwrap();
    assert!(loop_res.is_err(), "infinite redirect loop must fail");

    // 3. Slow server rejected deterministically by timeout.
    let base_slow = base.clone();
    let timeout_res = tokio::task::spawn_blocking(move || {
        http_get_bytes_with_timeout(&format!("{base_slow}/slow"), 1024, Duration::from_millis(200))
    })
    .await
    .unwrap();
    assert!(timeout_res.is_err(), "slow response must time out");

    // 4. HttpCacheClient accepts https:// endpoints and enforces timeouts.
    let https_client = HttpCacheClient::new("https://cache.example.invalid").unwrap();
    let _ = format!("{https_client:?}");
    let slow_cache = HttpCacheClient::with_timeout(&format!("{base}/slow"), Duration::from_millis(200)).unwrap();
    assert!(
        slow_cache
            .get_action(Hash::bytes(b"k"), b"k", |_| Ok(false))
            .await
            .is_err()
    );

    server_task.abort();
}
