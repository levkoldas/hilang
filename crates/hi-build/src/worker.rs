//! Persistent `hic --worker` process pool and 4-byte big-endian length-prefixed
//! UTF-8 JSON framing protocol (max 256 MiB per frame), plus one-shot JSON
//! `--request` / `--response` helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use hi_hash::Hash;
use parking_lot::{Condvar, Mutex};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::cas::write_atomic;
use crate::error::{BuildError, Result};
use crate::sandbox::{
    BindMount, Enforcement, SandboxSpec, TOOL_DIR, prepare_root, start_sandboxed,
};

/// Maximum single worker frame size (256 MiB).
pub const MAX_FRAME: usize = 1 << 28;

/// Default per-request read timeout for persistent `hic --worker` processes.
pub const DEFAULT_WORKER_TIMEOUT: Duration = Duration::from_secs(300);

/// Default PATH exposed inside sandboxed persistent workers so host-installed
/// external SMT solvers (`z3`, `cvc5`) under `/usr` and `/bin` remain discoverable.
const SANDBOX_WORKER_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

/// Foreign C object or static archive linked into a HILANG executable (`hic --link`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForeignInput {
    pub name: String,
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
}

/// Summary of compiler passes executed during one compilation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PassSummary {
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub transformed: usize,
    #[serde(default)]
    pub checked: usize,
    #[serde(default)]
    pub declined: usize,
    #[serde(default)]
    pub unverified: usize,
}

/// Compilation request sent to a persistent `hic --worker` or one-shot `hic --request`.
/// Every input arrives inside the request so the worker reads no workspace files.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WorkerRequest {
    #[serde(with = "base64_bytes")]
    pub source: Vec<u8>,
    #[serde(rename = "sourcePath")]
    pub source_path: String,
    /// Importable workspace modules by relative path (`a/b.hi` is `a::b`).
    #[serde(default, with = "base64_map")]
    pub modules: BTreeMap<String, Vec<u8>>,
    /// Importable package modules: `package_name -> rel_path -> bytes`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "base64_pkg_map")]
    pub packages: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    #[serde(default)]
    pub target: String,
    #[serde(rename = "targetCpu", default)]
    pub target_cpu: String,
    #[serde(default)]
    pub emit: String,
    #[serde(default)]
    pub opt: i32,
    #[serde(default)]
    pub solver: String,
    /// JSON-encoded SLSA v1.1 provenance statement to embed in the artifact manifest.
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "base64_bytes")]
    pub provenance: Vec<u8>,
    /// Foreign C objects and `.a` archives linked into the executable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub link: Vec<ForeignInput>,
}

/// Response returned by `hic --worker` or `hic --response`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WorkerResponse {
    #[serde(default, with = "base64_bytes")]
    pub output: Vec<u8>,
    #[serde(default)]
    pub obligations: usize,
    #[serde(rename = "proofsErased", default)]
    pub proofs_erased: usize,
    #[serde(default)]
    pub passes: PassSummary,
    #[serde(default)]
    pub diagnostics: Vec<String>,
    #[serde(default)]
    pub solvers: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
}

/// Reads one 4-byte big-endian length-prefixed UTF-8 JSON frame.
/// Returns `Ok(None)` on clean EOF before the 4-byte length header.
pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> Result<Option<T>> {
    let mut len_buf = [0u8; 4];
    match reader.read(&mut len_buf[..1]) {
        Ok(0) => return Ok(None),
        Ok(1) => {}
        Ok(_) => unreachable!(),
        Err(e) => return Err(BuildError::Worker(format!("read frame header: {e}"))),
    }
    reader
        .read_exact(&mut len_buf[1..])
        .map_err(|e| BuildError::Worker(format!("truncated frame header: {e}")))?;

    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME {
        return Err(BuildError::Worker(format!(
            "worker frame of {len} bytes exceeds {MAX_FRAME}"
        )));
    }
    let mut payload = vec![0u8; len];
    reader
        .read_exact(&mut payload)
        .map_err(|e| BuildError::Worker(format!("truncated worker frame ({len} bytes): {e}")))?;
    let val = serde_json::from_slice(&payload)
        .map_err(|e| BuildError::Worker(format!("decode worker frame json: {e}")))?;
    Ok(Some(val))
}

/// Writes one 4-byte big-endian length-prefixed UTF-8 JSON frame.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<()> {
    let payload = serde_json::to_vec(msg)?;
    if payload.len() > MAX_FRAME {
        return Err(BuildError::Worker(format!(
            "worker frame of {} bytes exceeds {MAX_FRAME}",
            payload.len()
        )));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_| BuildError::Worker("worker frame length overflow".into()))?;
    writer
        .write_all(&len.to_be_bytes())
        .map_err(|e| BuildError::Worker(format!("write frame length: {e}")))?;
    writer
        .write_all(&payload)
        .map_err(|e| BuildError::Worker(format!("write frame payload: {e}")))?;
    writer
        .flush()
        .map_err(|e| BuildError::Worker(format!("flush worker frame: {e}")))?;
    Ok(())
}

/// Writes a one-shot `hic --request <path>` JSON file atomically.
pub fn write_request_file(path: &Path, req: &WorkerRequest) -> Result<()> {
    let data = serde_json::to_vec(req)?;
    write_atomic(path, &data, 0o644)
}

/// Reads a one-shot `hic --request <path>` JSON file.
pub fn read_request_file(path: &Path) -> Result<WorkerRequest> {
    let data = fs::read(path)?;
    Ok(serde_json::from_slice(&data)?)
}

/// Writes a one-shot `hic --response <path>` JSON file atomically.
pub fn write_response_file(path: &Path, resp: &WorkerResponse) -> Result<()> {
    let data = serde_json::to_vec(resp)?;
    write_atomic(path, &data, 0o644)
}

/// Reads a one-shot `hic --response <path>` JSON file.
pub fn read_response_file(path: &Path) -> Result<WorkerResponse> {
    let data = fs::read(path)?;
    Ok(serde_json::from_slice(&data)?)
}

/// Pool key identifying a reusable persistent worker instance.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerKey {
    pub hic_digest: Hash,
    pub target: String,
    pub cpu: Vec<String>,
}

struct WorkerIo {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
}

/// One running persistent `hic --worker` process.
pub struct Worker {
    io: Mutex<WorkerIo>,
    enforced: Enforcement,
    cleanup_root: Option<PathBuf>,
}

fn read_exact_timeout(
    stdout: &mut ChildStdout,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<usize> {
    let fd = stdout.as_raw_fd();
    let mut read_total = 0usize;
    while read_total < buf.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err(BuildError::Worker("worker response timed out".into()));
        }
        let rem_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(i32::MAX as u128) as i32;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid stack-allocated `pollfd` for an open pipe fd.
        let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(BuildError::Worker(format!("poll worker stdout: {err}")));
        }
        if rc == 0 {
            return Err(BuildError::Worker("worker response timed out".into()));
        }
        match stdout.read(&mut buf[read_total..]) {
            Ok(0) => return Ok(read_total),
            Ok(n) => read_total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(BuildError::Worker(format!("read worker stdout: {e}"))),
        }
    }
    Ok(read_total)
}

fn read_frame_timeout<T: DeserializeOwned>(
    stdout: &mut ChildStdout,
    timeout: Duration,
) -> Result<Option<T>> {
    let deadline = Instant::now() + timeout;
    let mut len_buf = [0u8; 4];
    let n = read_exact_timeout(stdout, &mut len_buf, deadline)?;
    if n == 0 {
        return Ok(None);
    }
    if n < 4 {
        return Err(BuildError::Worker(format!(
            "truncated frame header ({n} of 4 bytes)"
        )));
    }

    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME {
        return Err(BuildError::Worker(format!(
            "worker frame of {len} bytes exceeds {MAX_FRAME}"
        )));
    }
    let mut payload = vec![0u8; len];
    let body_read = read_exact_timeout(stdout, &mut payload, deadline)?;
    if body_read < len {
        return Err(BuildError::Worker(format!(
            "truncated worker frame ({body_read} of {len} bytes)"
        )));
    }
    let val = serde_json::from_slice(&payload)
        .map_err(|e| BuildError::Worker(format!("decode worker frame json: {e}")))?;
    Ok(Some(val))
}

fn host_sanitized_path() -> String {
    std::env::var("PATH")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| SANDBOX_WORKER_PATH.to_string())
}

impl Worker {
    /// Spawns a persistent `hic --worker` process, either unsandboxed (`sandbox == "none"`)
    /// or inside the Linux namespace + seccomp sandbox (`sandbox == "linux"`).
    pub fn spawn(hic: &Path, sandbox: &str) -> Result<Self> {
        let (mut child, enforced, cleanup_root) = if sandbox == "none" {
            let path_val = host_sanitized_path();
            let child = Command::new(hic)
                .arg("--worker")
                .env_clear()
                .env("PATH", &path_val)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| BuildError::Worker(format!("spawn {}: {e}", hic.display())))?;
            let enforced = Enforcement {
                kind: "none".to_string(),
                env: vec!["PATH".to_string()],
                ..Enforcement::default()
            };
            (child, enforced, None)
        } else {
            let real_hic = fs::canonicalize(hic)?;
            let extra = [BindMount {
                host: real_hic.to_string_lossy().into_owned(),
                target: format!("{TOOL_DIR}/hic"),
            }];
            let (root, binds) =
                prepare_root(&BTreeMap::new(), &BTreeSet::new(), &BTreeMap::new(), &extra)?;
            let spec = SandboxSpec {
                root: root.to_string_lossy().into_owned(),
                binds,
                argv: vec![format!("{TOOL_DIR}/hic"), "--worker".to_string()],
                env: vec![format!("PATH={SANDBOX_WORKER_PATH}")],
                dir: String::new(),
            };
            match start_sandboxed(&spec, Stdio::piped(), Stdio::piped(), Stdio::inherit()) {
                Ok((child, enforced)) => (child, enforced, Some(root)),
                Err(e) => {
                    let _ = fs::remove_dir_all(&root);
                    return Err(e);
                }
            }
        };

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| BuildError::Worker("missing worker stdin pipe".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| BuildError::Worker("missing worker stdout pipe".into()))?;

        Ok(Self {
            io: Mutex::new(WorkerIo {
                child,
                stdin: Some(stdin),
                stdout,
            }),
            enforced,
            cleanup_root,
        })
    }

    /// Returns the sandbox enforcement active for this worker.
    pub fn enforced(&self) -> &Enforcement {
        &self.enforced
    }

    /// Sends one compilation request and waits for its response up to [`DEFAULT_WORKER_TIMEOUT`].
    pub fn compile(&self, req: &WorkerRequest) -> Result<WorkerResponse> {
        self.compile_with_timeout(req, DEFAULT_WORKER_TIMEOUT)
    }

    /// Sends one compilation request and waits for its response with a bounded per-request read timeout.
    pub fn compile_with_timeout(
        &self,
        req: &WorkerRequest,
        timeout: Duration,
    ) -> Result<WorkerResponse> {
        let mut guard = self.io.lock();
        let stdin = guard
            .stdin
            .as_mut()
            .ok_or_else(|| BuildError::Worker("worker has been stopped".into()))?;
        write_frame(stdin, req)?;
        match read_frame_timeout::<WorkerResponse>(&mut guard.stdout, timeout)? {
            Some(resp) => Ok(resp),
            None => Err(BuildError::Worker("worker exited before responding".into())),
        }
    }

    /// Gracefully stops the worker by closing stdin, draining stdout, waiting for exit,
    /// and cleaning up any sandbox root directory.
    pub fn stop(&self) -> Result<()> {
        let mut guard = self.io.lock();
        drop(guard.stdin.take());
        let _ = io::copy(&mut guard.stdout, &mut io::sink());
        let status = guard.child.wait()?;
        if let Some(root) = &self.cleanup_root {
            let _ = fs::remove_dir_all(root);
        }
        if !status.success() {
            return Err(BuildError::Worker(format!(
                "worker exited with status {status}"
            )));
        }
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let mut guard = self.io.lock();
        drop(guard.stdin.take());
        let _ = guard.child.kill();
        let _ = guard.child.wait();
        if let Some(root) = &self.cleanup_root {
            let _ = fs::remove_dir_all(root);
        }
    }
}

#[derive(Default)]
struct KeyPool {
    idle: Vec<Worker>,
    active: usize,
}

/// Thread-safe bounded checkout pool of persistent `hic --worker` processes
/// keyed by `(hic_digest, target, cpu)`.
///
/// Up to `max_per_key` workers (default `rayon::current_num_threads().clamp(1, 8)`)
/// execute concurrently per key so Rayon DAG waves compile in parallel.
/// Crashed, broken-pipe, or timed-out workers are automatically evicted and
/// discarded rather than poisoning subsequent compilations.
pub struct WorkerPool {
    pools: Mutex<BTreeMap<WorkerKey, KeyPool>>,
    ready: Condvar,
    max_per_key: usize,
    timeout: Duration,
}

impl Default for WorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

/// Exclusive checkout lease for one persistent [`Worker`] from a [`WorkerPool`].
///
/// Returns the worker to the pool's idle list on drop unless poisoned by a
/// transport/timeout failure, in which case the worker is killed and evicted.
pub struct WorkerLease<'a> {
    pool: &'a WorkerPool,
    key: WorkerKey,
    worker: Option<Worker>,
    poisoned: bool,
}

impl WorkerLease<'_> {
    /// Returns the sandbox enforcement active for this checked-out worker.
    pub fn enforced(&self) -> &Enforcement {
        self.worker
            .as_ref()
            .expect("worker lease active")
            .enforced()
    }

    /// Compiles one request using the pool's configured per-request timeout.
    /// Marks the worker poisoned on any I/O, framing, EOF, or timeout failure.
    pub fn compile(&mut self, req: &WorkerRequest) -> Result<WorkerResponse> {
        let w = self.worker.as_ref().expect("worker lease active");
        match w.compile_with_timeout(req, self.pool.timeout) {
            Ok(resp) => Ok(resp),
            Err(e) => {
                self.poisoned = true;
                Err(e)
            }
        }
    }
}

impl Drop for WorkerLease<'_> {
    fn drop(&mut self) {
        let Some(worker) = self.worker.take() else {
            return;
        };
        if self.poisoned {
            // Drop (kill + wait + cleanup) outside the pool mutex.
            drop(worker);
            let mut map = self.pool.pools.lock();
            if let Some(kp) = map.get_mut(&self.key) {
                kp.active = kp.active.saturating_sub(1);
            }
            self.pool.ready.notify_one();
        } else {
            let mut map = self.pool.pools.lock();
            if let Some(kp) = map.get_mut(&self.key) {
                kp.idle.push(worker);
            } else {
                drop(map);
                drop(worker);
                return;
            }
            self.pool.ready.notify_one();
        }
    }
}

impl WorkerPool {
    /// Creates a bounded worker pool allowing up to `rayon::current_num_threads().clamp(1, 8)`
    /// concurrent workers per key and [`DEFAULT_WORKER_TIMEOUT`] per request.
    pub fn new() -> Self {
        let max_per_key = rayon::current_num_threads().clamp(1, 8);
        Self::with_limits(max_per_key, DEFAULT_WORKER_TIMEOUT)
    }

    /// Creates a bounded worker pool with explicit concurrency and per-request read timeout.
    pub fn with_limits(max_per_key: usize, timeout: Duration) -> Self {
        Self {
            pools: Mutex::new(BTreeMap::new()),
            ready: Condvar::new(),
            max_per_key: max_per_key.max(1),
            timeout,
        }
    }

    /// Checks out an idle worker for `key`, spawns a fresh worker if below the
    /// per-key concurrency cap, or waits until an active worker is returned.
    pub fn checkout(
        &self,
        key: WorkerKey,
        hic: &Path,
        sandbox: &str,
    ) -> Result<WorkerLease<'_>> {
        let mut map = self.pools.lock();
        loop {
            let kp = map.entry(key.clone()).or_default();
            if let Some(worker) = kp.idle.pop() {
                return Ok(WorkerLease {
                    pool: self,
                    key,
                    worker: Some(worker),
                    poisoned: false,
                });
            }
            if kp.active < self.max_per_key {
                kp.active += 1;
                drop(map);
                match Worker::spawn(hic, sandbox) {
                    Ok(worker) => {
                        return Ok(WorkerLease {
                            pool: self,
                            key,
                            worker: Some(worker),
                            poisoned: false,
                        });
                    }
                    Err(e) => {
                        let mut map = self.pools.lock();
                        if let Some(kp) = map.get_mut(&key) {
                            kp.active = kp.active.saturating_sub(1);
                        }
                        self.ready.notify_one();
                        return Err(e);
                    }
                }
            }
            self.ready.wait(&mut map);
        }
    }

    /// Checks out a worker for `key`, runs one compilation request with per-request
    /// timeout and automatic crash eviction, and returns `(response, enforcement)`.
    pub fn compile(
        &self,
        key: WorkerKey,
        hic: &Path,
        sandbox: &str,
        req: &WorkerRequest,
    ) -> Result<(WorkerResponse, Enforcement)> {
        let mut lease = self.checkout(key, hic, sandbox)?;
        let enforced = lease.enforced().clone();
        let resp = lease.compile(req)?;
        Ok((resp, enforced))
    }

    /// Stops every idle worker in the pool.
    pub fn stop_all(&self) -> Result<()> {
        let workers: Vec<Worker> = {
            let mut map = self.pools.lock();
            let mut out = Vec::new();
            for kp in map.values_mut() {
                let drained = kp.idle.len();
                out.append(&mut kp.idle);
                kp.active = kp.active.saturating_sub(drained);
            }
            map.retain(|_, kp| kp.active > 0);
            self.ready.notify_all();
            out
        };
        let mut first_err: Option<BuildError> = None;
        for w in workers {
            if let Err(e) = w.stop()
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

// RFC 4648 standard base64 serde helpers for Go `encoding/json` `[]byte` compatibility.
mod base64_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(input: &[u8]) -> String {
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(n & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    pub fn decode(input: &str) -> std::result::Result<Vec<u8>, String> {
        let bytes: Vec<u8> = input
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        if !bytes.len().is_multiple_of(4) {
            return Err("invalid base64 length".into());
        }
        let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
        for chunk in bytes.as_chunks::<4>().0 {
            let mut vals = [0u32; 4];
            let mut pad = 0usize;
            for (i, &b) in chunk.iter().enumerate() {
                if b == b'=' {
                    pad += 1;
                    vals[i] = 0;
                } else {
                    if pad > 0 {
                        return Err("unexpected character after base64 padding".into());
                    }
                    vals[i] = match b {
                        b'A'..=b'Z' => (b - b'A') as u32,
                        b'a'..=b'z' => (b - b'a' + 26) as u32,
                        b'0'..=b'9' => (b - b'0' + 52) as u32,
                        b'+' => 62,
                        b'/' => 63,
                        _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
                    };
                }
            }
            if pad > 2 {
                return Err("too many base64 padding bytes".into());
            }
            let n = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
            out.push(((n >> 16) & 0xff) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xff) as u8);
            }
            if pad == 0 {
                out.push((n & 0xff) as u8);
            }
        }
        Ok(out)
    }

    pub fn serialize<S: Serializer>(data: &[u8], s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&encode(data))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<u8>, D::Error> {
        let opt = Option::<String>::deserialize(d)?;
        match opt {
            None => Ok(Vec::new()),
            Some(text) => decode(&text).map_err(serde::de::Error::custom),
        }
    }
}

mod base64_map {
    use std::collections::BTreeMap;

    use serde::ser::SerializeMap;
    use serde::{Deserialize, Deserializer, Serializer};

    use super::base64_bytes;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, Vec<u8>>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(map.len()))?;
        for (k, v) in map {
            m.serialize_entry(k, &base64_bytes::encode(v))?;
        }
        m.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<BTreeMap<String, Vec<u8>>, D::Error> {
        let raw = Option::<BTreeMap<String, String>>::deserialize(d)?.unwrap_or_default();
        let mut out = BTreeMap::new();
        for (k, v) in raw {
            let bytes = base64_bytes::decode(&v).map_err(serde::de::Error::custom)?;
            out.insert(k, bytes);
        }
        Ok(out)
    }
}

mod base64_pkg_map {
    use std::collections::BTreeMap;

    use serde::ser::SerializeMap;
    use serde::{Deserialize, Deserializer, Serializer};

    use super::base64_bytes;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, BTreeMap<String, Vec<u8>>>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let mut outer = s.serialize_map(Some(map.len()))?;
        for (pkg, files) in map {
            let encoded: BTreeMap<&str, String> = files
                .iter()
                .map(|(k, v)| (k.as_str(), base64_bytes::encode(v)))
                .collect();
            outer.serialize_entry(pkg, &encoded)?;
        }
        outer.end()
    }

    type PackageSources = BTreeMap<String, BTreeMap<String, Vec<u8>>>;

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<PackageSources, D::Error> {
        let raw = Option::<BTreeMap<String, BTreeMap<String, String>>>::deserialize(d)?
            .unwrap_or_default();
        let mut out = BTreeMap::new();
        for (pkg, files) in raw {
            let mut decoded = BTreeMap::new();
            for (path, b64) in files {
                let bytes = base64_bytes::decode(&b64).map_err(serde::de::Error::custom)?;
                decoded.insert(path, bytes);
            }
            out.insert(pkg, decoded);
        }
        Ok(out)
    }
}
