//! Program execution engine across native Linux ELF, freestanding x86-64
//! (`hi-emu`), RFC 9669 eBPF (`hi-emu`), WASI (`node`), and cross-arch
//! Linux (`qemu-user`).

use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::error::{Outcome, VerifyError};

/// Default timeout bounding one program execution.
pub const DEFAULT_RUN_TIMEOUT: Duration = Duration::from_secs(60);

/// WASI preview1 runner shim executed under `node`.
pub const WASI_SHIM: &str = r#"const fs = require('fs');
const { WASI } = require('node:wasi');
const wasi = new WASI({ version: 'preview1', args: process.argv.slice(1), preopens: { '/': process.cwd() }, returnOnExit: true });
WebAssembly.instantiate(fs.readFileSync(process.argv[1]), wasi.getImportObject())
  .then(({ instance }) => process.exit(wasi.start(instance)));
"#;

/// WASI threads runner shim executed under `node` worker_threads.
pub const WASI_THREADS_SHIM: &str = r#"function shim() {
  const { Worker, isMainThread, workerData, parentPort } = require('node:worker_threads');
  const { WASI } = require('node:wasi');
  if (isMainThread) {
    const bytes = require('node:fs').readFileSync(process.argv[1]);
    const module = new WebAssembly.Module(bytes);
    let r = 8, memory, spawns = false;
    const uleb = () => { let v = 0, s = 0, b; do { b = bytes[r++]; v += (b & 0x7f) * 2 ** s; s += 7; } while (b & 0x80); return v; };
    const name = () => { const n = uleb(), s = bytes.toString('utf8', r, r + n); r += n; return s; };
    while (r < bytes.length) {
      const id = bytes[r++], size = uleb(), end = r + size;
      if (id === 2) {
        for (let n = uleb(); n > 0; n--) {
          const mod = name(), field = name(), kind = bytes[r++];
          if (kind === 0) {
            if (mod === 'wasi' && field === 'thread-spawn') spawns = true;
            uleb();
            continue;
          }
          if (kind !== 2 || mod !== 'env' || field !== 'memory' || uleb() !== 3) throw new Error('unexpected wasi-threads import: ' + mod + '.' + field);
          memory = new WebAssembly.Memory({ initial: uleb(), maximum: uleb(), shared: true });
        }
        break;
      }
      r = end;
    }
    for (const s of [process.stdout, process.stderr]) if (s._handle && s._handle.setBlocking) s._handle.setBlocking(true);
    const options = { version: 'preview1', args: process.argv.slice(1), preopens: { '/': process.cwd() }, returnOnExit: true };
    if (!spawns) {
      const wasi = new WASI(options);
      const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: wasi.wasiImport, env: { memory } });
      return process.exit(wasi.start(instance));
    }
    const ids = new Int32Array(new SharedArrayBuffer(4));
    const start = (tid, arg, ack) => {
      const w = new Worker('(' + shim + ')()', { eval: true, workerData: { module, memory, ids, tid, arg, ack, options } });
      w.on('message', (m) => m.exit !== undefined ? process.exit(m.exit) : start(m.tid, m.arg, m.ack));
      w.on('error', (e) => { process.stderr.write(String(e && e.stack || e) + '\n'); process.exit(1); });
    };
    start(0, 0, null);
    return;
  }
  const { module, memory, ids, tid, arg, ack, options } = workerData;
  const wasi = new WASI(options);
  wasi.initialize({ exports: { memory } });
  const sys = Object.assign({}, wasi.wasiImport, {
    proc_exit: (code) => { parentPort.postMessage({ exit: code }); process.exit(0); },
  });
  const spawn = (start) => {
    const id = Atomics.add(ids, 0, 1) + 1;
    const ready = new Int32Array(new SharedArrayBuffer(4));
    parentPort.postMessage({ tid: id, arg: start, ack: ready });
    Atomics.wait(ready, 0, 0);
    return id;
  };
  const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: sys, wasi: { 'thread-spawn': spawn }, env: { memory } });
  if (tid === 0) {
    instance.exports._start();
    parentPort.postMessage({ exit: 0 });
  } else {
    if (ack) { Atomics.store(ack, 0, 1); Atomics.notify(ack, 0, 1); }
    instance.exports.wasi_thread_start(tid, arg);
  }
}
shim();
"#;

/// Describes how a target's compiled executable is executed on this host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Runner {
    /// Direct execution of a native Linux ELF binary.
    Native,
    /// Prefix command (`qemu-aarch64`, `node --no-warnings -e ... --`).
    Command(Vec<String>),
    /// In-process Rust emulator in `hi-emu`.
    Emulator(&'static str),
}

/// RAII temporary directory automatically deleted on drop.
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Result<Self, VerifyError> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        for _ in 0..1024 {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{prefix}-{pid}-{n}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(VerifyError::Io(e)),
            }
        }
        Err(VerifyError::msg(format!(
            "could not allocate unique temp directory with prefix {prefix:?}"
        )))
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Finds an executable binary on the current `PATH`.
#[must_use]
pub fn which_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Returns the Linux triple of the current host machine.
pub fn host_triple() -> Result<String, VerifyError> {
    hi_compiler::host_triple(false).map_err(|e| VerifyError::Compiler {
        code: e.code.to_owned(),
        message: e.message,
    })
}

/// Resolves the runner for `triple` on this machine.
pub fn runner_for(triple: &str) -> Result<Runner, VerifyError> {
    let host = host_triple()?;
    if triple == host {
        return Ok(Runner::Native);
    }
    match triple {
        "x86_64-unknown-none-elf" => return Ok(Runner::Emulator("x86_64-unknown-none-elf")),
        "bpfel-unknown-none" => return Ok(Runner::Emulator("bpfel-unknown-none")),
        _ => {}
    }
    if let Some(emu) = match triple {
        "x86_64-unknown-linux-gnu" => Some("qemu-x86_64"),
        "aarch64-unknown-linux-gnu" => Some("qemu-aarch64"),
        "riscv64-unknown-linux-gnu" => Some("qemu-riscv64"),
        _ => None,
    } {
        let Some(path) = which_in_path(emu) else {
            return Err(VerifyError::NoRunner {
                triple: triple.to_owned(),
                reason: format!("needs {emu}"),
            });
        };
        return Ok(Runner::Command(vec![path.to_string_lossy().into_owned()]));
    }
    if matches!(
        triple,
        "wasm32-wasi" | "wasm64-wasi" | "wasm32-wasi-threads"
    ) {
        let Some(node) = which_in_path("node") else {
            return Err(VerifyError::NoRunner {
                triple: triple.to_owned(),
                reason: "needs node".to_owned(),
            });
        };
        let shim = if triple == "wasm32-wasi-threads" {
            WASI_THREADS_SHIM
        } else {
            WASI_SHIM
        };
        return Ok(Runner::Command(vec![
            node.to_string_lossy().into_owned(),
            "--no-warnings".to_owned(),
            "-e".to_owned(),
            shim.to_owned(),
            "--".to_owned(),
        ]));
    }
    Err(VerifyError::NoRunner {
        triple: triple.to_owned(),
        reason: "no runner or emulator".to_owned(),
    })
}

/// Executes `binary` (built for `triple`) with `args` under the default 30s timeout.
pub fn run_binary(triple: &str, binary: &[u8], args: &[&str]) -> Result<Outcome, VerifyError> {
    run_binary_for(DEFAULT_RUN_TIMEOUT, triple, binary, args)
}

/// Executes `binary` (built for `triple`) with `args`, enforcing `timeout`.
pub fn run_binary_for(
    timeout: Duration,
    triple: &str,
    binary: &[u8],
    args: &[&str],
) -> Result<Outcome, VerifyError> {
    match triple {
        "x86_64-unknown-none-elf" => {
            let res = hi_emu::run_x86_elf(binary)?;
            return Ok(Outcome {
                exit: res.exit_code,
                stdout: res.stdout,
                stderr: String::new(),
                signal: res.signal,
                profile: None,
            });
        }
        "bpfel-unknown-none" => {
            let mut uargs = Vec::with_capacity(args.len());
            for &a in args {
                let v: i64 = a.parse().map_err(|e| {
                    VerifyError::msg(format!("bpfel-unknown-none arg {a:?}: {e}"))
                })?;
                uargs.push(v as u64);
            }
            let res = hi_emu::run_bpf(binary, &uargs)?;
            return Ok(Outcome {
                exit: (res.return_val & 0xff) as i32,
                stdout: String::new(),
                stderr: String::new(),
                signal: None,
                profile: None,
            });
        }
        _ => {}
    }

    let runner = runner_for(triple)?;
    let dir = TempDir::new("hilang-run")?;
    let prog = dir.path().join("prog");
    write_executable(&prog, binary)?;

    let mut argv: Vec<String> = match runner {
        Runner::Native => vec![prog.to_string_lossy().into_owned()],
        Runner::Command(mut cmd) => {
            cmd.push(prog.to_string_lossy().into_owned());
            cmd
        }
        Runner::Emulator(_) => unreachable!("handled above"),
    };
    for &a in args {
        argv.push(a.to_owned());
    }

    let mut outcome = spawn_with_timeout(triple, &argv, dir.path(), timeout)?;

    let profile_path = dir.path().join("hilang.profile");
    match std::fs::read(&profile_path) {
        Ok(data) => outcome.profile = Some(data),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(VerifyError::Io(e)),
    }

    Ok(outcome)
}

#[cfg(unix)]
pub(crate) fn write_executable(path: &Path, bytes: &[u8]) -> Result<(), VerifyError> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::write(path, bytes)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn write_executable(path: &Path, bytes: &[u8]) -> Result<(), VerifyError> {
    std::fs::write(path, bytes)?;
    Ok(())
}

fn spawn_with_timeout(
    triple: &str,
    argv: &[String],
    cwd: &Path,
    timeout: Duration,
) -> Result<Outcome, VerifyError> {
    let mut child = None;
    for attempt in 0..5 {
        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .current_dir(cwd)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(c) => {
                child = Some(c);
                break;
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                // ETXTBSY: transient right after writing a fresh executable.
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(VerifyError::Io(e)),
        }
    }
    let mut child = child.expect("spawn loop sets child or returns");

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait()? {
            Some(st) => break st,
            None => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(VerifyError::Timeout {
                        triple: triple.to_owned(),
                        timeout_ms: timeout.as_millis() as u64,
                    });
                }
                let rem = deadline.saturating_duration_since(now);
                thread::sleep(rem.min(Duration::from_millis(2)));
            }
        }
    };

    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();

    let (exit, signal) = extract_status(status);
    Ok(Outcome {
        exit,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        signal,
        profile: None,
    })
}

#[cfg(unix)]
fn extract_status(status: std::process::ExitStatus) -> (i32, Option<String>) {
    use std::os::unix::process::ExitStatusExt as _;
    if let Some(sig) = status.signal() {
        (128 + sig, Some(signal_name(sig)))
    } else {
        (status.code().unwrap_or(1), None)
    }
}

#[cfg(not(unix))]
fn extract_status(status: std::process::ExitStatus) -> (i32, Option<String>) {
    (status.code().unwrap_or(1), None)
}

#[cfg(unix)]
fn signal_name(sig: i32) -> String {
    match sig {
        1 => "hangup".to_owned(),
        2 => "interrupt".to_owned(),
        3 => "quit".to_owned(),
        4 => "illegal instruction".to_owned(),
        5 => "trace/breakpoint trap".to_owned(),
        6 => "aborted".to_owned(),
        7 => "bus error".to_owned(),
        8 => "floating point exception".to_owned(),
        9 => "killed".to_owned(),
        11 => "segmentation fault".to_owned(),
        13 => "broken pipe".to_owned(),
        14 => "alarm clock".to_owned(),
        15 => "terminated".to_owned(),
        31 => "bad system call".to_owned(),
        other => format!("signal {other}"),
    }
}
