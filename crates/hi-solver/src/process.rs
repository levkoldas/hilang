//! Timeout-enforced SMT solver subprocess execution with process-group cleanup.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use crate::SolverError;

/// Cap diagnostic stderr capture at 1 MiB to prevent unbounded memory growth
/// if a misbehaving solver floods stderr.
const MAX_STDERR_BYTES: u64 = 1024 * 1024;

pub(crate) struct RunOutput {
    pub exit_status: ExitStatus,
    pub status_line: String,
    pub body: String,
    pub stderr: String,
    pub query: Option<&'static str>,
    pub send_err: Option<io::Error>,
    pub read_err: Option<io::Error>,
    pub body_err: Option<io::Error>,
}

struct IoOutcome {
    status_line: String,
    body: String,
    stderr: String,
    query: Option<&'static str>,
    send_err: Option<io::Error>,
    read_err: Option<io::Error>,
    body_err: Option<io::Error>,
}

/// RAII guard guaranteeing the child process (and its Unix process group) is
/// killed and reaped on every exit path — normal, timeout, error, or panic.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    /// Polls `try_wait` until the child exits or `deadline` elapses.
    /// Returns `Ok(Some(status))` once reaped, or `Ok(None)` on timeout.
    fn wait_until(&mut self, deadline: Instant) -> io::Result<Option<ExitStatus>> {
        let mut backoff = Duration::from_micros(100);
        loop {
            let Some(child) = self.child.as_mut() else {
                return Ok(None);
            };
            if let Some(status) = child.try_wait()? {
                self.child = None;
                return Ok(Some(status));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let remaining = deadline.saturating_duration_since(now);
            thread::sleep(backoff.min(remaining));
            backoff = (backoff * 2).min(Duration::from_millis(2));
        }
    }

    /// Forcefully kills the child (and on Unix its entire process group) and
    /// reaps it so no zombie or orphan descendant processes remain.
    fn kill_and_reap(&mut self) {
        if let Some(mut child) = self.child.take() {
            kill_process_tree(&child);
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_reap();
    }
}

#[cfg(unix)]
fn configure_process_group(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    // Place the child in its own process group (pgid == child pid) so timeout
    // cleanup terminates shell wrappers and any spawned descendants atomically.
    cmd.process_group(0);
}

#[cfg(not(unix))]
fn configure_process_group(_cmd: &mut Command) {}

#[cfg(unix)]
fn kill_process_tree(child: &Child) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;

    // Require `pgid > 1` so `-pgid <= -2`: never 0 (caller's group) and never -1 (all processes).
    if let Ok(pgid) = i32::try_from(child.id())
        && pgid > 1
    {
        // SAFETY:
        // 1. `child` was spawned with `CommandExt::process_group(0)`, so its process group ID
        //    equals `child.id()`.
        // 2. `child.wait()` has not yet been called, so the kernel cannot have recycled `pgid`.
        // 3. `pgid > 1` guarantees `-pgid <= -2`, targeting only this child's process group.
        unsafe {
            kill(-pgid, SIGKILL);
        }
    }
}

#[cfg(not(unix))]
fn kill_process_tree(_child: &Child) {}

fn spawn_with_retry(
    cmd: &mut Command,
    program: &str,
    deadline: Instant,
) -> Result<Child, SolverError> {
    // On Linux, concurrent `fork`/`exec` in another thread can transiently hold a
    // newly-written executable's write FD open prior to `O_CLOEXEC`, yielding ETXTBSY.
    let mut retry_delay = Duration::from_millis(1);
    loop {
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(err) if err.kind() == io::ErrorKind::ExecutableFileBusy => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(SolverError::Spawn {
                        solver: program.to_owned(),
                        source: err,
                    });
                }
                thread::sleep(retry_delay.min(deadline.saturating_duration_since(now)));
                retry_delay = (retry_delay * 2).min(Duration::from_millis(20));
            }
            Err(source) => {
                return Err(SolverError::Spawn {
                    solver: program.to_owned(),
                    source,
                });
            }
        }
    }
}

/// Spawns `program` with `args`, executes the SMT-LIB2 interactive check-sat
/// protocol, and enforces a strict wall-clock `timeout`.
pub(crate) fn run_solver_process(
    program: &str,
    args: &[&str],
    script: &str,
    want_core: bool,
    timeout: Duration,
) -> Result<RunOutput, SolverError> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_process_group(&mut cmd);

    let deadline = Instant::now() + timeout;
    let mut child = spawn_with_retry(&mut cmd, program, deadline)?;

    let stdin = child.stdin.take().ok_or_else(|| SolverError::Io {
        solver: program.to_owned(),
        source: io::Error::other("child stdin pipe unavailable"),
        diagnostic: String::new(),
    })?;
    let stdout = child.stdout.take().ok_or_else(|| SolverError::Io {
        solver: program.to_owned(),
        source: io::Error::other("child stdout pipe unavailable"),
        diagnostic: String::new(),
    })?;
    let stderr = child.stderr.take().ok_or_else(|| SolverError::Io {
        solver: program.to_owned(),
        source: io::Error::other("child stderr pipe unavailable"),
        diagnostic: String::new(),
    })?;

    let mut guard = ChildGuard::new(child);

    let script_owned = script.to_owned();
    let (tx, rx) = mpsc::sync_channel::<IoOutcome>(1);

    let io_handle = thread::spawn(move || {
        let outcome = drive_pipes(stdin, stdout, stderr, &script_owned, want_core);
        let _ = tx.send(outcome);
    });

    let remaining = deadline.saturating_duration_since(Instant::now());
    let outcome = match rx.recv_timeout(remaining) {
        Ok(outcome) => outcome,
        Err(RecvTimeoutError::Timeout) => {
            guard.kill_and_reap();
            drop(rx);
            let _ = io_handle.join();
            return Err(SolverError::Timeout {
                solver: program.to_owned(),
                timeout,
            });
        }
        Err(RecvTimeoutError::Disconnected) => {
            guard.kill_and_reap();
            drop(rx);
            let _ = io_handle.join();
            return Err(SolverError::Io {
                solver: program.to_owned(),
                source: io::Error::other("solver I/O worker terminated unexpectedly"),
                diagnostic: String::new(),
            });
        }
    };

    // Sending `outcome` was the final action of the I/O thread; joining completes immediately.
    let _ = io_handle.join();

    let exit_status = match guard.wait_until(deadline) {
        Ok(Some(status)) => status,
        Ok(None) => {
            guard.kill_and_reap();
            return Err(SolverError::Timeout {
                solver: program.to_owned(),
                timeout,
            });
        }
        Err(source) => {
            guard.kill_and_reap();
            return Err(SolverError::Io {
                solver: program.to_owned(),
                source,
                diagnostic: combine_diagnostics(
                    &outcome.stderr,
                    &outcome.status_line,
                    &outcome.body,
                ),
            });
        }
    };

    Ok(RunOutput {
        exit_status,
        status_line: outcome.status_line,
        body: outcome.body,
        stderr: outcome.stderr,
        query: outcome.query,
        send_err: outcome.send_err,
        read_err: outcome.read_err,
        body_err: outcome.body_err,
    })
}

fn drive_pipes(
    stdin: std::process::ChildStdin,
    stdout: std::process::ChildStdout,
    stderr: std::process::ChildStderr,
    script: &str,
    want_core: bool,
) -> IoOutcome {
    thread::scope(|s| {
        // Drain stderr concurrently so a verbose solver can never fill the OS pipe buffer.
        let stderr_handle = s.spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.take(MAX_STDERR_BYTES).read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        });

        // Write the initial script concurrently with listening for the check-sat status line,
        // eliminating stdin/stdout pipe deadlocks on large scripts.
        let writer_handle = s.spawn(move || {
            let mut stdin = stdin;
            let mut err = stdin.write_all(script.as_bytes()).err();
            if err.is_none() && !script.ends_with('\n') {
                err = stdin.write_all(b"\n").err();
            }
            if err.is_none() {
                err = stdin.flush().err();
            }
            (stdin, err)
        });

        let mut reader = BufReader::new(stdout);
        let mut status_line = String::new();
        let read_err = reader.read_line(&mut status_line).err();

        let (mut stdin, mut send_err) = match writer_handle.join() {
            Ok(pair) => pair,
            Err(_) => {
                // Unreachable unless panicked; collect stderr and return cleanly.
                let stderr_text = stderr_handle.join().unwrap_or_default();
                return IoOutcome {
                    status_line,
                    body: String::new(),
                    stderr: stderr_text,
                    query: None,
                    send_err: Some(io::Error::other("stdin writer thread panicked")),
                    read_err,
                    body_err: None,
                };
            }
        };

        let query = match status_line.trim() {
            "unsat" if want_core => Some("(get-unsat-core)"),
            "sat" => Some("(get-model)"),
            _ => None,
        };

        if send_err.is_none()
            && let Some(q) = query
        {
            let mut write_res = stdin.write_all(q.as_bytes());
            if write_res.is_ok() {
                write_res = stdin.write_all(b"\n");
            }
            if write_res.is_ok() {
                write_res = stdin.flush();
            }
            send_err = write_res.err();
        }

        // Explicitly close stdin so the solver observes EOF and exits cleanly.
        drop(stdin);

        let mut body = String::new();
        let body_err = reader.read_to_string(&mut body).err();

        let stderr_text = stderr_handle.join().unwrap_or_default();

        IoOutcome {
            status_line,
            body,
            stderr: stderr_text,
            query,
            send_err,
            read_err,
            body_err,
        }
    })
}

pub(crate) fn combine_diagnostics(stderr: &str, status_line: &str, body: &str) -> String {
    let mut parts = Vec::new();
    let stderr_trim = stderr.trim();
    if !stderr_trim.is_empty() {
        parts.push(stderr_trim);
    }
    let stdout_joined = format!("{status_line}{body}");
    let stdout_trim = stdout_joined.trim();
    if !stdout_trim.is_empty() {
        parts.push(stdout_trim);
    }
    parts.join("\n")
}
