//! Linux 6-namespace + cBPF seccomp sandbox using `nix`, with clean fallback
//! when `sandbox == "none"`, plus self-reexec entry point [`maybe_run_sandbox_child`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{BuildError, Result};

/// Environment variable carrying the JSON-encoded [`SandboxSpec`] into the
/// re-executed sandbox child process.
pub const SANDBOX_CHILD_ENV: &str = "HILANG_SANDBOX_CHILD";

/// Directory inside the sandbox where tool binaries (e.g. `/tool/hic`) are mounted.
pub const TOOL_DIR: &str = "/tool";

static SANDBOX_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Host directories mounted read-only inside the sandbox so system binaries and
/// shared libraries resolve without exposing the workspace or home directory.
const TOOLCHAIN_DIRS: &[&str] = &["/usr", "/bin", "/lib", "/lib64", "/sbin"];

/// Character device files bind-mounted read-only inside the sandbox.
const DEVICE_FILES: &[&str] = &["/dev/null", "/dev/zero", "/dev/urandom"];

/// A host file or directory bind-mounted read-only at `target` inside the sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindMount {
    pub host: String,
    pub target: String,
}

/// Complete specification passed to the re-executed sandbox child process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxSpec {
    pub root: String,
    pub binds: Vec<BindMount>,
    pub argv: Vec<String>,
    pub env: Vec<String>,
    /// Working directory relative to `/work` (empty means `/work`).
    #[serde(default)]
    pub dir: String,
}

/// Records the exact isolation enforced when an action executed.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Enforcement {
    /// `"linux-namespaces"` or `"none"`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub namespaces: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub root: String,
    #[serde(rename = "readOnly", default, skip_serializing_if = "Vec::is_empty")]
    pub read_only: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub network: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub seccomp: String,
    #[serde(rename = "noNewPrivs", default, skip_serializing_if = "is_false")]
    pub no_new_privs: bool,
    #[serde(default)]
    pub env: Vec<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Reports whether `rel` is a valid relative path that stays strictly inside its
/// root directory (equivalent to Go's `filepath.IsLocal`).
pub fn is_local_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\0') {
        return false;
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return false;
    }
    let mut depth: i64 = 0;
    for comp in p.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => return false,
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            Component::Normal(_) => {
                depth += 1;
            }
        }
    }
    true
}

/// Cleans a slash-separated relative path (removing `.` and collapsing internal `..`).
pub fn clean_slash_path(rel: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in rel.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(last) = parts.last()
                    && *last != ".."
                {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    }
}

/// Joins a declared relative path under `base`, rejecting paths that escape it.
pub fn workspace_path(base: &Path, rel: &str) -> Result<PathBuf> {
    if !is_local_path(rel) {
        return Err(BuildError::Sandbox(format!(
            "path {rel:?} is not inside the workspace"
        )));
    }
    Ok(base.join(rel))
}

/// Rejects a symlink at `name` whose `target` is empty, absolute, or escapes the root.
pub fn check_symlink(name: &str, target: &str) -> Result<()> {
    if target.is_empty() || target.starts_with('/') {
        return Err(BuildError::Sandbox(format!(
            "symlink {name}: target {target:?} is not a relative path"
        )));
    }
    let parent = match name.rsplit_once('/') {
        Some((dir, _)) => dir,
        None => "",
    };
    let joined = if parent.is_empty() {
        target.to_string()
    } else {
        format!("{parent}/{target}")
    };
    if !is_local_path(&joined) {
        return Err(BuildError::Sandbox(format!(
            "symlink {name}: target {target:?} leaves the input root"
        )));
    }
    Ok(())
}

/// Extracts sorted variable names from `KEY=VALUE` environment entries.
pub fn env_keys(env: &[String]) -> Vec<String> {
    env.iter()
        .map(|kv| kv.split_once('=').map_or(kv.as_str(), |(k, _)| k).to_string())
        .collect()
}

/// Creates a private sandbox root directory containing staged read-only inputs
/// (`0444`, or `0555` for executables) and validated symlinks under `<root>/work`,
/// and returns `(root_dir, read_only_binds)`.
pub fn prepare_root(
    inputs: &BTreeMap<String, Vec<u8>>,
    executable: &BTreeSet<String>,
    symlinks: &BTreeMap<String, String>,
    extra: &[BindMount],
) -> Result<(PathBuf, Vec<BindMount>)> {
    let seq = SANDBOX_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "hilang-sandbox-{}-{seq}",
        std::process::id()
    ));
    let work = root.join("work");
    fs::create_dir_all(&work)?;

    let setup = (|| -> Result<Vec<BindMount>> {
        for (name, data) in inputs {
            let dst = workspace_path(&work, name)?;
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&dst, data)?;
            let mode = if executable.contains(name) { 0o555 } else { 0o444 };
            fs::set_permissions(&dst, fs::Permissions::from_mode(mode))?;
        }

        for (name, target) in symlinks {
            let dst = workspace_path(&work, name)?;
            check_symlink(name, target)?;
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            std::os::unix::fs::symlink(target, &dst)?;
        }

        let mut binds = Vec::new();
        for &d in TOOLCHAIN_DIRS {
            match fs::symlink_metadata(d) {
                Ok(meta) if meta.is_dir() => {
                    binds.push(BindMount {
                        host: d.to_string(),
                        target: d.to_string(),
                    });
                }
                Ok(meta) if meta.file_type().is_symlink() => {
                    // Merged-/usr layouts (e.g. /bin -> usr/bin).
                    let link = fs::read_link(d)?;
                    let rel = d.trim_start_matches('/');
                    std::os::unix::fs::symlink(&link, root.join(rel))?;
                }
                _ => {}
            }
        }

        for &dev in DEVICE_FILES {
            if fs::metadata(dev).is_ok() {
                binds.push(BindMount {
                    host: dev.to_string(),
                    target: dev.to_string(),
                });
            }
        }

        binds.extend(extra.iter().cloned());
        Ok(binds)
    })();

    match setup {
        Ok(binds) => Ok((root, binds)),
        Err(e) => {
            let _ = fs::remove_dir_all(&root);
            Err(e)
        }
    }
}

/// Checks if the current process was re-executed as a `hi-build` sandbox child
/// (`HILANG_SANDBOX_CHILD` set). CLI binaries should call this at the start of
/// `main()`; on Linux an `.init_array` hook also invokes it automatically before
/// `main()` so test binaries work without custom entrypoints.
pub fn maybe_run_sandbox_child() {
    #[cfg(target_os = "linux")]
    {
        if let Ok(encoded) = std::env::var(SANDBOX_CHILD_ENV) {
            if let Err(e) = linux::sandbox_child(&encoded) {
                use std::io::Write;
                let _ = writeln!(std::io::stderr(), "hilang sandbox: {e}");
                std::process::exit(125);
            }
            std::process::exit(0);
        }
    }
}

/// Starts `spec.argv` inside an isolated Linux 6-namespace + cBPF seccomp
/// sandbox by re-executing the current binary with `HILANG_SANDBOX_CHILD`.
pub fn start_sandboxed(
    spec: &SandboxSpec,
    stdin: Stdio,
    stdout: Stdio,
    stderr: Stdio,
) -> Result<(Child, Enforcement)> {
    #[cfg(target_os = "linux")]
    {
        linux::start_sandboxed(spec, stdin, stdout, stderr)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (spec, stdin, stdout, stderr);
        Err(BuildError::Sandbox(
            "linux namespace sandbox is only supported on Linux (use sandbox=\"none\")".into(),
        ))
    }
}

/// Reports whether unprivileged Linux user namespaces are actually permitted
/// on this host by probing `unshare(CLONE_NEWUSER)` inside a short-lived forked
/// child process (accurately catching AppArmor and `unprivileged_userns_clone=0`
/// restrictions).
pub fn user_namespaces_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            if !Path::new("/proc/self/ns/user").exists() {
                return false;
            }
            // SAFETY: The forked child invokes only async-signal-safe syscalls
            // (`unshare` and `_exit`) with no heap allocation or locking.
            match unsafe { nix::unistd::fork() } {
                Ok(nix::unistd::ForkResult::Child) => {
                    let rc = unsafe { libc::unshare(libc::CLONE_NEWUSER) };
                    unsafe { libc::_exit(if rc == 0 { 0 } else { 1 }) };
                }
                Ok(nix::unistd::ForkResult::Parent { child }) => loop {
                    match nix::sys::wait::waitpid(child, None) {
                        Ok(nix::sys::wait::WaitStatus::Exited(_, code)) => return code == 0,
                        Ok(nix::sys::wait::WaitStatus::Signaled(_, _, _)) => return false,
                        Ok(_) => continue,
                        Err(nix::errno::Errno::EINTR) => continue,
                        Err(_) => return false,
                    }
                },
                Err(_) => false,
            }
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{CStr, CString};
    use std::fs::{self, OpenOptions};
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};

    use nix::mount::{MntFlags, MsFlags, mount, umount2};
    use nix::sched::{CloneFlags, unshare};
    use nix::sys::wait::{WaitStatus, waitpid};
    use nix::unistd::{ForkResult, chdir, execve, fork, getgid, getuid, pivot_root};

    use super::{Enforcement, SANDBOX_CHILD_ENV, SandboxSpec, env_keys};
    use crate::error::{BuildError, Result};

    // Automatic pre-main hook on Linux so both CLI binaries and `cargo test`
    // binaries handle self-reexec cleanly without waiting for `main()`.
    #[used]
    #[unsafe(link_section = ".init_array")]
    static SANDBOX_INIT_HOOK: extern "C" fn() = sandbox_init_entry;

    extern "C" fn sandbox_init_entry() {
        // SAFETY: `getenv` with a static NUL-terminated C string is safe before main().
        let ptr = unsafe { libc::getenv(c"HILANG_SANDBOX_CHILD".as_ptr()) };
        if ptr.is_null() {
            return;
        }
        // SAFETY: `getenv` returned a valid NUL-terminated string from `environ`.
        let raw = unsafe { CStr::from_ptr(ptr) };
        let Ok(encoded) = raw.to_str() else {
            unsafe { libc::_exit(125) };
        };
        if let Err(e) = sandbox_child(encoded) {
            let msg = format!("hilang sandbox: {e}\n");
            // SAFETY: writing an error message directly to stderr fd 2.
            unsafe {
                libc::write(2, msg.as_ptr().cast(), msg.len());
                libc::_exit(125);
            }
        }
        unsafe { libc::_exit(0) };
    }

    pub fn start_sandboxed(
        spec: &SandboxSpec,
        stdin: Stdio,
        stdout: Stdio,
        stderr: Stdio,
    ) -> Result<(Child, Enforcement)> {
        let self_exe = std::env::current_exe()
            .map_err(|e| BuildError::Sandbox(format!("current_exe: {e}")))?;
        let encoded = serde_json::to_string(spec)?;

        let mut cmd = Command::new(self_exe);
        cmd.env_clear()
            .env(SANDBOX_CHILD_ENV, encoded)
            .stdin(stdin)
            .stdout(stdout)
            .stderr(stderr);

        let child = cmd
            .spawn()
            .map_err(|e| BuildError::Sandbox(format!("spawn sandbox child: {e}")))?;

        let read_only = spec.binds.iter().map(|b| b.target.clone()).collect();
        let seccomp = if seccomp_arch() != 0 {
            "socket(2) for any family but AF_UNIX fails with EACCES".to_string()
        } else {
            String::new()
        };

        let enforcement = Enforcement {
            kind: "linux-namespaces".to_string(),
            namespaces: vec![
                "user".to_string(),
                "mount".to_string(),
                "network".to_string(),
                "pid".to_string(),
                "ipc".to_string(),
                "uts".to_string(),
            ],
            root: "pivot_root into a private directory holding only the declared inputs at /work"
                .to_string(),
            read_only,
            network: "empty network namespace (loopback down, no interfaces)".to_string(),
            seccomp,
            no_new_privs: true,
            env: env_keys(&spec.env),
        };
        Ok((child, enforcement))
    }

    pub fn sandbox_child(encoded: &str) -> Result<()> {
        let spec: SandboxSpec = serde_json::from_str(encoded)?;
        if spec.argv.is_empty() {
            return Err(BuildError::Sandbox("empty command argv".into()));
        }

        // Die if the parent build process dies.
        // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGKILL)` is always safe on Linux.
        unsafe {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0);
        }

        let host_uid = getuid().as_raw();
        let host_gid = getgid().as_raw();

        // Enter all 6 Linux namespaces.
        unshare(
            CloneFlags::CLONE_NEWUSER
                | CloneFlags::CLONE_NEWNS
                | CloneFlags::CLONE_NEWNET
                | CloneFlags::CLONE_NEWPID
                | CloneFlags::CLONE_NEWIPC
                | CloneFlags::CLONE_NEWUTS,
        )
        .map_err(|e| BuildError::Sandbox(format!("unshare 6 namespaces: {e}")))?;

        // Map UID 0 -> host UID and GID 0 -> host GID (disabling setgroups first).
        fs::write("/proc/self/setgroups", b"deny")
            .map_err(|e| BuildError::Sandbox(format!("write /proc/self/setgroups: {e}")))?;
        fs::write("/proc/self/uid_map", format!("0 {host_uid} 1\n"))
            .map_err(|e| BuildError::Sandbox(format!("write /proc/self/uid_map: {e}")))?;
        fs::write("/proc/self/gid_map", format!("0 {host_gid} 1\n"))
            .map_err(|e| BuildError::Sandbox(format!("write /proc/self/gid_map: {e}")))?;

        // Fork so the sandboxed command runs as PID 1 inside the new PID namespace.
        // SAFETY: This re-executed child is single-threaded prior to main().
        match unsafe { fork() }.map_err(|e| BuildError::Sandbox(format!("fork pidns: {e}")))? {
            ForkResult::Parent { child } => loop {
                match waitpid(child, None) {
                    Ok(WaitStatus::Exited(_, code)) => unsafe { libc::_exit(code) },
                    Ok(WaitStatus::Signaled(_, sig, _)) => unsafe {
                        libc::_exit(128 + sig as i32)
                    },
                    Ok(_) => continue,
                    Err(nix::errno::Errno::EINTR) => continue,
                    Err(_) => unsafe { libc::_exit(125) },
                }
            },
            ForkResult::Child => {
                // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGKILL)` is always safe on Linux.
                unsafe {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0);
                }
                enter_filesystem_and_exec(&spec)
            }
        }
    }

    fn enter_filesystem_and_exec(spec: &SandboxSpec) -> Result<()> {
        let root = Path::new(&spec.root);

        // Prevent mount propagation back to the host namespace.
        mount(
            None::<&str>,
            "/",
            None::<&str>,
            MsFlags::MS_REC | MsFlags::MS_PRIVATE,
            None::<&str>,
        )
        .map_err(|e| BuildError::Sandbox(format!("make mounts private: {e}")))?;

        // `pivot_root` requires the new root to be a mount point.
        mount(
            Some(root),
            root,
            None::<&str>,
            MsFlags::MS_BIND | MsFlags::MS_REC,
            None::<&str>,
        )
        .map_err(|e| BuildError::Sandbox(format!("bind root: {e}")))?;

        for b in &spec.binds {
            let rel_target = b.target.trim_start_matches('/');
            bind_read_only(Path::new(&b.host), &root.join(rel_target))
                .map_err(|e| BuildError::Sandbox(format!("bind {}: {e}", b.host)))?;
        }

        // Private writable tmpfs on /tmp.
        let tmp = root.join("tmp");
        fs::create_dir_all(&tmp)?;
        mount(
            Some("tmpfs"),
            &tmp,
            Some("tmpfs"),
            MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
            Some("size=1g,mode=1777"),
        )
        .map_err(|e| BuildError::Sandbox(format!("mount /tmp: {e}")))?;

        // Pivot into the private root and detach the host root filesystem.
        let old = root.join(".oldroot");
        fs::create_dir_all(&old)?;
        fs::set_permissions(&old, fs::Permissions::from_mode(0o700))?;
        pivot_root(root, &old).map_err(|e| BuildError::Sandbox(format!("pivot_root: {e}")))?;
        chdir("/").map_err(|e| BuildError::Sandbox(format!("chdir /: {e}")))?;
        umount2("/.oldroot", MntFlags::MNT_DETACH)
            .map_err(|e| BuildError::Sandbox(format!("detach old root: {e}")))?;
        fs::remove_dir("/.oldroot")?;

        let work_dir = if spec.dir.is_empty() {
            Path::new("/work").to_path_buf()
        } else {
            Path::new("/work").join(&spec.dir)
        };
        chdir(&work_dir)
            .map_err(|e| BuildError::Sandbox(format!("chdir {}: {e}", work_dir.display())))?;

        // Lock down privileges and install the 9-instruction cBPF seccomp filter.
        // SAFETY: valid prctl call.
        let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
        if rc != 0 {
            return Err(BuildError::Sandbox(format!(
                "no_new_privs: {}",
                std::io::Error::last_os_error()
            )));
        }
        install_seccomp()?;

        let argv0 = look_path(&spec.argv[0], &spec.env)?;
        let c_argv0 = CString::new(argv0)
            .map_err(|e| BuildError::Sandbox(format!("argv0 contains NUL: {e}")))?;
        let c_args: Vec<CString> = spec
            .argv
            .iter()
            .map(|a| {
                CString::new(a.as_str())
                    .map_err(|e| BuildError::Sandbox(format!("arg contains NUL: {e}")))
            })
            .collect::<Result<_>>()?;
        let c_env: Vec<CString> = spec
            .env
            .iter()
            .map(|e| {
                CString::new(e.as_str())
                    .map_err(|err| BuildError::Sandbox(format!("env contains NUL: {err}")))
            })
            .collect::<Result<_>>()?;

        match execve(&c_argv0, &c_args, &c_env) {
            Ok(never) => match never {},
            Err(e) => Err(BuildError::Sandbox(format!("execve: {e}"))),
        }
    }

    fn bind_read_only(host: &Path, target: &Path) -> Result<()> {
        let meta = fs::metadata(host)?;
        if meta.is_dir() {
            fs::create_dir_all(target)?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let _ = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(target)?;
        }

        mount(
            Some(host),
            target,
            None::<&str>,
            MsFlags::MS_BIND | MsFlags::MS_REC,
            None::<&str>,
        )
        .map_err(|e| BuildError::Sandbox(format!("bind mount {}: {e}", host.display())))?;

        // Preserve mount flags locked by the kernel inside a user namespace.
        let c_target = CString::new(target.as_os_str().as_encoded_bytes())
            .map_err(|e| BuildError::Sandbox(format!("path contains NUL: {e}")))?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        // SAFETY: `c_target` is valid NUL-terminated and `st` is writable.
        if unsafe { libc::statvfs(c_target.as_ptr(), &mut st) } != 0 {
            return Err(BuildError::Sandbox(format!(
                "statvfs {}: {}",
                target.display(),
                std::io::Error::last_os_error()
            )));
        }

        let mut flags = MsFlags::MS_BIND | MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY;
        let locked: &[(u64, MsFlags)] = &[
            (libc::ST_NOSUID, MsFlags::MS_NOSUID),
            (libc::ST_NODEV, MsFlags::MS_NODEV),
            (libc::ST_NOEXEC, MsFlags::MS_NOEXEC),
            (libc::ST_NOATIME, MsFlags::MS_NOATIME),
            (libc::ST_NODIRATIME, MsFlags::MS_NODIRATIME),
            (libc::ST_RELATIME, MsFlags::MS_RELATIME),
        ];
        for &(st_flag, ms_flag) in locked {
            if (st.f_flag & st_flag) != 0 {
                flags |= ms_flag;
            }
        }
        mount(None::<&str>, target, None::<&str>, flags, None::<&str>)
            .map_err(|e| BuildError::Sandbox(format!("remount ro {}: {e}", target.display())))?;
        Ok(())
    }

    fn look_path(name: &str, env: &[String]) -> Result<String> {
        if name.contains('/') {
            return Ok(name.to_string());
        }
        let path_val = env
            .iter()
            .rev()
            .find_map(|kv| kv.strip_prefix("PATH="))
            .unwrap_or("");
        for dir in path_val.split(':').filter(|s| !s.is_empty()) {
            let candidate = Path::new(dir).join(name);
            if let Ok(meta) = fs::metadata(&candidate)
                && !meta.is_dir()
                && (meta.permissions().mode() & 0o111) != 0
            {
                return Ok(candidate.to_string_lossy().into_owned());
            }
        }
        Err(BuildError::Sandbox(format!(
            "{name}: not found on the sandbox PATH {path_val:?}"
        )))
    }

    fn seccomp_arch() -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            0xc000_003e // AUDIT_ARCH_X86_64
        }
        #[cfg(target_arch = "aarch64")]
        {
            0xc000_00b7 // AUDIT_ARCH_AARCH64
        }
        #[cfg(target_arch = "riscv64")]
        {
            0xc000_00f3 // AUDIT_ARCH_RISCV64
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )))]
        {
            0
        }
    }

    /// Installs the 9-instruction cBPF seccomp filter blocking non-`AF_UNIX`
    /// `socket(2)` calls with `EACCES` and killing wrong-architecture syscalls.
    fn install_seccomp() -> Result<()> {
        let arch = seccomp_arch();
        if arch == 0 {
            return Ok(());
        }

        const BPF_LD: u16 = 0x00;
        const BPF_W: u16 = 0x00;
        const BPF_ABS: u16 = 0x20;
        const BPF_JMP: u16 = 0x05;
        const BPF_JEQ: u16 = 0x10;
        const BPF_K: u16 = 0x00;
        const BPF_RET: u16 = 0x06;

        const LD_ABS: u16 = BPF_LD | BPF_W | BPF_ABS;
        const JEQ: u16 = BPF_JMP | BPF_JEQ | BPF_K;
        const RET: u16 = BPF_RET | BPF_K;

        const SECCOMP_SET_MODE_FILTER: libc::c_ulong = 1;
        const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
        const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
        const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

        // struct seccomp_data: nr @ 0, arch @ 4, args[0] @ 16 (little-endian low word).
        let mut filter: [libc::sock_filter; 9] = [
            libc::sock_filter { code: LD_ABS, jt: 0, jf: 0, k: 4 },
            libc::sock_filter { code: JEQ, jt: 1, jf: 0, k: arch },
            libc::sock_filter { code: RET, jt: 0, jf: 0, k: SECCOMP_RET_KILL_PROCESS },
            libc::sock_filter { code: LD_ABS, jt: 0, jf: 0, k: 0 },
            libc::sock_filter { code: JEQ, jt: 0, jf: 3, k: libc::SYS_socket as u32 },
            libc::sock_filter { code: LD_ABS, jt: 0, jf: 0, k: 16 },
            libc::sock_filter { code: JEQ, jt: 1, jf: 0, k: libc::AF_UNIX as u32 },
            libc::sock_filter {
                code: RET,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ERRNO | (libc::EACCES as u32),
            },
            libc::sock_filter { code: RET, jt: 0, jf: 0, k: SECCOMP_RET_ALLOW },
        ];

        let prog = libc::sock_fprog {
            len: filter.len() as u16,
            filter: filter.as_mut_ptr(),
        };

        // SAFETY: `prog` points to the 9-instruction valid cBPF program on the stack.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_seccomp,
                SECCOMP_SET_MODE_FILTER,
                0 as libc::c_ulong,
                &prog as *const libc::sock_fprog,
            )
        };
        if rc != 0 {
            return Err(BuildError::Sandbox(format!(
                "seccomp filter: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }
}
