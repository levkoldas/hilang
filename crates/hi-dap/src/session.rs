//! Unified debug session abstraction and target-aware launcher with automatic
//! native `ptrace` -> MIR reference interpreter fallback.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hi_compiler::{Options as CompilerOptions, host_triple};

use crate::debuginfo::{ProgramInfo, elf_triple};
use crate::eval::ScopeResolver;
use crate::interp_backend::InterpSession;
use crate::native::{
    AttachConfig, NativeConfig, native_supported, try_attach_native, try_launch_native,
};
use crate::protocol::{
    AttachArgs, Breakpoint, DataBreakpointAccessType, DataBreakpointInfo, LaunchArgs, LaunchInfo,
    ScopeGroup, StackFrame, ThreadInfo, Variable,
};
use crate::scopes::{HiModule, canonical_path_string};

/// Execution resume mode for a debug session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    Start,
    Continue,
    Next,
    StepIn,
    StepOut,
}

/// Captured program output emitted after a run finishes (used by the interpreter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputEvent {
    pub category: String,
    pub text: String,
}

/// Terminal state of a finished debugged program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExitState {
    pub output: Vec<OutputEvent>,
    /// Process exit status (`0..=255`), or `-1` if terminated without an exit code.
    pub code: i64,
}

/// Result of resuming a debugged program: either a stop point or program exit.
#[derive(Debug, Clone)]
pub struct StopState {
    pub reason: String,
    pub thread: i64,
    pub description: String,
    pub hits: Vec<i64>,
    pub done: Option<ExitState>,
}

impl StopState {
    pub fn exited(done: ExitState) -> Self {
        Self {
            reason: String::new(),
            thread: 0,
            description: String::new(),
            hits: Vec::new(),
            done: Some(done),
        }
    }

    pub fn stopped(reason: impl Into<String>, thread: i64) -> Self {
        Self {
            reason: reason.into(),
            thread,
            description: String::new(),
            hits: Vec::new(),
            done: None,
        }
    }
}

/// Callback used by backends to stream live program/adapter output as DAP events.
pub type OutputSink = Arc<dyn Fn(&str, &str) + Send + Sync>;

/// Specification for installing one data breakpoint / watchpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataBreakpointSpec {
    pub data_id: String,
    pub access_type: DataBreakpointAccessType,
}

/// One launched or attached debug session (either native Linux `ptrace` or MIR interpreter).
pub trait DebugSession: Send + Sync {
    /// Replaces all line breakpoints for `path`.
    fn set_breakpoints(&self, path: &str, lines: &[usize]) -> Vec<Breakpoint>;
    /// Replaces all function breakpoints.
    fn set_function_breakpoints(&self, names: &[String]) -> Vec<Breakpoint>;
    /// Returns data breakpoint metadata for variable or address `name` in `frame`.
    fn data_breakpoint_info(&self, _frame: i64, _name: &str) -> Result<DataBreakpointInfo, String> {
        Ok(DataBreakpointInfo {
            data_id: None,
            description: "data breakpoints are not supported by this session".to_owned(),
            access_types: None,
            can_persist: Some(false),
        })
    }
    /// Replaces all active data breakpoints / watchpoints.
    fn set_data_breakpoints(&self, specs: &[DataBreakpointSpec]) -> Vec<Breakpoint> {
        specs
            .iter()
            .map(|_| Breakpoint {
                id: 0,
                verified: false,
                line: 0,
                message: Some("data breakpoints are not supported by this session".to_owned()),
                source: None,
            })
            .collect()
    }
    /// Resumes `thread` under `mode` until the program stops or terminates.
    fn resume(&self, mode: StepMode, thread: i64) -> StopState;
    /// Interrupts a currently running program.
    fn pause(&self) -> Result<(), String>;
    /// Returns live threads (callable while running or stopped).
    fn threads(&self) -> Vec<ThreadInfo>;
    /// Returns the call stack for `thread`, innermost frame first.
    fn stack_trace(&self, thread: i64) -> Result<Vec<StackFrame>, String>;
    /// Returns the DAP scopes (`Locals`, `Proof`, `EffectRow`, `Grade`, `Region`) for `frame`.
    fn scopes(&self, frame: i64) -> Result<Vec<ScopeGroup>, String>;
    /// Executes `f` with a variable resolver for `frame` (`0` = innermost frame).
    fn eval_in(
        &self,
        frame: i64,
        f: &mut dyn FnMut(ScopeResolver<'_>) -> Result<(), String>,
    ) -> Result<(), String>;
    /// Assigns the value of HILANG expression `value` to parameter `name` in `frame`.
    fn set_variable(&self, frame: i64, name: &str, value: &str) -> Result<Variable, String>;
    /// Terminates the debugged program and releases all resources.
    fn stop(&self);
    /// Detaches from an attached target (or stops a launched target) on `disconnect`.
    fn detach(&self) {
        self.stop();
    }
}

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const WASM_MAGIC: &[u8; 4] = b"\0asm";

/// Launches a HILANG source file, compiled ELF64 executable, or `.wasm` module
/// (with embedded `hilang.manifest` virtual scopes), choosing native Linux
/// `ptrace` debugging when supported and gracefully falling back to the MIR
/// reference interpreter for non-host targets, Wasm, or when `ptrace` is restricted.
pub fn launch(
    args: &LaunchArgs,
    output: OutputSink,
) -> Result<(Box<dyn DebugSession>, LaunchInfo), String> {
    if args.program.is_empty() {
        return Err("launch: no program".to_owned());
    }
    let dir = if args.cwd.is_empty() {
        std::env::current_dir().map_err(|e| format!("launch: {e}"))?
    } else {
        PathBuf::from(&args.cwd)
    };
    let program_path = {
        let p = PathBuf::from(&args.program);
        if p.is_absolute() { p } else { dir.join(p) }
    };
    let data = std::fs::read(&program_path)
        .map_err(|e| format!("launch: {}: {e}", program_path.display()))?;

    if data.starts_with(ELF_MAGIC) {
        launch_executable(args, &program_path, &data, &dir, output)
    } else if data.starts_with(WASM_MAGIC) {
        launch_wasm(args, &program_path, &data, &dir)
    } else {
        launch_source(args, &program_path, &data, &dir, output)
    }
}

/// Attaches to an already-running Linux process by PID via `PTRACE_SEIZE` /
/// `PTRACE_ATTACH`, loading DWARF 5 debug info and `.note.hilang.manifest`
/// virtual scopes from `/proc/<pid>/exe`.
pub fn attach(
    args: &AttachArgs,
    output: OutputSink,
) -> Result<(Box<dyn DebugSession>, LaunchInfo), String> {
    if args.pid <= 0 {
        return Err("attach: pid must be a positive process ID".to_owned());
    }
    let pid = i32::try_from(args.pid)
        .map_err(|_| format!("attach: pid {} out of range", args.pid))?;
    if !native_supported() {
        return Err("attach: native ptrace attach is only supported on Linux x86_64 and aarch64"
            .to_owned());
    }

    let dir = if args.cwd.is_empty() {
        std::env::current_dir().map_err(|e| format!("attach: {e}"))?
    } else {
        PathBuf::from(&args.cwd)
    };

    let proc_exe = PathBuf::from(format!("/proc/{pid}/exe"));
    let exe_resolved = std::fs::read_link(&proc_exe).unwrap_or_else(|_| proc_exe.clone());
    let image = std::fs::read(&proc_exe)
        .map_err(|e| format!("attach: reading {}: {e}", proc_exe.display()))?;

    let mut primary = Vec::new();
    if !args.program.is_empty() {
        let p = PathBuf::from(&args.program);
        primary.push(if p.is_absolute() { p } else { dir.join(p) });
    }
    primary.push(dir.clone());
    if let Some(parent) = exe_resolved.parent() {
        primary.push(parent.to_path_buf());
    }

    let (prog, hi) = read_debug_info(&image, &primary, &args.module_path, &dir)
        .map_err(|e| format!("attach: {}: {e}", exe_resolved.display()))?;

    let target = hi
        .as_ref()
        .map(|h| h.target.clone())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| elf_triple(prog.arch).to_owned());

    let display_program = if !args.program.is_empty() {
        args.program.clone()
    } else {
        exe_resolved.to_string_lossy().into_owned()
    };

    let cfg = AttachConfig {
        pid,
        prog,
        hi,
        stop_on_entry: args.stop_on_entry,
        output,
    };
    let (sess, attached_pid) =
        try_attach_native(cfg).map_err(|e| format!("attach: pid {pid}: {}", e.message()))?;

    let info = LaunchInfo {
        mode: "native".to_owned(),
        program: display_program,
        target: Some(target),
        pid: Some(attached_pid),
        reason: None,
    };
    Ok((sess, info))
}

fn launch_wasm(
    args: &LaunchArgs,
    wasm_path: &Path,
    image: &[u8],
    dir: &Path,
) -> Result<(Box<dyn DebugSession>, LaunchInfo), String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut push_candidate = |p: PathBuf| {
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    };
    push_candidate(wasm_path.with_extension("hi"));

    let mut search_dirs: Vec<PathBuf> = vec![dir.to_path_buf()];
    if let Some(parent) = wasm_path.parent()
        && !search_dirs.contains(&parent.to_path_buf())
    {
        search_dirs.push(parent.to_path_buf());
    }
    for mp in &args.module_path {
        let p = PathBuf::from(mp);
        let full = if p.is_absolute() { p } else { dir.join(p) };
        if !search_dirs.contains(&full) {
            search_dirs.push(full);
        }
    }
    for sd in &search_dirs {
        if let Ok(rd) = std::fs::read_dir(sd) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("hi") {
                    push_candidate(p);
                }
            }
        }
    }

    let Some((hi_mod, core_data)) = HiModule::from_artifact_with_core(image, &candidates)
        .map_err(|e| format!("launch: {}: {e}", wasm_path.display()))?
    else {
        return Err(format!(
            "launch: {}: Wasm module has no embedded hilang.manifest section",
            wasm_path.display()
        ));
    };

    let target = if !args.target.is_empty() {
        args.target.clone()
    } else if !hi_mod.target.is_empty() {
        hi_mod.target.clone()
    } else {
        "wasm32-wasi".to_owned()
    };

    let (sess, program_display) = if let Some(src) = hi_mod.src.clone() {
        let src_path = hi_mod
            .src_path
            .clone()
            .unwrap_or_else(|| wasm_path.to_path_buf());
        let display = src_path.to_string_lossy().into_owned();
        let s = InterpSession::new_with_hi(
            src_path,
            src,
            Some(hi_mod),
            &target,
            &args.module_path,
            &args.args,
            args.stop_on_entry,
            args.opt,
        )?;
        (s, display)
    } else {
        let display = wasm_path.to_string_lossy().into_owned();
        let s = InterpSession::from_core_module(
            wasm_path.to_path_buf(),
            core_data,
            hi_mod,
            &target,
            &args.args,
            args.stop_on_entry,
            args.opt,
        )?;
        (s, display)
    };

    let info = LaunchInfo {
        mode: "interpreter".to_owned(),
        program: program_display,
        target: Some(target),
        pid: None,
        reason: Some(
            "Wasm module launched under MIR reference interpreter with embedded hilang.manifest virtual scopes"
                .to_owned(),
        ),
    };
    Ok((Box::new(sess), info))
}

fn launch_source(
    args: &LaunchArgs,
    program_path: &Path,
    src: &[u8],
    dir: &Path,
    output: OutputSink,
) -> Result<(Box<dyn DebugSession>, LaunchInfo), String> {
    let host_res = host_triple(false);
    let target = if args.target.is_empty() {
        match &host_res {
            Ok(h) => h.clone(),
            Err(e) => return Err(format!("launch: {e}")),
        }
    } else {
        args.target.clone()
    };

    if let Some(why) = native_unsupported(&target, &host_res) {
        let sess = InterpSession::new(
            program_path.to_path_buf(),
            src.to_vec(),
            &target,
            &args.module_path,
            &args.args,
            args.stop_on_entry,
            args.opt,
        )?;
        let info = LaunchInfo {
            mode: "interpreter".to_owned(),
            program: program_path.to_string_lossy().into_owned(),
            target: Some(target),
            pid: None,
            reason: Some(why),
        };
        return Ok((Box::new(sess), info));
    }

    // Compile HILANG source to a host ELF64 executable with full DWARF 5 + manifest.
    let mut copts = CompilerOptions {
        target: target.clone(),
        emit: "elf".to_owned(),
        module_paths: args.module_path.iter().map(PathBuf::from).collect(),
        source_path: Some(program_path.to_path_buf()),
        ..CompilerOptions::default()
    };
    if let Some(opt) = args.opt {
        copts.opt = opt;
    }

    let (image, _rep) = hi_compiler::compile(src, &copts)
        .map_err(|e| format!("launch: {e}"))?;

    let tmp_dir = create_temp_dir("hidap")?;
    let stem = program_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "program".to_owned());
    let exe_path = tmp_dir.join(stem);
    if let Err(e) = write_executable(&exe_path, &image) {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return Err(format!("launch: {e}"));
    }

    let (prog, hi) = match read_debug_info(
        &image,
        &[program_path.to_path_buf()],
        &args.module_path,
        dir,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(format!("launch: {}: {e}", exe_path.display()));
        }
    };

    let cleanup_dir = tmp_dir.clone();
    let cfg = NativeConfig {
        exe: exe_path.clone(),
        prog,
        hi,
        args: args.args.clone(),
        dir: dir.to_path_buf(),
        stop_on_entry: args.stop_on_entry,
        cleanup: Some(Box::new(move || {
            let _ = std::fs::remove_dir_all(&cleanup_dir);
        })),
        output,
    };

    match try_launch_native(cfg) {
        Ok((sess, pid)) => {
            let info = LaunchInfo {
                mode: "native".to_owned(),
                program: program_path.to_string_lossy().into_owned(),
                target: Some(target),
                pid: Some(pid),
                reason: None,
            };
            Ok((sess, info))
        }
        Err(native_err) if native_err.is_ptrace_restricted() => {
            // Graceful automatic fallback to the MIR reference interpreter!
            let _ = std::fs::remove_dir_all(&tmp_dir);
            let sess = InterpSession::new(
                program_path.to_path_buf(),
                src.to_vec(),
                &target,
                &args.module_path,
                &args.args,
                args.stop_on_entry,
                args.opt,
            )?;
            let info = LaunchInfo {
                mode: "interpreter".to_owned(),
                program: program_path.to_string_lossy().into_owned(),
                target: Some(target),
                pid: None,
                reason: Some(format!(
                    "ptrace is restricted ({}); fell back to MIR reference interpreter",
                    native_err.message()
                )),
            };
            Ok((Box::new(sess), info))
        }
        Err(native_err) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            Err(format!("launch: {}: {}", exe_path.display(), native_err.message()))
        }
    }
}

fn launch_executable(
    args: &LaunchArgs,
    exe_path: &Path,
    image: &[u8],
    dir: &Path,
    output: OutputSink,
) -> Result<(Box<dyn DebugSession>, LaunchInfo), String> {
    let primary = vec![
        dir.to_path_buf(),
        exe_path.parent().unwrap_or(dir).to_path_buf(),
    ];
    let (prog, hi) = read_debug_info(image, &primary, &args.module_path, dir)
        .map_err(|e| format!("launch: {}: {e}", exe_path.display()))?;

    let host_res = host_triple(false);
    let target = hi
        .as_ref()
        .map(|h| h.target.clone())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| elf_triple(prog.arch).to_owned());

    if let Some(why) = native_unsupported(&target, &host_res) {
        let Some(hi_mod) = hi else {
            return Err(format!(
                "launch: {}: {why}, and the binary has no embedded manifest for interpreter fallback",
                exe_path.display()
            ));
        };
        let Some(src) = hi_mod.src else {
            return Err(format!(
                "launch: {}: {why}, and the source compiled into it is not found for the interpreter",
                exe_path.display()
            ));
        };
        let src_path = hi_mod
            .src_path
            .unwrap_or_else(|| exe_path.to_path_buf());
        let sess = InterpSession::new(
            src_path.clone(),
            src,
            &target,
            &args.module_path,
            &args.args,
            args.stop_on_entry,
            args.opt,
        )?;
        let info = LaunchInfo {
            mode: "interpreter".to_owned(),
            program: src_path.to_string_lossy().into_owned(),
            target: Some(target),
            pid: None,
            reason: Some(why),
        };
        return Ok((Box::new(sess), info));
    }

    // Keep source bytes/path handy in case ptrace is restricted and we need to fall back.
    let fallback_src = hi
        .as_ref()
        .and_then(|h| h.src.clone().map(|s| (h.src_path.clone().unwrap_or_else(|| exe_path.to_path_buf()), s)));

    let cfg = NativeConfig {
        exe: exe_path.to_path_buf(),
        prog,
        hi,
        args: args.args.clone(),
        dir: dir.to_path_buf(),
        stop_on_entry: args.stop_on_entry,
        cleanup: None,
        output,
    };

    match try_launch_native(cfg) {
        Ok((sess, pid)) => {
            let info = LaunchInfo {
                mode: "native".to_owned(),
                program: exe_path.to_string_lossy().into_owned(),
                target: Some(target),
                pid: Some(pid),
                reason: None,
            };
            Ok((sess, info))
        }
        Err(native_err) if native_err.is_ptrace_restricted() => {
            if let Some((src_path, src)) = fallback_src {
                let sess = InterpSession::new(
                    src_path.clone(),
                    src,
                    &target,
                    &args.module_path,
                    &args.args,
                    args.stop_on_entry,
                    args.opt,
                )?;
                let info = LaunchInfo {
                    mode: "interpreter".to_owned(),
                    program: src_path.to_string_lossy().into_owned(),
                    target: Some(target),
                    pid: None,
                    reason: Some(format!(
                        "ptrace is restricted ({}); fell back to MIR reference interpreter",
                        native_err.message()
                    )),
                };
                return Ok((Box::new(sess), info));
            }
            Err(format!("launch: {}: {}", exe_path.display(), native_err.message()))
        }
        Err(native_err) => Err(format!(
            "launch: {}: {}",
            exe_path.display(),
            native_err.message()
        )),
    }
}

/// Reads an ELF executable's DWARF 5 debug information and embedded HILANG
/// manifest, and resolves source file paths.
pub fn read_debug_info(
    image: &[u8],
    primary: &[PathBuf],
    module_path: &[String],
    dir: &Path,
) -> Result<(ProgramInfo, Option<HiModule>), String> {
    let mut prog = ProgramInfo::load(image)?;
    let abs = |p: &Path| -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            dir.join(p)
        }
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    for c in primary {
        let mut p = abs(c);
        if p.is_dir() && !prog.primary.is_empty() {
            p = p.join(&prog.primary);
        }
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }

    let hi = HiModule::from_artifact(image, &candidates)?;
    let primary_path = hi
        .as_ref()
        .and_then(|h| h.src_path.clone())
        .or_else(|| candidates.iter().find(|c| c.is_file()).cloned());

    let primary_name = prog.primary.clone();
    let mod_dirs: Vec<PathBuf> = module_path.iter().map(|d| abs(Path::new(d))).collect();

    prog.locate_files(|name| {
        if name.is_empty() {
            return String::new();
        }
        let p = Path::new(name);
        if p.is_absolute() {
            return canonical_path_string(p);
        }
        if name == primary_name
            && let Some(pp) = &primary_path
        {
            return canonical_path_string(pp);
        }
        for md in &mod_dirs {
            let candidate = md.join(name);
            if candidate.is_file() {
                return canonical_path_string(&candidate);
            }
        }
        canonical_path_string(&dir.join(name))
    });

    Ok((prog, hi))
}

fn native_unsupported(
    target: &str,
    host_res: &Result<String, hi_compiler::CompileError>,
) -> Option<String> {
    let host = match host_res {
        Ok(h) => h.as_str(),
        Err(e) => return Some(e.to_string()),
    };
    if !native_supported() {
        return Some(format!(
            "native debugging is implemented for x86_64 and aarch64 Linux hosts, not {host}"
        ));
    }
    if target != host {
        return Some(format!(
            "the host ({host}) cannot run {target} code natively; the interpreter stops only at source function calls"
        ));
    }
    None
}

fn create_temp_dir(prefix: &str) -> Result<PathBuf, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("{prefix}-{pid}-{seq}"));
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("creating temp dir: {e}")),
        }
    }
    Err("could not allocate temporary directory".to_owned())
}

fn write_executable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("writing {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("chmod {}: {e}", path.display()))?;
    }
    Ok(())
}
