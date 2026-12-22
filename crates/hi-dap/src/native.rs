//! Native Linux `ptrace` + DWARF 5 debugger (`x86_64` and `aarch64`).
//!
//! Uses `nix::sys::ptrace`, `nix::sys::wait`, `nix::sys::signal`, `gimli`, and
//! `object` to launch compiled HILANG ELF64 executables under `PTRACE_TRACEME`,
//! manage software breakpoints (`int3` / `brk #0`), single-step machine code,
//! unwind call stacks via `.eh_frame`, evaluate DWARF 5 parameter locations,
//! inspect/mutate registers and memory, and expose HILANG virtual manifest scopes.

use std::path::PathBuf;

use crate::debuginfo::ProgramInfo;
use crate::scopes::HiModule;
use crate::session::{DebugSession, OutputSink};

/// Configuration for launching a compiled executable natively under `ptrace`.
pub struct NativeConfig {
    pub exe: PathBuf,
    pub prog: ProgramInfo,
    pub hi: Option<HiModule>,
    pub args: Vec<String>,
    pub dir: PathBuf,
    pub stop_on_entry: bool,
    pub cleanup: Option<Box<dyn FnOnce() + Send>>,
    pub output: OutputSink,
}

/// Configuration for attaching to an already-running process under `ptrace`.
pub struct AttachConfig {
    pub pid: i32,
    pub prog: ProgramInfo,
    pub hi: Option<HiModule>,
    pub stop_on_entry: bool,
    pub output: OutputSink,
}

/// Error returned when native `ptrace` launch fails.
#[derive(Debug)]
pub enum NativeLaunchError {
    /// Kernel/container policy (Yama `ptrace_scope`, seccomp, etc.) denied `ptrace`.
    PtraceRestricted(String),
    /// Non-permission launch error.
    Other(String),
}

impl NativeLaunchError {
    #[must_use]
    pub fn is_ptrace_restricted(&self) -> bool {
        matches!(self, Self::PtraceRestricted(_))
    }

    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::PtraceRestricted(s) | Self::Other(s) => s.as_str(),
        }
    }
}

/// Reports whether native `ptrace` debugging is compiled for this host.
#[must_use]
pub const fn native_supported() -> bool {
    cfg!(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))
}

/// Attempts to launch `cfg` natively under Linux `ptrace`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn try_launch_native(
    cfg: NativeConfig,
) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
    linux_impl::launch_native(cfg)
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub fn try_launch_native(
    _cfg: NativeConfig,
) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
    Err(NativeLaunchError::PtraceRestricted(
        "native ptrace debugging is only implemented for Linux x86_64 and aarch64".to_owned(),
    ))
}

/// Attempts to attach to a running process natively under Linux `ptrace`
/// (`PTRACE_SEIZE` with `PTRACE_ATTACH` fallback).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn try_attach_native(
    cfg: AttachConfig,
) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
    linux_impl::attach_native(cfg)
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub fn try_attach_native(
    _cfg: AttachConfig,
) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
    Err(NativeLaunchError::PtraceRestricted(
        "native ptrace attach is only implemented for Linux x86_64 and aarch64".to_owned(),
    ))
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_impl {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{self, Read};
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};

    use hashbrown::HashMap;
    use nix::errno::Errno;
    use nix::libc;
    use nix::sys::ptrace;
    use nix::sys::signal::{Signal, kill};
    use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
    use nix::unistd::Pid;
    use parking_lot::Mutex;

    use crate::debuginfo::{
        Frame, LocError, MachineState, ParamInfo, Place, ProgramInfo, RegSet, SLOT_LIVE, SLOT_NONE,
    };
    use crate::eval::{DVal, ScopeResolver, base_type, eval_string};
    use crate::protocol::{
        Breakpoint, DataBreakpointAccessType, DataBreakpointInfo, ScopeGroup, Source, StackFrame,
        ThreadInfo, Variable,
    };
    use crate::scopes::{HiModule, canonical_path_string, empty_virtual_scopes};
    use crate::session::{
        DataBreakpointSpec, DebugSession, ExitState, OutputEvent, OutputSink, StepMode, StopState,
    };

    use super::{AttachConfig, NativeConfig, NativeLaunchError};

    #[derive(Debug, Clone, Copy)]
    pub(super) struct HwWatch {
        pub id: i64,
        pub addr: u64,
        pub len: u8,
        pub access: DataBreakpointAccessType,
    }

    // -----------------------------------------------------------------------
    // Architecture-specific trap / register glue
    // -----------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod arch {
        use super::*;

        pub const TRAP_INSTR: &[u8] = &[0xCC];
        pub const SYSCALL_INSTR: &[u8] = &[0x0F, 0x05];
        pub const TRAP_CODE: i32 = 0x80; // SI_KERNEL
        pub const TRAP_ADVANCES_PC: bool = true;

        pub fn pc_of(r: &libc::user_regs_struct) -> u64 {
            r.rip
        }

        pub fn reg_set_of(r: &libc::user_regs_struct) -> RegSet {
            let mut s = RegSet::default();
            let cols = [
                r.rax, r.rdx, r.rcx, r.rbx, r.rsi, r.rdi, r.rbp, r.rsp, r.r8, r.r9, r.r10, r.r11,
                r.r12, r.r13, r.r14, r.r15, r.rip,
            ];
            for (col, val) in cols.into_iter().enumerate() {
                s.set(col as u64, val);
            }
            s
        }

        pub fn reg_field_mut(r: &mut libc::user_regs_struct, col: u64) -> Option<&mut u64> {
            match col {
                0 => Some(&mut r.rax),
                1 => Some(&mut r.rdx),
                2 => Some(&mut r.rcx),
                3 => Some(&mut r.rbx),
                4 => Some(&mut r.rsi),
                5 => Some(&mut r.rdi),
                6 => Some(&mut r.rbp),
                7 => Some(&mut r.rsp),
                8 => Some(&mut r.r8),
                9 => Some(&mut r.r9),
                10 => Some(&mut r.r10),
                11 => Some(&mut r.r11),
                12 => Some(&mut r.r12),
                13 => Some(&mut r.r13),
                14 => Some(&mut r.r14),
                15 => Some(&mut r.r15),
                16 => Some(&mut r.rip),
                _ => None,
            }
        }

        pub fn read_vector(tid: i32, k: usize) -> Result<u64, String> {
            let fp = ptrace::getregset::<ptrace::regset::NT_PRFPREG>(Pid::from_raw(tid))
                .map_err(|e| format!("vector registers of thread {tid}: {e}"))?;
            if k >= 16 {
                return Err(format!("invalid xmm register {k}"));
            }
            let lo = u64::from(fp.xmm_space[k * 4]);
            let hi = u64::from(fp.xmm_space[k * 4 + 1]);
            Ok(lo | (hi << 32))
        }

        pub fn write_vector(tid: i32, k: usize, w: u64) -> Result<(), String> {
            let pid = Pid::from_raw(tid);
            let mut fp = ptrace::getregset::<ptrace::regset::NT_PRFPREG>(pid)
                .map_err(|e| format!("vector registers of thread {tid}: {e}"))?;
            if k >= 16 {
                return Err(format!("invalid xmm register {k}"));
            }
            fp.xmm_space[k * 4] = w as u32;
            fp.xmm_space[k * 4 + 1] = (w >> 32) as u32;
            ptrace::setregset::<ptrace::regset::NT_PRFPREG>(pid, fp)
                .map_err(|e| format!("setting vector registers of thread {tid}: {e}"))
        }

        fn debugreg_offset(idx: usize) -> ptrace::AddressType {
            let base = std::mem::offset_of!(libc::user, u_debugreg);
            (base + idx * std::mem::size_of::<libc::c_ulonglong>()) as ptrace::AddressType
        }

        pub fn apply_watchpoints(tid: i32, slots: &[Option<HwWatch>; 4]) -> Result<(), String> {
            let pid = Pid::from_raw(tid);
            let mut dr7: u64 = 0;
            for (i, slot) in slots.iter().enumerate() {
                let addr = slot.map_or(0, |w| w.addr);
                ptrace::write_user(pid, debugreg_offset(i), addr as libc::c_long)
                    .map_err(|e| format!("setting DR{i} on thread {tid}: {e}"))?;
                if let Some(w) = slot {
                    // Local enable bit L_i = bit 2*i.
                    dr7 |= 1u64 << (2 * i);
                    // R/W condition bits at 16 + 4*i: 0b01 = write-only, 0b11 = read/write.
                    let rw: u64 = match w.access {
                        DataBreakpointAccessType::Write => 0b01,
                        DataBreakpointAccessType::Read | DataBreakpointAccessType::ReadWrite => {
                            0b11
                        }
                    };
                    // Length bits at 18 + 4*i: 0b00=1B, 0b01=2B, 0b11=4B, 0b10=8B.
                    let len_bits: u64 = match w.len {
                        1 => 0b00,
                        2 => 0b01,
                        4 => 0b11,
                        _ => 0b10,
                    };
                    dr7 |= (rw | (len_bits << 2)) << (16 + 4 * i);
                }
            }
            ptrace::write_user(pid, debugreg_offset(6), 0)
                .map_err(|e| format!("clearing DR6 on thread {tid}: {e}"))?;
            ptrace::write_user(pid, debugreg_offset(7), dr7 as libc::c_long)
                .map_err(|e| format!("setting DR7 on thread {tid}: {e}"))?;
            Ok(())
        }

        pub fn check_watchpoint_hit(
            tid: i32,
            slots: &[Option<HwWatch>; 4],
        ) -> Result<Vec<i64>, String> {
            if slots.iter().all(Option::is_none) {
                return Ok(Vec::new());
            }
            let pid = Pid::from_raw(tid);
            let dr6 = ptrace::read_user(pid, debugreg_offset(6))
                .map_err(|e| format!("reading DR6 on thread {tid}: {e}"))?
                as u64;
            let mut hits = Vec::new();
            for (i, slot) in slots.iter().enumerate() {
                if (dr6 & (1u64 << i)) != 0
                    && let Some(w) = slot
                {
                    hits.push(w.id);
                }
            }
            if !hits.is_empty() {
                let _ = ptrace::write_user(pid, debugreg_offset(6), 0);
            }
            Ok(hits)
        }

        pub fn clear_watchpoints(tid: i32) {
            let pid = Pid::from_raw(tid);
            let _ = ptrace::write_user(pid, debugreg_offset(7), 0);
            let _ = ptrace::write_user(pid, debugreg_offset(6), 0);
            for i in 0..4 {
                let _ = ptrace::write_user(pid, debugreg_offset(i), 0);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod arch {
        use super::*;

        pub const TRAP_INSTR: &[u8] = &[0x00, 0x00, 0x20, 0xD4]; // brk #0
        pub const SYSCALL_INSTR: &[u8] = &[0x01, 0x00, 0x00, 0xD4]; // svc #0
        pub const TRAP_CODE: i32 = 1; // TRAP_BRKPT
        pub const TRAP_ADVANCES_PC: bool = false;

        pub fn pc_of(r: &libc::user_regs_struct) -> u64 {
            r.pc
        }

        pub fn reg_set_of(r: &libc::user_regs_struct) -> RegSet {
            let mut s = RegSet::default();
            for (col, &val) in r.regs.iter().enumerate() {
                s.set(col as u64, val);
            }
            s.set(31, r.sp);
            s.set(32, r.pc);
            s
        }

        pub fn reg_field_mut(r: &mut libc::user_regs_struct, col: u64) -> Option<&mut u64> {
            if col < 31 {
                Some(&mut r.regs[col as usize])
            } else if col == 31 {
                Some(&mut r.sp)
            } else if col == 32 {
                Some(&mut r.pc)
            } else {
                None
            }
        }

        pub fn read_vector(tid: i32, k: usize) -> Result<u64, String> {
            let fp = ptrace::getregset::<ptrace::regset::NT_PRFPREG>(Pid::from_raw(tid))
                .map_err(|e| format!("vector registers of thread {tid}: {e}"))?;
            if k >= 32 {
                return Err(format!("invalid v register {k}"));
            }
            Ok(fp.vregs[k] as u64)
        }

        pub fn write_vector(tid: i32, k: usize, w: u64) -> Result<(), String> {
            let pid = Pid::from_raw(tid);
            let mut fp = ptrace::getregset::<ptrace::regset::NT_PRFPREG>(pid)
                .map_err(|e| format!("vector registers of thread {tid}: {e}"))?;
            if k >= 32 {
                return Err(format!("invalid v register {k}"));
            }
            fp.vregs[k] = (fp.vregs[k] & !u128::from(u64::MAX)) | u128::from(w);
            ptrace::setregset::<ptrace::regset::NT_PRFPREG>(pid, fp)
                .map_err(|e| format!("setting vector registers of thread {tid}: {e}"))
        }

        pub fn apply_watchpoints(_tid: i32, slots: &[Option<HwWatch>; 4]) -> Result<(), String> {
            if slots.iter().any(Option::is_some) {
                return Err(
                    "hardware debug-register watchpoints are implemented for x86_64 Linux"
                        .to_owned(),
                );
            }
            Ok(())
        }

        pub fn check_watchpoint_hit(
            _tid: i32,
            _slots: &[Option<HwWatch>; 4],
        ) -> Result<Vec<i64>, String> {
            Ok(Vec::new())
        }

        pub fn clear_watchpoints(_tid: i32) {}
    }

    const AT_ENTRY: u64 = 9;
    const DISPLAYED_STRING: u64 = 256;
    const EVALUATED_STRING: u64 = 1 << 16;

    struct ThreadState {
        tid: i32,
        sig: Option<Signal>,
        at_bp: bool,
        running: bool,
        stepping: bool,
        newborn: bool,
        stop_sent: bool,
    }

    struct Site {
        orig: Vec<u8>,
        users: BTreeSet<i64>,
        temps: usize,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum EvKind {
        Step,
        Break,
        Watch,
        Signal,
        Pause,
        Exit,
        Clone,
        Newborn,
        ThreadEnd,
        Deliver,
    }

    #[derive(Debug, Clone)]
    struct StopEvent {
        kind: EvKind,
        tid: i32,
        addr: u64,
        sig: Option<Signal>,
        exit_code: Option<i64>,
        term_sig: Option<Signal>,
        watch_hits: Vec<i64>,
    }

    #[derive(Debug, Clone)]
    struct FrameRef {
        tid: i32,
        frame: Frame,
        inline_idx: Option<usize>,
        name: String,
        file: String,
        line: usize,
        col: usize,
    }

    struct LocalVal {
        name: String,
        ty: String,
        param: ParamInfo,
        arg_idx: usize,
        is_float: bool,
        val: Result<u64, LocError>,
    }

    struct TracerCore {
        prog: ProgramInfo,
        hi: Option<HiModule>,
        child: Option<Child>,
        pid: i32,
        attached: bool,
        seized: bool,
        bias: u64,
        stop_on_entry: bool,
        output: OutputSink,
        readers: Vec<JoinHandle<()>>,
        tids_shared: Arc<Mutex<Vec<i32>>>,
        paused: Arc<AtomicBool>,
        ending: Arc<AtomicBool>,

        live: BTreeMap<i32, ThreadState>,
        sites: HashMap<u64, Site>,
        watchpoints: [Option<HwWatch>; 4],
        line_bps: HashMap<String, Vec<i64>>,
        bp_addrs: HashMap<i64, Vec<u64>>,
        func_bps: HashMap<i64, String>,
        hidden: HashMap<i32, usize>,
        next_id: i64,
        cur: i32,
        frame_refs: Vec<FrameRef>,
        unwound: HashMap<i32, Vec<Frame>>,
        done: Option<ExitState>,
    }

    impl TracerCore {
        fn start(mut cfg: NativeConfig, tids_shared: Arc<Mutex<Vec<i32>>>, paused: Arc<AtomicBool>, ending: Arc<AtomicBool>) -> Result<Self, NativeLaunchError> {
            let mut cmd = Command::new(&cfg.exe);
            cmd.args(&cfg.args)
                .current_dir(&cfg.dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());

            // SAFETY: pre_exec runs between fork and exec in the child; setpgid and
            // ptrace::traceme() are async-signal-safe syscalls. Placing the tracee in its
            // own process group isolates waitpid(-self.pid) from concurrent tracer sessions.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setpgid(0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    ptrace::traceme().map_err(|e| io::Error::from_raw_os_error(e as i32))
                });
            }

            let mut child = cmd.spawn().map_err(|e| {
                if matches!(e.raw_os_error(), Some(libc::EPERM | libc::EACCES)) {
                    NativeLaunchError::PtraceRestricted(e.to_string())
                } else {
                    NativeLaunchError::Other(e.to_string())
                }
            })?;

            let pid = child.id() as i32;
            let mut readers = Vec::new();
            if let Some(stdout) = child.stdout.take() {
                let sink = Arc::clone(&cfg.output);
                readers.push(thread::spawn(move || forward_pipe(stdout, "stdout", sink)));
            }
            if let Some(stderr) = child.stderr.take() {
                let sink = Arc::clone(&cfg.output);
                readers.push(thread::spawn(move || forward_pipe(stderr, "stderr", sink)));
            }

            // Wait for initial SIGTRAP on execve.
            let ws = match wait_for_tid(pid) {
                Ok((_, ws)) => ws,
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    join_handles(readers);
                    return Err(classify_errno_err(e));
                }
            };

            if !matches!(ws, WaitStatus::Stopped(_, Signal::SIGTRAP)) {
                let _ = child.kill();
                let _ = child.wait();
                join_handles(readers);
                return Err(NativeLaunchError::Other(format!(
                    "the program did not stop at exec (status {ws:?})"
                )));
            }

            let opts = ptrace::Options::PTRACE_O_TRACECLONE | ptrace::Options::PTRACE_O_EXITKILL;
            if let Err(e) = ptrace::setoptions(Pid::from_raw(pid), opts) {
                let _ = child.kill();
                let _ = child.wait();
                join_handles(readers);
                return Err(classify_errno(e));
            }

            let entry = match aux_entry(pid) {
                Ok(e) => e,
                Err(msg) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    join_handles(readers);
                    return Err(NativeLaunchError::Other(msg));
                }
            };
            let bias = entry.wrapping_sub(cfg.prog.entry);

            let mut live = BTreeMap::new();
            live.insert(
                pid,
                ThreadState {
                    tid: pid,
                    sig: None,
                    at_bp: false,
                    running: false,
                    stepping: false,
                    newborn: false,
                    stop_sent: false,
                },
            );
            *tids_shared.lock() = vec![pid];

            // Note: cleanup is held by NativeSession outside TracerCore.
            let _ = cfg.cleanup.take();

            Ok(Self {
                prog: cfg.prog,
                hi: cfg.hi,
                child: Some(child),
                pid,
                attached: false,
                seized: false,
                bias,
                stop_on_entry: cfg.stop_on_entry,
                output: cfg.output,
                readers,
                tids_shared,
                paused,
                ending,
                live,
                sites: HashMap::new(),
                watchpoints: [None; 4],
                line_bps: HashMap::new(),
                bp_addrs: HashMap::new(),
                func_bps: HashMap::new(),
                hidden: HashMap::new(),
                next_id: 0,
                cur: pid,
                frame_refs: Vec::new(),
                unwound: HashMap::new(),
                done: None,
            })
        }

        fn attach(
            cfg: AttachConfig,
            tids_shared: Arc<Mutex<Vec<i32>>>,
            paused: Arc<AtomicBool>,
            ending: Arc<AtomicBool>,
        ) -> Result<Self, NativeLaunchError> {
            let pid = cfg.pid;
            let raw_pid = Pid::from_raw(pid);
            let opts = ptrace::Options::PTRACE_O_TRACECLONE;

            let seized = match ptrace::seize(raw_pid, opts) {
                Ok(()) => {
                    if let Err(e) = ptrace::interrupt(raw_pid) {
                        let _ = ptrace::detach(raw_pid, None);
                        return Err(classify_errno(e));
                    }
                    true
                }
                Err(Errno::EINVAL | Errno::EIO | Errno::ENOSYS) => {
                    ptrace::attach(raw_pid).map_err(classify_errno)?;
                    false
                }
                Err(e) => return Err(classify_errno(e)),
            };

            // Wait for the attached main thread to stop.
            let ws = match wait_for_tid(pid) {
                Ok((_, ws)) => ws,
                Err(e) => {
                    let _ = ptrace::detach(raw_pid, None);
                    return Err(classify_errno_err(e));
                }
            };
            if matches!(ws, WaitStatus::Exited(_, _) | WaitStatus::Signaled(_, _, _)) {
                return Err(NativeLaunchError::Other(format!(
                    "target process {pid} exited during attach ({ws:?})"
                )));
            }
            if !seized && let Err(e) = ptrace::setoptions(raw_pid, opts) {
                let _ = ptrace::detach(raw_pid, None);
                return Err(classify_errno(e));
            }

            let entry = match aux_entry(pid) {
                Ok(e) => e,
                Err(msg) => {
                    let _ = ptrace::detach(raw_pid, None);
                    return Err(NativeLaunchError::Other(msg));
                }
            };
            let bias = entry.wrapping_sub(cfg.prog.entry);

            let mut live = BTreeMap::new();
            live.insert(
                pid,
                ThreadState {
                    tid: pid,
                    sig: None,
                    at_bp: false,
                    running: false,
                    stepping: false,
                    newborn: false,
                    stop_sent: false,
                },
            );

            // Also attach any pre-existing secondary threads from /proc/<pid>/task.
            if let Ok(entries) = std::fs::read_dir(format!("/proc/{pid}/task")) {
                for ent in entries.flatten() {
                    let Ok(tid) = ent.file_name().to_string_lossy().parse::<i32>() else {
                        continue;
                    };
                    if tid == pid || live.contains_key(&tid) {
                        continue;
                    }
                    let tpid = Pid::from_raw(tid);
                    let attached_ok = if seized {
                        ptrace::seize(tpid, opts).is_ok() && ptrace::interrupt(tpid).is_ok()
                    } else {
                        ptrace::attach(tpid).is_ok()
                    };
                    if attached_ok
                        && let Ok((_, tws)) = wait_for_tid(tid)
                        && !matches!(
                            tws,
                            WaitStatus::Exited(_, _) | WaitStatus::Signaled(_, _, _)
                        )
                    {
                        if !seized {
                            let _ = ptrace::setoptions(tpid, opts);
                        }
                        live.insert(
                            tid,
                            ThreadState {
                                tid,
                                sig: None,
                                at_bp: false,
                                running: false,
                                stepping: false,
                                newborn: false,
                                stop_sent: false,
                            },
                        );
                    }
                }
            }

            *tids_shared.lock() = live.keys().copied().collect();

            Ok(Self {
                prog: cfg.prog,
                hi: cfg.hi,
                child: None,
                pid,
                attached: true,
                seized,
                bias,
                stop_on_entry: cfg.stop_on_entry,
                output: cfg.output,
                readers: Vec::new(),
                tids_shared,
                paused,
                ending,
                live,
                sites: HashMap::new(),
                watchpoints: [None; 4],
                line_bps: HashMap::new(),
                bp_addrs: HashMap::new(),
                func_bps: HashMap::new(),
                hidden: HashMap::new(),
                next_id: 0,
                cur: pid,
                frame_refs: Vec::new(),
                unwound: HashMap::new(),
                done: None,
            })
        }

        fn publish_threads(&self) {
            let tids: Vec<i32> = self.live.keys().copied().collect();
            *self.tids_shared.lock() = tids;
        }

        fn mem_tid(&self) -> i32 {
            if let Some(t) = self.live.get(&self.cur)
                && !t.running
            {
                return t.tid;
            }
            for t in self.live.values() {
                if !t.running {
                    return t.tid;
                }
            }
            self.pid
        }

        fn peek(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
            peek_bytes(self.mem_tid(), addr, out)
        }

        fn poke(&self, addr: u64, data: &[u8]) -> Result<(), String> {
            poke_bytes(self.mem_tid(), addr, data)
        }

        fn word(&self, addr: u64) -> Result<u64, String> {
            let mut buf = [0u8; 8];
            self.peek(addr, &mut buf)?;
            Ok(u64::from_le_bytes(buf))
        }

        fn code(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
            self.peek(addr, out)?;
            let end = addr.saturating_add(out.len() as u64);
            for (&at, site) in &self.sites {
                for (j, &b) in site.orig.iter().enumerate() {
                    let p = at.wrapping_add(j as u64);
                    if p >= addr && p < end {
                        out[(p - addr) as usize] = b;
                    }
                }
            }
            Ok(())
        }

        fn regs(&self, tid: i32) -> Result<libc::user_regs_struct, String> {
            ptrace::getregs(Pid::from_raw(tid))
                .map_err(|e| format!("registers of thread {tid}: {e}"))
        }

        fn pc(&self, tid: i32) -> Result<u64, String> {
            Ok(arch::pc_of(&self.regs(tid)?))
        }

        fn set_pc(&self, tid: i32, pc: u64) -> Result<(), String> {
            let mut r = self.regs(tid)?;
            let abi = self
                .prog
                .abi
                .ok_or_else(|| "unsupported architecture ABI".to_owned())?;
            if let Some(slot) = arch::reg_field_mut(&mut r, abi.pc) {
                *slot = pc;
            }
            ptrace::setregs(Pid::from_raw(tid), r)
                .map_err(|e| format!("setting pc of thread {tid}: {e}"))
        }

        fn insert_site(&mut self, addr: u64) -> Result<(), String> {
            if self.sites.contains_key(&addr) {
                return Ok(());
            }
            let mut orig = vec![0u8; arch::TRAP_INSTR.len()];
            self.peek(addr, &mut orig)?;
            self.poke(addr, arch::TRAP_INSTR)?;
            self.sites.insert(
                addr,
                Site {
                    orig,
                    users: BTreeSet::new(),
                    temps: 0,
                },
            );
            Ok(())
        }

        fn release_site(&mut self, addr: u64) -> Result<(), String> {
            let should_remove = self
                .sites
                .get(&addr)
                .is_some_and(|s| s.users.is_empty() && s.temps == 0);
            if !should_remove {
                return Ok(());
            }
            if let Some(site) = self.sites.remove(&addr) {
                self.poke(addr, &site.orig)?;
            }
            Ok(())
        }

        fn resume_thread(&mut self, tid: i32, step: bool) -> Result<(), String> {
            let t = self
                .live
                .get_mut(&tid)
                .ok_or_else(|| format!("no thread {tid}"))?;
            let sig = t.sig.take();
            let pid = Pid::from_raw(tid);
            let res = if step {
                ptrace::step(pid, sig)
            } else {
                ptrace::cont(pid, sig)
            };
            res.map_err(|e| format!("resuming thread {tid}: {e}"))?;
            t.running = true;
            t.stepping = step;
            Ok(())
        }

        fn observe(&mut self, tid: i32, ws: WaitStatus) -> Result<StopEvent, String> {
            let is_new = !self.live.contains_key(&tid);
            if is_new {
                self.live.insert(
                    tid,
                    ThreadState {
                        tid,
                        sig: None,
                        at_bp: false,
                        running: false,
                        stepping: false,
                        newborn: true,
                        stop_sent: false,
                    },
                );
                self.publish_threads();
            }
            let stepping = {
                let t = self.live.get_mut(&tid).unwrap();
                t.running = false;
                let st = t.stepping;
                t.stepping = false;
                st
            };

            match ws {
                WaitStatus::Exited(_, code) => {
                    self.live.remove(&tid);
                    self.publish_threads();
                    if tid == self.pid {
                        Ok(StopEvent {
                            kind: EvKind::Exit,
                            tid,
                            addr: 0,
                            sig: None,
                            exit_code: Some(i64::from(code)),
                            term_sig: None,
                            watch_hits: Vec::new(),
                        })
                    } else {
                        Ok(StopEvent {
                            kind: EvKind::ThreadEnd,
                            tid,
                            addr: 0,
                            sig: None,
                            exit_code: None,
                            term_sig: None,
                            watch_hits: Vec::new(),
                        })
                    }
                }
                WaitStatus::Signaled(_, sig, _) => {
                    self.live.remove(&tid);
                    self.publish_threads();
                    if tid == self.pid {
                        Ok(StopEvent {
                            kind: EvKind::Exit,
                            tid,
                            addr: 0,
                            sig: Some(sig),
                            exit_code: None,
                            term_sig: Some(sig),
                            watch_hits: Vec::new(),
                        })
                    } else {
                        Ok(StopEvent {
                            kind: EvKind::ThreadEnd,
                            tid,
                            addr: 0,
                            sig: Some(sig),
                            exit_code: None,
                            term_sig: None,
                            watch_hits: Vec::new(),
                        })
                    }
                }
                WaitStatus::PtraceEvent(_, Signal::SIGTRAP, event)
                    if event == ptrace::Event::PTRACE_EVENT_CLONE as i32 =>
                {
                    let new_tid = ptrace::getevent(Pid::from_raw(tid))
                        .map_err(|e| format!("thread {tid}: clone event: {e}"))?
                        as i32;
                    self.live.entry(new_tid).or_insert(ThreadState {
                        tid: new_tid,
                        sig: None,
                        at_bp: false,
                        running: true,
                        stepping: false,
                        newborn: true,
                        stop_sent: false,
                    });
                    self.publish_threads();
                    if let Some(t) = self.live.get_mut(&tid) {
                        t.stepping = stepping;
                    }
                    Ok(StopEvent {
                        kind: EvKind::Clone,
                        tid,
                        addr: 0,
                        sig: None,
                        exit_code: None,
                        term_sig: None,
                        watch_hits: Vec::new(),
                    })
                }
                WaitStatus::PtraceEvent(_, _, event)
                    if event == ptrace::Event::PTRACE_EVENT_STOP as i32 =>
                {
                    let newborn = self.live.get(&tid).is_some_and(|t| t.newborn);
                    if newborn {
                        if let Some(t) = self.live.get_mut(&tid) {
                            t.newborn = false;
                        }
                        return Ok(StopEvent {
                            kind: EvKind::Newborn,
                            tid,
                            addr: 0,
                            sig: None,
                            exit_code: None,
                            term_sig: None,
                            watch_hits: Vec::new(),
                        });
                    }
                    Ok(StopEvent {
                        kind: EvKind::Pause,
                        tid,
                        addr: 0,
                        sig: None,
                        exit_code: None,
                        term_sig: None,
                        watch_hits: Vec::new(),
                    })
                }
                WaitStatus::Stopped(_, sig) => {
                    let newborn = self.live.get(&tid).is_some_and(|t| t.newborn);
                    if newborn && sig == Signal::SIGSTOP {
                        if let Some(t) = self.live.get_mut(&tid) {
                            t.newborn = false;
                        }
                        return Ok(StopEvent {
                            kind: EvKind::Newborn,
                            tid,
                            addr: 0,
                            sig: None,
                            exit_code: None,
                            term_sig: None,
                            watch_hits: Vec::new(),
                        });
                    }
                    match sig {
                        Signal::SIGTRAP => {
                            let si = ptrace::getsiginfo(Pid::from_raw(tid))
                                .map_err(|e| format!("siginfo of thread {tid}: {e}"))?;
                            let pc = self.pc(tid)?;
                            let at = if arch::TRAP_ADVANCES_PC {
                                pc.wrapping_sub(arch::TRAP_INSTR.len() as u64)
                            } else {
                                pc
                            };
                            if self.sites.contains_key(&at) && si.si_code == arch::TRAP_CODE {
                                if at != pc {
                                    self.set_pc(tid, at)?;
                                }
                                return Ok(StopEvent {
                                    kind: EvKind::Break,
                                    tid,
                                    addr: at,
                                    sig: None,
                                    exit_code: None,
                                    term_sig: None,
                                    watch_hits: Vec::new(),
                                });
                            }
                            let watch_hits = arch::check_watchpoint_hit(tid, &self.watchpoints)?;
                            if !watch_hits.is_empty() {
                                return Ok(StopEvent {
                                    kind: EvKind::Watch,
                                    tid,
                                    addr: pc,
                                    sig: None,
                                    exit_code: None,
                                    term_sig: None,
                                    watch_hits,
                                });
                            }
                            if stepping {
                                return Ok(StopEvent {
                                    kind: EvKind::Step,
                                    tid,
                                    addr: pc,
                                    sig: None,
                                    exit_code: None,
                                    term_sig: None,
                                    watch_hits: Vec::new(),
                                });
                            }
                            if let Some(t) = self.live.get_mut(&tid) {
                                t.sig = Some(sig);
                            }
                            Ok(StopEvent {
                                kind: EvKind::Signal,
                                tid,
                                addr: pc,
                                sig: Some(sig),
                                exit_code: None,
                                term_sig: None,
                                watch_hits: Vec::new(),
                            })
                        }
                        Signal::SIGSTOP => Ok(StopEvent {
                            kind: EvKind::Pause,
                            tid,
                            addr: 0,
                            sig: Some(sig),
                            exit_code: None,
                            term_sig: None,
                            watch_hits: Vec::new(),
                        }),
                        Signal::SIGSEGV
                        | Signal::SIGBUS
                        | Signal::SIGFPE
                        | Signal::SIGILL
                        | Signal::SIGABRT
                        | Signal::SIGSYS => {
                            if let Some(t) = self.live.get_mut(&tid) {
                                t.sig = Some(sig);
                            }
                            Ok(StopEvent {
                                kind: EvKind::Signal,
                                tid,
                                addr: 0,
                                sig: Some(sig),
                                exit_code: None,
                                term_sig: None,
                                watch_hits: Vec::new(),
                            })
                        }
                        other => {
                            if let Some(t) = self.live.get_mut(&tid) {
                                t.sig = Some(other);
                                t.stepping = stepping;
                            }
                            Ok(StopEvent {
                                kind: EvKind::Deliver,
                                tid,
                                addr: 0,
                                sig: Some(other),
                                exit_code: None,
                                term_sig: None,
                                watch_hits: Vec::new(),
                            })
                        }
                    }
                }
                other => Err(format!("thread {tid}: unexpected wait status {other:?}")),
            }
        }

        fn step_over(&mut self, tid: i32) -> Result<StopEvent, String> {
            let pc = self.pc(tid)?;
            let orig = self.sites.get(&pc).map(|s| s.orig.clone());
            if let Some(ref bytes) = orig {
                self.poke(pc, bytes)?;
            }
            let ev = self.step_alone(tid)?;
            if ev.kind == EvKind::Exit {
                return Ok(ev);
            }
            if orig.is_some() && self.sites.contains_key(&pc) {
                self.poke(pc, arch::TRAP_INSTR)?;
            }
            Ok(ev)
        }

        fn step_alone(&mut self, tid: i32) -> Result<StopEvent, String> {
            loop {
                self.resume_thread(tid, true)?;
                let (got, ws) = wait_for_tid(tid).map_err(|e| format!("waiting: {e}"))?;
                let ev = self.observe(got, ws)?;
                if matches!(ev.kind, EvKind::Clone | EvKind::Deliver) {
                    continue;
                }
                return Ok(ev);
            }
        }

        fn at_syscall(&self, tid: i32) -> Result<bool, String> {
            let pc = self.pc(tid)?;
            let mut buf = vec![0u8; arch::SYSCALL_INSTR.len()];
            self.code(pc, &mut buf)?;
            Ok(buf.as_slice() == arch::SYSCALL_INSTR)
        }

        fn run(&mut self, cur: i32, step: bool) -> Result<StopEvent, String> {
            if !self.live.contains_key(&cur) {
                return Err(format!("no thread {cur}"));
            }
            self.unwound.clear();
            self.hidden.clear();

            let tids: Vec<i32> = self.live.keys().copied().collect();
            for tid in tids {
                let at_bp = self.live.get(&tid).is_some_and(|t| t.at_bp);
                if !at_bp {
                    continue;
                }
                if let Some(t) = self.live.get_mut(&tid) {
                    t.at_bp = false;
                }
                let ev = self.step_over(tid)?;
                if ev.kind != EvKind::Step {
                    self.cur = ev.tid;
                    return Ok(ev);
                }
                if tid == cur && step {
                    return Ok(ev);
                }
            }

            let others = if step { self.at_syscall(cur)? } else { true };
            self.resume_thread(cur, step)?;
            if others {
                let other_tids: Vec<i32> = self
                    .live
                    .iter()
                    .filter(|&(&tid, t)| tid != cur && !t.running)
                    .map(|(&tid, _)| tid)
                    .collect();
                for tid in other_tids {
                    self.resume_thread(tid, false)?;
                }
            }

            let wait_target = if self.attached { -1 } else { -self.pid };
            loop {
                let (tid, ws) = wait_for_tid(wait_target).map_err(|e| format!("waiting: {e}"))?;
                let ev = self.observe(tid, ws)?;
                match ev.kind {
                    EvKind::ThreadEnd => continue,
                    EvKind::Clone | EvKind::Deliver => {
                        let st = self.live.get(&tid).is_some_and(|t| t.stepping);
                        self.resume_thread(tid, st)?;
                        continue;
                    }
                    EvKind::Newborn => {
                        if self.watchpoints.iter().any(Option::is_some) {
                            let _ = arch::apply_watchpoints(tid, &self.watchpoints);
                        }
                        if others {
                            self.resume_thread(tid, false)?;
                        }
                        continue;
                    }
                    EvKind::Pause => {
                        self.paused.store(false, Ordering::SeqCst);
                    }
                    EvKind::Exit => return Ok(ev),
                    _ => {}
                }
                self.cur = ev.tid;
                self.stop_all(ev.tid)?;
                return Ok(ev);
            }
        }

        fn stop_all(&mut self, except: i32) -> Result<(), String> {
            loop {
                let mut pending = Vec::new();
                let tids: Vec<i32> = self.live.keys().copied().collect();
                for tid in tids {
                    if tid == except {
                        continue;
                    }
                    let Some(t) = self.live.get_mut(&tid) else {
                        continue;
                    };
                    if !t.running {
                        continue;
                    }
                    if !t.newborn && !t.stop_sent {
                        if self.seized {
                            if let Err(e) = ptrace::interrupt(Pid::from_raw(tid))
                                && e != Errno::ESRCH
                            {
                                let r = unsafe {
                                    libc::syscall(libc::SYS_tgkill, self.pid, tid, libc::SIGSTOP)
                                };
                                if r != 0 {
                                    let e2 = Errno::last();
                                    if e2 != Errno::ESRCH {
                                        return Err(format!("stopping thread {tid}: {e2}"));
                                    }
                                }
                            }
                        } else {
                            let r = unsafe {
                                libc::syscall(libc::SYS_tgkill, self.pid, tid, libc::SIGSTOP)
                            };
                            if r != 0 {
                                let e = Errno::last();
                                if e != Errno::ESRCH {
                                    return Err(format!("stopping thread {tid}: {e}"));
                                }
                            }
                        }
                        t.stop_sent = true;
                    }
                    pending.push(tid);
                }
                if pending.is_empty() {
                    return Ok(());
                }
                for tid in pending {
                    self.collect_stop(tid)?;
                }
            }
        }

        fn collect_stop(&mut self, tid: i32) -> Result<(), String> {
            loop {
                let (got, ws) = wait_for_tid(tid).map_err(|e| format!("waiting: {e}"))?;
                let ev = self.observe(got, ws)?;
                match ev.kind {
                    EvKind::Pause | EvKind::Newborn | EvKind::ThreadEnd => {
                        if let Some(t) = self.live.get_mut(&tid) {
                            t.stop_sent = false;
                        }
                        return Ok(());
                    }
                    EvKind::Exit => {
                        self.finish(&ev);
                        return Ok(());
                    }
                    EvKind::Signal | EvKind::Deliver => {}
                    _ => {}
                }
                if let Some(t) = self.live.get_mut(&tid) {
                    t.stepping = false;
                    let saved = t.sig.take();
                    self.resume_thread(tid, false)?;
                    if let Some(t2) = self.live.get_mut(&tid) {
                        t2.sig = saved;
                    }
                }
            }
        }

        fn finish(&mut self, ev: &StopEvent) -> ExitState {
            if let Some(done) = &self.done {
                return done.clone();
            }
            join_handles(std::mem::take(&mut self.readers));
            let mut exit = ExitState {
                output: Vec::new(),
                code: ev.exit_code.unwrap_or(-1),
            };
            if let Some(sig) = ev.term_sig {
                exit.code = 128 + i64::from(sig as i32);
                exit.output.push(OutputEvent {
                    category: "stderr".to_owned(),
                    text: format!("the program was terminated by {}\n", sig.as_str()),
                });
            }
            self.done = Some(exit.clone());
            exit
        }

        fn report(&mut self, ev: StopEvent) -> StopState {
            match ev.kind {
                EvKind::Exit => StopState::exited(self.finish(&ev)),
                EvKind::Break => {
                    if let Some(t) = self.live.get_mut(&ev.tid) {
                        t.at_bp = true;
                    }
                    self.breakpoint_stop(ev.tid, ev.addr)
                }
                EvKind::Watch => {
                    let mut st = StopState::stopped("data breakpoint", i64::from(ev.tid));
                    st.description = "hardware data watchpoint triggered".to_owned();
                    st.hits = ev.watch_hits;
                    st
                }
                EvKind::Signal => {
                    let mut st = StopState::stopped("exception", i64::from(ev.tid));
                    if let Some(sig) = ev.sig {
                        st.description = format!("signal {}", sig.as_str());
                    }
                    st
                }
                EvKind::Pause => StopState::stopped("pause", i64::from(ev.tid)),
                _ => StopState::stopped("step", i64::from(ev.tid)),
            }
        }

        fn breakpoint_stop(&mut self, tid: i32, addr: u64) -> StopState {
            let mut reason = "function breakpoint".to_owned();
            let mut hits = Vec::new();
            let mut fns = Vec::new();
            if let Some(site) = self.sites.get(&addr) {
                for &id in &site.users {
                    hits.push(id);
                    if let Some(name) = self.func_bps.get(&id) {
                        fns.push(name.clone());
                    } else {
                        reason = "breakpoint".to_owned();
                    }
                }
            }
            if reason == "function breakpoint" {
                let h = self.entered_at(addr.wrapping_sub(self.bias), &fns);
                self.hidden.insert(tid, h);
            }
            let mut st = StopState::stopped(reason, i64::from(tid));
            st.hits = hits;
            st
        }

        fn entered_at(&self, link: u64, fns: &[String]) -> usize {
            let fi = self.prog.func_idx_at(link);
            let chain = self.prog.inline_chain(fi, link);
            let Some(fi) = fi else {
                return 0;
            };
            let func = &self.prog.funcs[fi];
            let mut starting = 0usize;
            while starting < chain.len() && func.inlined[chain[starting]].entry == link {
                starting += 1;
            }
            for (i, &ii) in chain[..starting].iter().enumerate() {
                if fns.iter().any(|n| n == &func.inlined[ii].name) {
                    return i;
                }
            }
            starting
        }

        fn begin(&mut self, tid: i32) -> Result<StopState, String> {
            if self.attached {
                if self.stop_on_entry {
                    return Ok(StopState::stopped("entry", i64::from(tid)));
                }
                let ev = self.run(tid, false)?;
                return Ok(self.report(ev));
            }
            if !self.stop_on_entry {
                let ev = self.run(tid, false)?;
                return Ok(self.report(ev));
            }
            let mains = self.prog.entries_named("main");
            if mains.is_empty() {
                return Ok(StopState::stopped("entry", i64::from(tid)));
            }
            let target = mains[0].addr.wrapping_add(self.bias);
            let (mut st, reached) = self.run_until(tid, target, 0)?;
            if reached {
                st.reason = "entry".to_owned();
                let h = self.entered_at(mains[0].addr, &["main".to_owned()]);
                self.hidden.insert(tid, h);
            }
            Ok(st)
        }

        fn cfa_at(&self, tid: i32) -> Result<u64, String> {
            let r = self.regs(tid)?;
            let pc = arch::pc_of(&r);
            let regs = arch::reg_set_of(&r);
            let mem_tid = self.mem_tid();
            let read_word = |addr: u64| -> Result<u64, String> {
                let mut buf = [0u8; 8];
                peek_bytes(mem_tid, addr, &mut buf)?;
                Ok(u64::from_le_bytes(buf))
            };
            self.prog
                .cfa_at_with_mem(pc.wrapping_sub(self.bias), self.bias, &regs, &read_word)
        }

        fn run_until(&mut self, tid: i32, addr: u64, cfa: u64) -> Result<(StopState, bool), String> {
            self.insert_site(addr)?;
            if let Some(site) = self.sites.get_mut(&addr) {
                site.temps += 1;
            }
            let res = self.run_to_site(tid, addr, cfa);
            if let Some(site) = self.sites.get_mut(&addr) {
                site.temps = site.temps.saturating_sub(1);
            }
            if self.done.is_none() {
                let _ = self.release_site(addr);
            }
            res
        }

        fn run_to_site(
            &mut self,
            tid: i32,
            addr: u64,
            cfa: u64,
        ) -> Result<(StopState, bool), String> {
            loop {
                let ev = self.run(tid, false)?;
                if ev.kind != EvKind::Break || ev.addr != addr {
                    return Ok((self.report(ev), false));
                }
                let mut matched = ev.tid == tid;
                if matched && cfa != 0 {
                    matched = self.cfa_at(tid)? == cfa;
                }
                let has_users = self
                    .sites
                    .get(&addr)
                    .is_some_and(|s| !s.users.is_empty());
                if has_users {
                    return Ok((self.report(ev), matched));
                }
                if matched {
                    return Ok((StopState::stopped("step", i64::from(tid)), true));
                }
                if let Some(t) = self.live.get_mut(&ev.tid) {
                    t.at_bp = true;
                }
            }
        }

        fn step(&mut self, tid: i32, mode: StepMode, hidden: usize) -> Result<StopState, String> {
            let pc = self.pc(tid)?;
            let step_stop = StopState::stopped("step", i64::from(tid));
            let mut link = pc.wrapping_sub(self.bias);
            let mut fn0 = self.prog.func_idx_at(link);
            if fn0.is_none_or(|fi| !self.prog.funcs[fi].has_lines) {
                return self.step_out(tid, 0);
            }
            if mode == StepMode::StepIn && hidden > 0 {
                self.hidden.insert(tid, hidden - 1);
                return Ok(step_stop);
            }
            let mut cfa0 = self.cfa_at(tid)?;
            let chain0 = self.prog.inline_chain(fn0, link);
            let mut visible0: Vec<usize> = chain0[hidden.min(chain0.len())..].to_vec();
            let mut line0: Option<usize> = self.prog.row_at(link).map(|r| r.line);
            if hidden > 0 && hidden <= chain0.len() {
                let fi = fn0.unwrap();
                line0 = Some(self.prog.funcs[fi].inlined[chain0[hidden - 1]].call_line);
            }
            if mode == StepMode::StepOut && visible0.is_empty() {
                return self.step_out(tid, 0);
            }

            let stop_at = |core: &mut Self, link_addr: u64, entered: usize| -> StopState {
                let fi = core.prog.func_idx_at(link_addr);
                let ch = core.prog.inline_chain(fi, link_addr);
                let mut k = 0usize;
                if let Some(fi) = fi {
                    let func = &core.prog.funcs[fi];
                    while k < entered && k < ch.len() && func.inlined[ch[k]].entry == link_addr {
                        k += 1;
                    }
                }
                core.hidden.insert(tid, k);
                StopState::stopped("step", i64::from(tid))
            };

            loop {
                let ev = self.run(tid, true)?;
                if ev.kind != EvKind::Step {
                    return Ok(self.report(ev));
                }
                let pc = self.pc(tid)?;
                if self.sites.get(&pc).is_some_and(|s| !s.users.is_empty()) {
                    if let Some(t) = self.live.get_mut(&tid) {
                        t.at_bp = true;
                    }
                    return Ok(self.breakpoint_stop(tid, pc));
                }
                link = pc.wrapping_sub(self.bias);
                let cur_fn = self.prog.func_idx_at(link);
                let cfa = self.cfa_at(tid)?;
                let chain = self.prog.inline_chain(cur_fn, link);

                let entered_callee = cfa < cfa0
                    && (cur_fn != fn0
                        || cur_fn.is_some_and(|fi| link == self.prog.funcs[fi].low));

                if entered_callee {
                    // Entered a callee.
                    if mode == StepMode::StepIn
                        && cur_fn.is_some_and(|fi| self.prog.funcs[fi].has_lines)
                    {
                        if self.prog.is_stmt_start(link) {
                            return Ok(stop_at(self, link, chain.len()));
                        }
                        fn0 = cur_fn;
                        cfa0 = cfa;
                        visible0.clear();
                        line0 = None;
                        continue;
                    }
                    let frames = self.unwind(tid)?;
                    if frames.len() < 2 {
                        return Err(format!("no caller of the code at {link:#x}"));
                    }
                    let (st, reached) = self.run_until(tid, frames[1].pc, frames[1].cfa)?;
                    if !reached {
                        return Ok(st);
                    }
                    let pc = self.pc(tid)?;
                    link = pc.wrapping_sub(self.bias);
                    if mode != StepMode::StepOut
                        && self.prog.is_stmt_start(link)
                        && self.prog.inline_chain(fn0, link) == visible0
                        && let Some(row) = self.prog.row_at(link)
                        && Some(row.line) != line0
                    {
                        return Ok(stop_at(self, link, 0));
                    }
                } else if cur_fn == fn0 && cfa < cfa0 {
                    // Prologue stack frame allocation inside the current function.
                    cfa0 = cfa;
                    if mode != StepMode::StepOut
                        && self.prog.is_stmt_start(link)
                        && let Some(row) = self.prog.row_at(link)
                        && Some(row.line) != line0
                    {
                        return Ok(stop_at(self, link, 0));
                    }
                } else if cfa > cfa0 && cur_fn != fn0 {
                    // Returned from function.
                    if cur_fn.is_none_or(|fi| !self.prog.funcs[fi].has_lines) {
                        let ev = self.run(tid, false)?;
                        return Ok(self.report(ev));
                    }
                    return Ok(stop_at(self, link, 0));
                } else if cur_fn != fn0 {
                    // Tail call in same frame.
                    if cur_fn.is_none_or(|fi| !self.prog.funcs[fi].has_lines) {
                        return self.step_out(tid, 0);
                    }
                    if mode != StepMode::StepOut && self.prog.is_stmt_start(link) {
                        return Ok(stop_at(self, link, chain.len()));
                    }
                    fn0 = cur_fn;
                    visible0.clear();
                    line0 = None;
                } else if !inside_of(&chain, &visible0) {
                    let entered = chain.len().saturating_sub(common_calls(&chain, &visible0));
                    return Ok(stop_at(self, link, entered));
                } else if chain.len() > visible0.len() {
                    if mode == StepMode::StepIn && self.prog.is_stmt_start(link) {
                        return Ok(stop_at(self, link, 0));
                    }
                } else if mode != StepMode::StepOut
                    && self.prog.is_stmt_start(link)
                    && let Some(row) = self.prog.row_at(link)
                    && Some(row.line) != line0
                {
                    return Ok(stop_at(self, link, 0));
                }
            }
        }

        fn step_out(&mut self, tid: i32, hidden: usize) -> Result<StopState, String> {
            let pc = self.pc(tid)?;
            let link = pc.wrapping_sub(self.bias);
            let fi = self.prog.func_idx_at(link);
            if fi.is_some_and(|i| self.prog.funcs[i].has_lines)
                && self.prog.inline_chain(fi, link).len() > hidden
            {
                return self.step(tid, StepMode::StepOut, hidden);
            }
            let frames = self.unwind(tid)?;
            if frames.len() < 2
                || frames[1]
                    .func_idx
                    .is_none_or(|i| !self.prog.funcs[i].has_lines)
            {
                let ev = self.run(tid, false)?;
                return Ok(self.report(ev));
            }
            let (st, _) = self.run_until(tid, frames[1].pc, frames[1].cfa)?;
            Ok(st)
        }

        fn unwind(&mut self, tid: i32) -> Result<Vec<Frame>, String> {
            if let Some(cached) = self.unwound.get(&tid) {
                return Ok(cached.clone());
            }
            let r = self.regs(tid)?;
            let top = arch::reg_set_of(&r);
            let mem_tid = self.mem_tid();
            let reader = |addr: u64| -> Result<u64, String> {
                let mut buf = [0u8; 8];
                peek_bytes(mem_tid, addr, &mut buf)?;
                Ok(u64::from_le_bytes(buf))
            };
            let frames = self.prog.unwind(top, self.bias, &reader)?;
            self.unwound.insert(tid, frames.clone());
            Ok(frames)
        }

        fn frames(&mut self, tid: i32) -> Result<Vec<FrameRef>, String> {
            let frames = self.unwind(tid)?;
            let mut out = Vec::new();
            for (depth, f) in frames.into_iter().enumerate() {
                let link = f.lookup_pc(self.bias);
                let mut chain = self.prog.inline_chain(f.func_idx, link);
                let (mut file, mut line, mut col) = self
                    .prog
                    .row_at(link)
                    .map_or_else(|| (String::new(), 0, 0), |r| (r.file.clone(), r.line, r.col));

                if depth == 0
                    && let Some(&h) = self.hidden.get(&tid)
                {
                    let h = h.min(chain.len());
                    if h > 0
                        && let Some(fi) = f.func_idx
                    {
                        let c = &self.prog.funcs[fi].inlined[chain[h - 1]];
                        file = c.call_file.clone();
                        line = c.call_line;
                        col = c.call_col;
                        chain = chain[h..].to_vec();
                    }
                }

                if let Some(fi) = f.func_idx {
                    for ii in chain {
                        let c = &self.prog.funcs[fi].inlined[ii];
                        out.push(FrameRef {
                            tid,
                            frame: f.clone(),
                            inline_idx: Some(ii),
                            name: c.name.clone(),
                            file: file.clone(),
                            line,
                            col,
                        });
                        file = c.call_file.clone();
                        line = c.call_line;
                        col = c.call_col;
                    }
                }

                let name = f
                    .func_idx
                    .map_or_else(|| format!("{:#x}", f.pc), |fi| self.prog.funcs[fi].name.clone());
                out.push(FrameRef {
                    tid,
                    frame: f,
                    inline_idx: None,
                    name,
                    file,
                    line,
                    col,
                });
            }
            Ok(out)
        }

        fn frame_ref(&mut self, id: i64) -> Result<FrameRef, String> {
            if id == 0 {
                let refs = self.frames(self.cur)?;
                return refs
                    .into_iter()
                    .next()
                    .ok_or_else(|| "the program is not stopped in a frame".to_owned());
            }
            let idx = usize::try_from(id).map_err(|_| format!("unknown frame {id}"))?;
            if idx < 1 || idx > self.frame_refs.len() {
                return Err(format!("unknown frame {id}"));
            }
            Ok(self.frame_refs[idx - 1].clone())
        }

        fn add_breakpoint(&mut self, id: i64, addrs: &[u64]) -> Result<(), String> {
            for &a in addrs {
                let runtime_addr = a.wrapping_add(self.bias);
                self.insert_site(runtime_addr)?;
                if let Some(site) = self.sites.get_mut(&runtime_addr) {
                    site.users.insert(id);
                }
                self.bp_addrs.entry(id).or_default().push(runtime_addr);
            }
            Ok(())
        }

        fn drop_breakpoint(&mut self, id: i64) {
            if let Some(addrs) = self.bp_addrs.remove(&id) {
                for a in addrs {
                    if let Some(site) = self.sites.get_mut(&a) {
                        site.users.remove(&id);
                    }
                    if let Err(e) = self.release_site(a) {
                        (self.output)(
                            "stderr",
                            &format!("hidap: removing breakpoint {id}: {e}\n"),
                        );
                    }
                }
            }
        }

        fn set_breakpoints(&mut self, path: &str, lines: &[usize]) -> Vec<Breakpoint> {
            let key = canonical_path_string(Path::new(path));
            if let Some(old_ids) = self.line_bps.remove(&key) {
                for id in old_ids {
                    self.drop_breakpoint(id);
                }
            }
            let mut out = Vec::with_capacity(lines.len());
            let mut installed = Vec::new();
            for &line in lines {
                self.next_id += 1;
                let id = self.next_id;
                let mut bp = Breakpoint {
                    id,
                    verified: false,
                    line: line as i64,
                    message: None,
                    source: Some(Source::path_only(path)),
                };
                let (addrs, found) = self.prog.line_addrs(&key, line);
                if addrs.is_empty() {
                    bp.message = Some("no code at or after this line".to_owned());
                } else if let Err(e) = self.add_breakpoint(id, &addrs) {
                    bp.message = Some(e);
                } else {
                    bp.verified = true;
                    bp.line = found as i64;
                    installed.push(id);
                }
                out.push(bp);
            }
            self.line_bps.insert(key, installed);
            out
        }

        fn set_function_breakpoints(&mut self, names: &[String]) -> Vec<Breakpoint> {
            let old_ids: Vec<i64> = self.func_bps.keys().copied().collect();
            self.func_bps.clear();
            for id in old_ids {
                self.drop_breakpoint(id);
            }
            let mut out = Vec::with_capacity(names.len());
            for name in names {
                self.next_id += 1;
                let id = self.next_id;
                let mut bp = Breakpoint {
                    id,
                    verified: false,
                    line: 0,
                    message: None,
                    source: None,
                };
                let entries = self.prog.entries_named(name);
                if entries.is_empty() {
                    bp.message = Some(format!("no function {name}"));
                } else {
                    let addrs: Vec<u64> = entries.iter().map(|e| e.addr).collect();
                    if let Err(e) = self.add_breakpoint(id, &addrs) {
                        bp.message = Some(e);
                    } else {
                        bp.verified = true;
                        bp.line = entries[0].decl_line as i64;
                        if let Some(row) = self.prog.row_at(entries[0].addr) {
                            bp.source = Some(Source::path_only(row.file.clone()));
                        }
                        self.func_bps.insert(id, name.clone());
                    }
                }
                out.push(bp);
            }
            out
        }

        fn data_breakpoint_info(
            &mut self,
            frame: i64,
            name: &str,
        ) -> Result<DataBreakpointInfo, String> {
            let trimmed = name.trim();
            if let Some((addr, len)) = parse_watch_addr(trimmed) {
                return Ok(DataBreakpointInfo {
                    data_id: Some(format!("addr:{addr:#x}:{len}")),
                    description: format!("{addr:#x} ({len} bytes)"),
                    access_types: Some(vec![
                        DataBreakpointAccessType::Write,
                        DataBreakpointAccessType::ReadWrite,
                    ]),
                    can_persist: Some(false),
                });
            }

            let r = self.frame_ref(frame)?;
            let ls = self.frame_locals(&r);
            let Some(target) = ls.into_iter().find(|l| l.name == trimmed) else {
                return Ok(DataBreakpointInfo {
                    data_id: None,
                    description: format!("{trimmed} is not a runtime variable of {}", r.name),
                    access_types: None,
                    can_persist: Some(false),
                });
            };
            let Some(fi) = r.frame.func_idx else {
                return Ok(DataBreakpointInfo {
                    data_id: None,
                    description: format!("{trimmed}: unknown function"),
                    access_types: None,
                    can_persist: Some(false),
                });
            };
            let Some(abi) = self.prog.abi else {
                return Ok(DataBreakpointInfo {
                    data_id: None,
                    description: "unsupported architecture ABI".to_owned(),
                    access_types: None,
                    can_persist: Some(false),
                });
            };
            let mem_tid = self.mem_tid();
            let read_word = |addr: u64| -> Result<u64, String> {
                let mut buf = [0u8; 8];
                peek_bytes(mem_tid, addr, &mut buf)?;
                Ok(u64::from_le_bytes(buf))
            };
            let read_vec = |k: usize| arch::read_vector(r.tid, k);
            let m = MachineState {
                abi,
                frame: &r.frame,
                bias: self.bias,
                read_word: &read_word,
                read_vector: &read_vec,
                frame_base: &self.prog.funcs[fi].frame_base,
            };
            let place = match self.prog.param_place_in(
                &target.param,
                target.arg_idx,
                target.is_float,
                r.inline_idx.is_some(),
                &m,
            ) {
                Ok(p) => p,
                Err(e) => {
                    return Ok(DataBreakpointInfo {
                        data_id: None,
                        description: format!("{trimmed}: {e}"),
                        access_types: None,
                        can_persist: Some(false),
                    });
                }
            };
            match place {
                Place::Memory(addr) => Ok(DataBreakpointInfo {
                    data_id: Some(format!("addr:{addr:#x}:8")),
                    description: format!("{trimmed} @ {addr:#x}"),
                    access_types: Some(vec![
                        DataBreakpointAccessType::Write,
                        DataBreakpointAccessType::ReadWrite,
                    ]),
                    can_persist: Some(false),
                }),
                Place::Reg(col) => {
                    let slot = r.frame.regs.slot[col as usize];
                    if slot != SLOT_LIVE && slot != SLOT_NONE {
                        Ok(DataBreakpointInfo {
                            data_id: Some(format!("addr:{slot:#x}:8")),
                            description: format!("{trimmed} (saved @ {slot:#x})"),
                            access_types: Some(vec![
                                DataBreakpointAccessType::Write,
                                DataBreakpointAccessType::ReadWrite,
                            ]),
                            can_persist: Some(false),
                        })
                    } else {
                        Ok(DataBreakpointInfo {
                            data_id: None,
                            description: format!(
                                "{trimmed} resides in a live CPU register and has no memory address"
                            ),
                            access_types: None,
                            can_persist: Some(false),
                        })
                    }
                }
                Place::Vector(_) | Place::Computed(_) => Ok(DataBreakpointInfo {
                    data_id: None,
                    description: format!("{trimmed} has no watchable memory address"),
                    access_types: None,
                    can_persist: Some(false),
                }),
            }
        }

        fn set_data_breakpoints(&mut self, specs: &[DataBreakpointSpec]) -> Vec<Breakpoint> {
            let mut next_slots: [Option<HwWatch>; 4] = [None; 4];
            let mut next_slot_idx = 0usize;
            let mut out = Vec::with_capacity(specs.len());

            for spec in specs {
                self.next_id += 1;
                let id = self.next_id;
                let mut bp = Breakpoint {
                    id,
                    verified: false,
                    line: 0,
                    message: None,
                    source: None,
                };
                if next_slot_idx >= next_slots.len() {
                    bp.message =
                        Some("all 4 hardware watchpoint registers (DR0-DR3) are in use".to_owned());
                    out.push(bp);
                    continue;
                }
                let Some((addr, len)) = parse_watch_addr(&spec.data_id) else {
                    bp.message = Some(format!(
                        "invalid hardware watchpoint address {:?}",
                        spec.data_id
                    ));
                    out.push(bp);
                    continue;
                };
                if !matches!(len, 1 | 2 | 4 | 8) {
                    bp.message = Some(format!("unsupported watchpoint size {len} (expected 1, 2, 4, or 8)"));
                    out.push(bp);
                    continue;
                }
                if addr == 0 || !addr.is_multiple_of(u64::from(len)) {
                    bp.message = Some(format!(
                        "watchpoint address {addr:#x} must be non-null and {len}-byte aligned"
                    ));
                    out.push(bp);
                    continue;
                }
                next_slots[next_slot_idx] = Some(HwWatch {
                    id,
                    addr,
                    len,
                    access: spec.access_type,
                });
                next_slot_idx += 1;
                bp.verified = true;
                out.push(bp);
            }

            let tids: Vec<i32> = self.live.keys().copied().collect();
            let mut apply_err: Option<String> = None;
            for tid in tids {
                if let Err(e) = arch::apply_watchpoints(tid, &next_slots) {
                    apply_err = Some(e);
                    break;
                }
            }
            if let Some(err) = apply_err {
                // Roll back to previous watchpoints on failure.
                for &tid in self.live.keys() {
                    let _ = arch::apply_watchpoints(tid, &self.watchpoints);
                }
                for bp in &mut out {
                    if bp.verified {
                        bp.verified = false;
                        bp.message = Some(err.clone());
                    }
                }
            } else {
                self.watchpoints = next_slots;
            }
            out
        }

        fn resume(&mut self, mode: StepMode, tid_in: i64) -> StopState {
            if let Some(done) = &self.done {
                return StopState::exited(done.clone());
            }
            self.frame_refs.clear();
            let mut tid = tid_in as i32;
            let hidden = self.hidden.get(&tid).copied().unwrap_or(0);
            if !self.live.contains_key(&tid) {
                tid = self.cur;
            }
            if !self.live.contains_key(&tid) {
                tid = self.mem_tid();
            }

            let res = match mode {
                StepMode::Start => self.begin(tid),
                StepMode::Continue => self.run(tid, false).map(|ev| self.report(ev)),
                StepMode::Next | StepMode::StepIn => self.step(tid, mode, hidden),
                StepMode::StepOut => self.step_out(tid, hidden),
            };

            match res {
                Ok(st) => st,
                Err(err) => {
                    if !self.ending.load(Ordering::SeqCst) {
                        (self.output)("stderr", &format!("hidap: {err}\n"));
                    }
                    if let Some(child) = self.child.as_mut() {
                        let _ = child.kill();
                    }
                    join_handles(std::mem::take(&mut self.readers));
                    let exit = ExitState {
                        output: Vec::new(),
                        code: -1,
                    };
                    self.done = Some(exit.clone());
                    StopState::exited(exit)
                }
            }
        }

        fn stack_trace(&mut self, tid_in: i64) -> Result<Vec<StackFrame>, String> {
            if self.done.is_some() {
                return Err("the program has ended".to_owned());
            }
            let tid = if self.live.contains_key(&(tid_in as i32)) {
                tid_in as i32
            } else {
                self.cur
            };
            let refs = self.frames(tid)?;
            let mut out = Vec::with_capacity(refs.len());
            for r in refs {
                self.frame_refs.push(r.clone());
                let id = self.frame_refs.len() as i64;
                let (source, line, col, hint) = if r.line != 0 {
                    (
                        Some(Source::from_path(r.file)),
                        r.line as i64,
                        r.col as i64,
                        None,
                    )
                } else {
                    (None, 0, 0, Some("subtle".to_owned()))
                };
                out.push(StackFrame {
                    id,
                    name: r.name,
                    source,
                    line,
                    column: col,
                    presentation_hint: hint,
                });
            }
            Ok(out)
        }

        fn frame_locals(&self, r: &FrameRef) -> Vec<LocalVal> {
            let Some(fi) = r.frame.func_idx else {
                return Vec::new();
            };
            let Some(abi) = self.prog.abi else {
                return Vec::new();
            };
            let func = &self.prog.funcs[fi];
            let params: &[ParamInfo] = match r.inline_idx {
                Some(ii) => &func.inlined[ii].params,
                None => &func.params,
            };
            let decl = self.hi.as_ref().and_then(|h| h.decl(&r.name));
            let mem_tid = self.mem_tid();
            let read_word = |addr: u64| -> Result<u64, String> {
                let mut buf = [0u8; 8];
                peek_bytes(mem_tid, addr, &mut buf)?;
                Ok(u64::from_le_bytes(buf))
            };
            let read_vec = |k: usize| arch::read_vector(r.tid, k);
            let m = MachineState {
                abi,
                frame: &r.frame,
                bias: self.bias,
                read_word: &read_word,
                read_vector: &read_vec,
                frame_base: &func.frame_base,
            };
            let mut int_idx = 0usize;
            let mut fp_idx = 0usize;
            params
                .iter()
                .map(|p| {
                    let ty = HiModule::param_type(decl, &p.name);
                    let is_float = base_type(&ty) == "Float";
                    let arg_idx = if is_float {
                        let idx = fp_idx;
                        fp_idx += 1;
                        idx
                    } else {
                        let idx = int_idx;
                        int_idx += 1;
                        idx
                    };
                    let val = self.prog.param_value_in(
                        p,
                        arg_idx,
                        is_float,
                        r.inline_idx.is_some(),
                        &m,
                    );
                    LocalVal {
                        name: p.name.clone(),
                        ty,
                        param: p.clone(),
                        arg_idx,
                        is_float,
                        val,
                    }
                })
                .collect()
        }

        fn read_string(&self, ptr: u64, limit: u64) -> Result<(String, u64), String> {
            let len = self.word(ptr.wrapping_sub(8))?;
            if len > (1u64 << 40) {
                return Err(format!("length {len}"));
            }
            let take = len.min(limit) as usize;
            let mut buf = vec![0u8; take];
            if take > 0 {
                self.peek(ptr, &mut buf)?;
            }
            let s = String::from_utf8_lossy(&buf).into_owned();
            Ok((s, if len > limit { len } else { 0 }))
        }

        fn format_word(&self, raw: u64, ty: &str) -> String {
            if base_type(ty) == "String" {
                return match self.read_string(raw, DISPLAYED_STRING) {
                    Ok((s, 0)) => format!("{s:?}"),
                    Ok((s, total)) => format!("{s:?}… ({total} bytes)"),
                    Err(e) => format!("<string at {raw:#x}: {e}>"),
                };
            }
            DVal::from_word(raw, ty, None)
                .map_or_else(|_| format!("{raw:#x}"), |v| v.to_string())
        }

        fn locals_vars(&self, r: &FrameRef) -> Vec<Variable> {
            let ls = self.frame_locals(r);
            let mut vars = Vec::with_capacity(ls.len());
            for l in ls {
                let value = match l.val {
                    Ok(raw) => self.format_word(raw, &l.ty),
                    Err(LocError::OptimizedOut) => "<optimized out>".to_owned(),
                    Err(LocError::Unavailable) => "<unavailable>".to_owned(),
                    Err(LocError::Other(e)) => format!("<{e}>"),
                };
                vars.push(Variable::new(l.name, value, l.ty));
            }
            if let Some(hi) = &self.hi
                && let Some(d) = hi.decl(&r.name)
            {
                vars.extend(hi.ghosts(d));
            }
            vars
        }

        fn scopes(&mut self, id: i64) -> Result<Vec<ScopeGroup>, String> {
            let r = self.frame_ref(id)?;
            let mut groups = vec![ScopeGroup {
                name: "Locals".to_owned(),
                hint: "locals".to_owned(),
                vars: self.locals_vars(&r),
            }];
            match &self.hi {
                Some(hi) => groups.extend(hi.virtual_scopes(&r.name, r.line, r.col)),
                None => groups.extend(empty_virtual_scopes()),
            }
            Ok(groups)
        }

        fn eval_in_ref(
            &self,
            r: &FrameRef,
            f: &mut dyn FnMut(ScopeResolver<'_>) -> Result<(), String>,
        ) -> Result<(), String> {
            let ls = self.frame_locals(r);
            let ghosts: Vec<String> = self
                .hi
                .as_ref()
                .and_then(|h| h.decl(&r.name).map(|d| h.ghosts(d)))
                .unwrap_or_default()
                .into_iter()
                .map(|v| v.name)
                .collect();

            let read_str = |ptr: u64| -> Result<String, String> {
                let (s, trunc) = self.read_string(ptr, EVALUATED_STRING)?;
                if trunc > 0 {
                    return Err(format!(
                        "a string of {trunc} bytes is longer than the debugger evaluates"
                    ));
                }
                Ok(s)
            };

            let resolver = |name: &str| -> Result<Option<DVal>, String> {
                for l in &ls {
                    if l.name == name {
                        return match &l.val {
                            Ok(raw) => DVal::from_word(*raw, &l.ty, Some(&read_str)).map(Some),
                            Err(e) => Err(e.to_string()),
                        };
                    }
                }
                if ghosts.iter().any(|g| g == name) {
                    return Err("erased: it has no run-time value".to_owned());
                }
                Ok(None)
            };
            f(&resolver)
        }

        fn set_variable(&mut self, id: i64, name: &str, expr: &str) -> Result<Variable, String> {
            let r = self.frame_ref(id)?;
            let ls = self.frame_locals(&r);
            let target = ls
                .into_iter()
                .find(|l| l.name == name)
                .ok_or_else(|| format!("{name} is not a runtime parameter of {}", r.name))?;

            let mut evaluated: Option<DVal> = None;
            self.eval_in_ref(&r, &mut |sc| {
                evaluated = Some(eval_string(expr, sc)?);
                Ok(())
            })?;
            let dv = evaluated.ok_or_else(|| "evaluation failed".to_owned())?;
            let word = dv.to_word(&target.ty)?;

            let fi = r
                .frame
                .func_idx
                .ok_or_else(|| format!("{name}: unknown function"))?;
            let abi = self
                .prog
                .abi
                .ok_or_else(|| "unsupported architecture ABI".to_owned())?;
            let mem_tid = self.mem_tid();
            let read_word = |addr: u64| -> Result<u64, String> {
                let mut buf = [0u8; 8];
                peek_bytes(mem_tid, addr, &mut buf)?;
                Ok(u64::from_le_bytes(buf))
            };
            let read_vec = |k: usize| arch::read_vector(r.tid, k);
            let m = MachineState {
                abi,
                frame: &r.frame,
                bias: self.bias,
                read_word: &read_word,
                read_vector: &read_vec,
                frame_base: &self.prog.funcs[fi].frame_base,
            };
            let place = self
                .prog
                .param_place_in(
                    &target.param,
                    target.arg_idx,
                    target.is_float,
                    r.inline_idx.is_some(),
                    &m,
                )
                .map_err(|e| format!("{name}: {e}"))?;

            self.store(&r, place, word)
                .map_err(|e| format!("{name}: {e}"))?;
            self.refresh(r.tid)?;

            Ok(Variable::new(
                name,
                self.format_word(word, &target.ty),
                target.ty,
            ))
        }

        fn store(&self, r: &FrameRef, place: Place, w: u64) -> Result<(), String> {
            let bytes = w.to_le_bytes();
            let abi = self
                .prog
                .abi
                .ok_or_else(|| "unsupported architecture ABI".to_owned())?;
            match place {
                Place::Memory(addr) => self.poke(addr, &bytes),
                Place::Vector(col) => {
                    arch::write_vector(r.tid, (col - abi.vector_lo) as usize, w)
                }
                Place::Computed(_) => {
                    Err("its value is computed here: it has no storage to assign".to_owned())
                }
                Place::Reg(col) => {
                    let slot = r.frame.regs.slot[col as usize];
                    match slot {
                        SLOT_NONE => {
                            Err("its register is not recoverable in this frame".to_owned())
                        }
                        SLOT_LIVE => {
                            let mut regs = self.regs(r.tid)?;
                            if let Some(field) = arch::reg_field_mut(&mut regs, col) {
                                *field = w;
                            }
                            ptrace::setregs(Pid::from_raw(r.tid), regs)
                                .map_err(|e| format!("setting registers of thread {}: {e}", r.tid))
                        }
                        mem_addr => self.poke(mem_addr, &bytes),
                    }
                }
            }
        }

        fn refresh(&mut self, tid: i32) -> Result<(), String> {
            self.unwound.remove(&tid);
            let frames = self.unwind(tid)?;
            for rf in &mut self.frame_refs {
                if rf.tid == tid && rf.frame.depth < frames.len() {
                    rf.frame = frames[rf.frame.depth].clone();
                }
            }
            Ok(())
        }

        fn detach_all(&mut self) {
            // Restore original instructions for every installed software breakpoint.
            let sites: Vec<(u64, Vec<u8>)> = self
                .sites
                .drain()
                .map(|(addr, site)| (addr, site.orig))
                .collect();
            for (addr, orig) in sites {
                let _ = self.poke(addr, &orig);
            }
            // Clear hardware debug registers and detach every live thread.
            let tids: Vec<i32> = self.live.keys().copied().collect();
            for tid in tids {
                arch::clear_watchpoints(tid);
                let _ = ptrace::detach(Pid::from_raw(tid), None);
            }
            self.live.clear();
            self.publish_threads();
        }

        fn reap_all(&mut self) {
            if self.attached {
                let _ = kill(Pid::from_raw(self.pid), Signal::SIGKILL);
                let tids: Vec<i32> = self.live.keys().copied().collect();
                for tid in tids {
                    let _ = ptrace::detach(Pid::from_raw(tid), Some(Signal::SIGKILL));
                }
                self.live.clear();
                self.publish_threads();
                return;
            }
            let _ = kill(Pid::from_raw(-self.pid), Signal::SIGKILL);
            if let Some(child) = self.child.as_mut() {
                let _ = child.kill();
            }
            loop {
                match waitpid(Pid::from_raw(-self.pid), Some(WaitPidFlag::__WALL)) {
                    Ok(_) => continue,
                    Err(Errno::EINTR) => continue,
                    Err(_) => break,
                }
            }
            join_handles(std::mem::take(&mut self.readers));
            if let Some(mut child) = self.child.take() {
                let _ = child.wait();
            }
        }
    }

    fn parse_watch_addr(raw: &str) -> Option<(u64, u8)> {
        let s = raw.trim();
        if let Some(rest) = s.strip_prefix("addr:") {
            let (addr_s, len) = match rest.rsplit_once(':') {
                Some((a, l)) => (a, l.parse::<u8>().ok()?),
                None => (rest, 8),
            };
            let hex = addr_s
                .strip_prefix("0x")
                .or_else(|| addr_s.strip_prefix("0X"))
                .unwrap_or(addr_s);
            let addr = u64::from_str_radix(hex, 16).ok()?;
            return Some((addr, len));
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            let addr = u64::from_str_radix(hex, 16).ok()?;
            return Some((addr, 8));
        }
        None
    }

    type TracerJob = Box<dyn FnOnce(&mut TracerCore) + Send>;

    /// Native Linux `ptrace` debug session.
    pub struct NativeSession {
        pid: i32,
        attached: bool,
        seized: bool,
        tids_shared: Arc<Mutex<Vec<i32>>>,
        paused: Arc<AtomicBool>,
        ending: Arc<AtomicBool>,
        terminate_on_exit: Arc<AtomicBool>,
        tx: Mutex<Option<Sender<TracerJob>>>,
        tracer_join: Mutex<Option<JoinHandle<()>>>,
        cleanup: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    pub fn launch_native(
        mut cfg: NativeConfig,
    ) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
        let cleanup = cfg.cleanup.take();
        let tids_shared = Arc::new(Mutex::new(Vec::new()));
        let paused = Arc::new(AtomicBool::new(false));
        let ending = Arc::new(AtomicBool::new(false));
        let terminate_on_exit = Arc::new(AtomicBool::new(true));

        let (tx, rx) = mpsc::channel::<TracerJob>();
        let (init_tx, init_rx) = mpsc::channel::<Result<i32, NativeLaunchError>>();

        let tids_clone = Arc::clone(&tids_shared);
        let paused_clone = Arc::clone(&paused);
        let ending_clone = Arc::clone(&ending);
        let term_clone = Arc::clone(&terminate_on_exit);

        let handle = thread::Builder::new()
            .name("hidap-tracer".to_owned())
            .spawn(move || {
                let mut core = match TracerCore::start(cfg, tids_clone, paused_clone, ending_clone)
                {
                    Ok(c) => {
                        let _ = init_tx.send(Ok(c.pid));
                        c
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    job(&mut core);
                }
                if term_clone.load(Ordering::SeqCst) {
                    core.reap_all();
                } else {
                    core.detach_all();
                }
            })
            .map_err(|e| NativeLaunchError::Other(format!("spawning tracer thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(pid)) => {
                let sess = NativeSession {
                    pid,
                    attached: false,
                    seized: false,
                    tids_shared,
                    paused,
                    ending,
                    terminate_on_exit,
                    tx: Mutex::new(Some(tx)),
                    tracer_join: Mutex::new(Some(handle)),
                    cleanup: Mutex::new(cleanup),
                };
                Ok((Box::new(sess), i64::from(pid)))
            }
            Ok(Err(e)) => {
                let _ = handle.join();
                if let Some(c) = cleanup {
                    c();
                }
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                if let Some(c) = cleanup {
                    c();
                }
                Err(NativeLaunchError::Other(
                    "tracer thread exited unexpectedly".to_owned(),
                ))
            }
        }
    }

    pub fn attach_native(
        cfg: AttachConfig,
    ) -> Result<(Box<dyn DebugSession>, i64), NativeLaunchError> {
        let tids_shared = Arc::new(Mutex::new(Vec::new()));
        let paused = Arc::new(AtomicBool::new(false));
        let ending = Arc::new(AtomicBool::new(false));
        let terminate_on_exit = Arc::new(AtomicBool::new(false));

        let (tx, rx) = mpsc::channel::<TracerJob>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(i32, bool), NativeLaunchError>>();

        let tids_clone = Arc::clone(&tids_shared);
        let paused_clone = Arc::clone(&paused);
        let ending_clone = Arc::clone(&ending);
        let term_clone = Arc::clone(&terminate_on_exit);

        let handle = thread::Builder::new()
            .name("hidap-attach-tracer".to_owned())
            .spawn(move || {
                let mut core = match TracerCore::attach(cfg, tids_clone, paused_clone, ending_clone)
                {
                    Ok(c) => {
                        let _ = init_tx.send(Ok((c.pid, c.seized)));
                        c
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    job(&mut core);
                }
                if term_clone.load(Ordering::SeqCst) {
                    core.reap_all();
                } else {
                    core.detach_all();
                }
            })
            .map_err(|e| NativeLaunchError::Other(format!("spawning tracer thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok((pid, seized))) => {
                let sess = NativeSession {
                    pid,
                    attached: true,
                    seized,
                    tids_shared,
                    paused,
                    ending,
                    terminate_on_exit,
                    tx: Mutex::new(Some(tx)),
                    tracer_join: Mutex::new(Some(handle)),
                    cleanup: Mutex::new(None),
                };
                Ok((Box::new(sess), i64::from(pid)))
            }
            Ok(Err(e)) => {
                let _ = handle.join();
                Err(e)
            }
            Err(_) => {
                let _ = handle.join();
                Err(NativeLaunchError::Other(
                    "tracer thread exited unexpectedly".to_owned(),
                ))
            }
        }
    }

    impl NativeSession {
        fn on_tracer<R: Send + 'static>(
            &self,
            f: impl FnOnce(&mut TracerCore) -> R + Send + 'static,
        ) -> Option<R> {
            let tx = self.tx.lock().clone()?;
            let (res_tx, res_rx) = mpsc::channel();
            let job: TracerJob = Box::new(move |core| {
                let _ = res_tx.send(f(core));
            });
            if tx.send(job).is_err() {
                return None;
            }
            res_rx.recv().ok()
        }

        fn shutdown(&self, terminate: bool) {
            if self.ending.swap(true, Ordering::SeqCst) {
                return;
            }
            if terminate {
                self.terminate_on_exit.store(true, Ordering::SeqCst);
                let _ = kill(Pid::from_raw(self.pid), Signal::SIGKILL);
            } else if self.attached {
                self.terminate_on_exit.store(false, Ordering::SeqCst);
                // Wake the tracer thread if it is currently blocked in waitpid() while running.
                if self.seized {
                    let _ = ptrace::interrupt(Pid::from_raw(self.pid));
                } else {
                    let _ = kill(Pid::from_raw(self.pid), Signal::SIGSTOP);
                }
            } else {
                self.terminate_on_exit.store(true, Ordering::SeqCst);
                let _ = kill(Pid::from_raw(self.pid), Signal::SIGKILL);
            }
            let _ = self.tx.lock().take();
            if let Some(h) = self.tracer_join.lock().take() {
                let _ = h.join();
            }
            if let Some(cleanup) = self.cleanup.lock().take() {
                cleanup();
            }
        }
    }

    impl DebugSession for NativeSession {
        fn set_breakpoints(&self, path: &str, lines: &[usize]) -> Vec<Breakpoint> {
            let p = path.to_owned();
            let ls = lines.to_vec();
            self.on_tracer(move |core| core.set_breakpoints(&p, &ls))
                .unwrap_or_default()
        }

        fn set_function_breakpoints(&self, names: &[String]) -> Vec<Breakpoint> {
            let ns = names.to_vec();
            self.on_tracer(move |core| core.set_function_breakpoints(&ns))
                .unwrap_or_default()
        }

        fn data_breakpoint_info(&self, frame: i64, name: &str) -> Result<DataBreakpointInfo, String> {
            let n = name.to_owned();
            self.on_tracer(move |core| core.data_breakpoint_info(frame, &n))
                .unwrap_or_else(|| Err("debug session ended".to_owned()))
        }

        fn set_data_breakpoints(&self, specs: &[DataBreakpointSpec]) -> Vec<Breakpoint> {
            let sp = specs.to_vec();
            self.on_tracer(move |core| core.set_data_breakpoints(&sp))
                .unwrap_or_default()
        }

        fn resume(&self, mode: StepMode, thread: i64) -> StopState {
            self.on_tracer(move |core| core.resume(mode, thread))
                .unwrap_or_else(|| {
                    StopState::exited(ExitState {
                        output: Vec::new(),
                        code: -1,
                    })
                })
        }

        fn pause(&self) -> Result<(), String> {
            self.paused.store(true, Ordering::SeqCst);
            let res = if self.seized {
                ptrace::interrupt(Pid::from_raw(self.pid))
                    .or_else(|_| kill(Pid::from_raw(self.pid), Signal::SIGSTOP))
            } else {
                kill(Pid::from_raw(self.pid), Signal::SIGSTOP)
            };
            if let Err(e) = res {
                self.paused.store(false, Ordering::SeqCst);
                return Err(format!("pause: {e}"));
            }
            Ok(())
        }

        fn threads(&self) -> Vec<ThreadInfo> {
            let tids = self.tids_shared.lock();
            tids.iter()
                .map(|&tid| ThreadInfo {
                    id: i64::from(tid),
                    name: if tid == self.pid {
                        "main".to_owned()
                    } else {
                        format!("thread {tid}")
                    },
                })
                .collect()
        }

        fn stack_trace(&self, thread: i64) -> Result<Vec<StackFrame>, String> {
            self.on_tracer(move |core| core.stack_trace(thread))
                .unwrap_or_else(|| Err("debug session ended".to_owned()))
        }

        fn scopes(&self, frame: i64) -> Result<Vec<ScopeGroup>, String> {
            self.on_tracer(move |core| core.scopes(frame))
                .unwrap_or_else(|| Err("debug session ended".to_owned()))
        }

        fn eval_in(
            &self,
            frame: i64,
            f: &mut dyn FnMut(ScopeResolver<'_>) -> Result<(), String>,
        ) -> Result<(), String> {
            // Snapshot scalar frame locals on the tracer thread, deferring `String`
            // tracee-memory reads until an expression actually references that variable.
            let snapshot = self
                .on_tracer(move |core| -> Result<FrameEvalSnapshot, String> {
                    let r = core.frame_ref(frame)?;
                    let ls = core.frame_locals(&r);
                    let ghosts: Vec<String> = core
                        .hi
                        .as_ref()
                        .and_then(|h| h.decl(&r.name).map(|d| h.ghosts(d)))
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v.name)
                        .collect();
                    let mut values: HashMap<String, EvalEntry> = HashMap::new();
                    for l in ls {
                        let entry = match l.val {
                            Ok(raw) if base_type(&l.ty) == "String" => EvalEntry::LazyString(raw),
                            Ok(raw) => EvalEntry::Ready(DVal::from_word(raw, &l.ty, None)),
                            Err(e) => EvalEntry::Ready(Err(e.to_string())),
                        };
                        values.insert(l.name, entry);
                    }
                    for g in ghosts {
                        values.entry(g).or_insert_with(|| {
                            EvalEntry::Ready(Err("erased: it has no run-time value".to_owned()))
                        });
                    }
                    Ok(FrameEvalSnapshot { values })
                })
                .unwrap_or_else(|| Err("debug session ended".to_owned()))?;

            let string_cache: RefCell<HashMap<String, Result<DVal, String>>> =
                RefCell::new(HashMap::new());
            let resolver = |name: &str| -> Result<Option<DVal>, String> {
                match snapshot.values.get(name) {
                    Some(EvalEntry::Ready(Ok(v))) => Ok(Some(v.clone())),
                    Some(EvalEntry::Ready(Err(e))) => Err(e.clone()),
                    Some(EvalEntry::LazyString(ptr)) => {
                        if let Some(cached) = string_cache.borrow().get(name) {
                            return cached.clone().map(Some);
                        }
                        let ptr = *ptr;
                        let fetched = self
                            .on_tracer(move |core| {
                                let (s, trunc) = core.read_string(ptr, EVALUATED_STRING)?;
                                if trunc > 0 {
                                    return Err(format!(
                                        "a string of {trunc} bytes is longer than the debugger evaluates"
                                    ));
                                }
                                Ok(DVal::String(s))
                            })
                            .unwrap_or_else(|| Err("debug session ended".to_owned()));
                        string_cache.borrow_mut().insert(name.to_owned(), fetched.clone());
                        fetched.map(Some)
                    }
                    None => Ok(None),
                }
            };
            f(&resolver)
        }

        fn set_variable(&self, frame: i64, name: &str, value: &str) -> Result<Variable, String> {
            let n = name.to_owned();
            let v = value.to_owned();
            self.on_tracer(move |core| core.set_variable(frame, &n, &v))
                .unwrap_or_else(|| Err("debug session ended".to_owned()))
        }

        fn stop(&self) {
            self.shutdown(true);
        }

        fn detach(&self) {
            self.shutdown(!self.attached);
        }
    }

    impl Drop for NativeSession {
        fn drop(&mut self) {
            self.detach();
        }
    }

    enum EvalEntry {
        Ready(Result<DVal, String>),
        LazyString(u64),
    }

    struct FrameEvalSnapshot {
        values: HashMap<String, EvalEntry>,
    }

    // -----------------------------------------------------------------------
    // Low-level ptrace memory, waitpid, auxv, and pipe forwarding helpers
    // -----------------------------------------------------------------------

    fn wait_for_tid(tid: i32) -> Result<(i32, WaitStatus), Errno> {
        loop {
            match waitpid(Pid::from_raw(tid), Some(WaitPidFlag::__WALL)) {
                Ok(ws) => {
                    let got = ws.pid().map_or(tid, Pid::as_raw);
                    return Ok((got, ws));
                }
                Err(Errno::EINTR) => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn peek_bytes(tid: i32, addr: u64, out: &mut [u8]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let pid = Pid::from_raw(tid);
        let word_size = std::mem::size_of::<libc::c_long>() as u64;
        let mut pos = 0usize;
        while pos < out.len() {
            let cur = addr.wrapping_add(pos as u64);
            let aligned = cur & !(word_size - 1);
            let off = (cur - aligned) as usize;
            let raw = ptrace::read(pid, aligned as ptrace::AddressType)
                .map_err(|e| format!("reading {cur:#x}: {e}"))?;
            let bytes = (raw as u64).to_le_bytes();
            let take = (word_size as usize - off).min(out.len() - pos);
            out[pos..pos + take].copy_from_slice(&bytes[off..off + take]);
            pos += take;
        }
        Ok(())
    }

    fn poke_bytes(tid: i32, addr: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let pid = Pid::from_raw(tid);
        let word_size = std::mem::size_of::<libc::c_long>() as u64;
        let mut pos = 0usize;
        while pos < data.len() {
            let cur = addr.wrapping_add(pos as u64);
            let aligned = cur & !(word_size - 1);
            let off = (cur - aligned) as usize;
            let take = (word_size as usize - off).min(data.len() - pos);

            let mut bytes = if off == 0 && take == word_size as usize {
                [0u8; 8]
            } else {
                let orig = ptrace::read(pid, aligned as ptrace::AddressType)
                    .map_err(|e| format!("reading {cur:#x} for write: {e}"))?;
                (orig as u64).to_le_bytes()
            };
            bytes[off..off + take].copy_from_slice(&data[pos..pos + take]);
            let word = u64::from_le_bytes(bytes) as libc::c_long;
            ptrace::write(pid, aligned as ptrace::AddressType, word)
                .map_err(|e| format!("writing {cur:#x}: {e}"))?;
            pos += take;
        }
        Ok(())
    }

    fn aux_entry(pid: i32) -> Result<u64, String> {
        let data = std::fs::read(format!("/proc/{pid}/auxv"))
            .map_err(|e| format!("reading /proc/{pid}/auxv: {e}"))?;
        for chunk in data.as_chunks::<16>().0 {
            let key = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let val = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            if key == AT_ENTRY {
                return Ok(val);
            }
        }
        Err("the program's auxiliary vector has no AT_ENTRY".to_owned())
    }

    fn forward_pipe<R: Read>(mut reader: R, category: &'static str, sink: OutputSink) {
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&buf[..n]);
                    sink(category, &text);
                }
                Err(e) => {
                    sink(
                        "stderr",
                        &format!("hidap: reading the program's {category}: {e}\n"),
                    );
                    break;
                }
            }
        }
    }

    fn join_handles(handles: Vec<JoinHandle<()>>) {
        for h in handles {
            let _ = h.join();
        }
    }

    fn classify_errno(e: Errno) -> NativeLaunchError {
        if matches!(e, Errno::EPERM | Errno::EACCES) {
            NativeLaunchError::PtraceRestricted(e.to_string())
        } else {
            NativeLaunchError::Other(e.to_string())
        }
    }

    fn classify_errno_err(e: Errno) -> NativeLaunchError {
        classify_errno(e)
    }

    fn inside_of(chain: &[usize], outer: &[usize]) -> bool {
        chain.len() >= outer.len() && &chain[chain.len() - outer.len()..] == outer
    }

    fn common_calls(a: &[usize], b: &[usize]) -> usize {
        let mut k = 0;
        while k < a.len() && k < b.len() && a[a.len() - 1 - k] == b[b.len() - 1 - k] {
            k += 1;
        }
        k
    }
}
