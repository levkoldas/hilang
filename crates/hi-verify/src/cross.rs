//! Cross-target execution, CPU microarchitecture levels, LLVM differential
//! comparison, and full N-way differential execution matrix (Rayon-parallel).

use std::fmt;

use hi_manifest::VerifyOptions;
use hi_mir::Target;
use rayon::prelude::*;

use crate::error::{Case, CaseStatus, Outcome, VerifyError};
use crate::exec::{host_triple, run_binary, runner_for};
use crate::golden::read_golden;
use crate::source::{BPF_TRIPLE, Program};

/// Default executable targets in the cross-execution matrix.
pub const CROSS_TARGETS: &[&str] = &[
    "x86_64-unknown-linux-gnu",
    "x86_64-unknown-none-elf",
    "wasm32-wasi",
    "wasm32-wasi-threads",
    "wasm64-wasi",
    "bpfel-unknown-none",
];

/// Declared target capabilities that specific targets may lack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Capability {
    Argv,
    Stderr,
    Output,
    Heap,
    ConstantPool,
    Float,
    FileSystem,
    Threads,
    WideCalls,
    LargeFrames,
    Recursion,
    DeepCalls,
    BpfContext,
}

impl Capability {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Argv => "argv",
            Self::Stderr => "stderr",
            Self::Output => "output",
            Self::Heap => "heap",
            Self::ConstantPool => "constant-pool",
            Self::Float => "float",
            Self::FileSystem => "filesystem",
            Self::Threads => "threads",
            Self::WideCalls => "wide-calls",
            Self::LargeFrames => "large-frames",
            Self::Recursion => "recursion",
            Self::DeepCalls => "deep-calls",
            Self::BpfContext => "bpf-context",
        }
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns the declared capability limits of `triple`.
#[must_use]
pub fn target_limits(triple: &str) -> &'static [Capability] {
    match triple {
        "x86_64-unknown-linux-gnu" | "wasm32-wasi-threads" => &[Capability::BpfContext],
        "wasm32-wasi" | "wasm64-wasi" => &[Capability::Threads, Capability::BpfContext],
        "x86_64-unknown-none-elf" => &[
            Capability::Argv,
            Capability::Stderr,
            Capability::FileSystem,
            Capability::Threads,
            Capability::BpfContext,
        ],
        "bpfel-unknown-none" => &[
            Capability::Argv,
            Capability::Heap,
            Capability::ConstantPool,
            Capability::Float,
            Capability::Threads,
            Capability::Output,
            Capability::FileSystem,
            Capability::WideCalls,
            Capability::LargeFrames,
            Capability::Recursion,
            Capability::DeepCalls,
        ],
        _ => &[],
    }
}

/// Reports the total number of declared capability limits across `CROSS_TARGETS`.
#[must_use]
pub fn declared_limit_count() -> usize {
    CROSS_TARGETS.iter().map(|t| target_limits(t).len()).sum()
}

/// Reports whether `triple` declares that it lacks capability `cap`.
#[must_use]
pub fn target_lacks(triple: &str, cap: Capability) -> bool {
    target_limits(triple).contains(&cap)
}

/// Classifies a compiler/backend error into a declared missing [`Capability`] if applicable.
#[must_use]
pub fn classify_limit_error(err: &VerifyError) -> Option<Capability> {
    let msg = err.to_string().to_ascii_lowercase();
    if msg.contains("bpf context")
        || msg.contains("ebpf context")
        || msg.contains("xdpctx")
        || msg.contains("skbctx")
        || msg.contains("tracepointctx")
        || msg.contains("kprobectx")
        || msg.contains("ptregs")
        || msg.contains("std::bpf::")
    {
        return Some(Capability::BpfContext);
    }
    if msg.contains("512-byte ebpf stack")
        || msg.contains("ebpf stack limit")
        || msg.contains("frame exceeds")
    {
        return Some(Capability::LargeFrames);
    }
    if msg.contains("ebpf") || msg.contains("bpf") {
        if msg.contains("argv") {
            return Some(Capability::Argv);
        }
        if msg.contains("recursion") || msg.contains("recursive") {
            return Some(Capability::Recursion);
        }
        if msg.contains("float") || msg.contains("f64") {
            return Some(Capability::Float);
        }
        if msg.contains("heap") || msg.contains("alloc") {
            return Some(Capability::Heap);
        }
        if msg.contains("thread") || msg.contains("spawn") || msg.contains("atomic") {
            return Some(Capability::Threads);
        }
        if msg.contains("5 arguments") || msg.contains("five arguments") || msg.contains("wide call")
        {
            return Some(Capability::WideCalls);
        }
        if msg.contains("constant pool") || msg.contains("rodata") {
            return Some(Capability::ConstantPool);
        }
        if msg.contains("call depth") || msg.contains("8 frames") {
            return Some(Capability::DeepCalls);
        }
        if msg.contains("os syscall") {
            return Some(Capability::FileSystem);
        }
        if msg.contains("stdout") || msg.contains("write") || msg.contains("io") {
            return Some(Capability::Output);
        }
    }
    if msg.contains("wasm")
        && (msg.contains("thread") || msg.contains("spawn") || msg.contains("futex"))
    {
        return Some(Capability::Threads);
    }
    if msg.contains("freestanding") {
        if msg.contains("thread") || msg.contains("spawn") {
            return Some(Capability::Threads);
        }
        if msg.contains("file") || msg.contains("fs") || msg.contains("open") || msg.contains("syscall") {
            return Some(Capability::FileSystem);
        }
        if msg.contains("argv") {
            return Some(Capability::Argv);
        }
    }
    None
}

/// Reports whether `err` indicates an eBPF-only entry (takes an eBPF program context).
#[must_use]
pub fn is_bpf_only_error(err: &VerifyError) -> bool {
    classify_limit_error(err) == Some(Capability::BpfContext)
}

/// Returns the x86-64 microarchitecture and CET security levels executable on
/// the current host CPU (`x86-64`, `x86-64-v2`, `x86-64-v3`, `native`, plus
/// IBT/SHSTK when supported).
#[must_use]
pub fn host_cpu_levels() -> Vec<String> {
    if std::env::consts::ARCH != "x86_64" {
        return vec!["native".to_owned()];
    }
    let mut levels = vec!["x86-64".to_owned()];
    let host_features = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|raw| hi_mir::cpuinfo_features(Target::X86_64, &raw).ok())
        .unwrap_or_default();

    for spec in ["x86-64-v2", "x86-64-v3"] {
        if let Ok(want) = hi_mir::parse_cpu(Target::X86_64, spec, None::<fn() -> Result<_, _>>)
            && host_features.contains(want)
        {
            levels.push(spec.to_owned());
        }
    }
    levels.push("native".to_owned());
    if let Ok(want) = hi_mir::parse_cpu(
        Target::X86_64,
        "x86-64,+ibt,+shstk",
        None::<fn() -> Result<_, _>>,
    ) && host_features.contains(want)
    {
        levels.push("x86-64,+ibt,+shstk".to_owned());
    } else if let Ok(want) = hi_mir::parse_cpu(
        Target::X86_64,
        "x86-64,+ibt",
        None::<fn() -> Result<_, _>>,
    ) && host_features.contains(want)
    {
        levels.push("x86-64,+ibt".to_owned());
    }
    levels
}

pub(crate) fn skip_or_fail(name: String, mode: &str, target: &str, err: &VerifyError) -> Vec<Case> {
    if err.is_not_runnable() {
        vec![Case::skip(name, mode, target, err.to_string())]
    } else {
        vec![Case::fail(name, mode, target, err.to_string())]
    }
}

pub(crate) fn build_failure(name: String, mode: &str, triple: &str, err: &VerifyError) -> Case {
    if let Some(cap) = classify_limit_error(err)
        && target_lacks(triple, cap)
    {
        return Case::skip(
            name,
            mode,
            triple,
            format!("{triple} declares no {cap}: {err}"),
        );
    }
    skip_or_fail(name, mode, triple, err).remove(0)
}

fn same_line_multiset(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut la: Vec<&str> = a.lines().collect();
    let mut lb: Vec<&str> = b.lines().collect();
    if la.len() != lb.len() {
        return false;
    }
    la.sort_unstable();
    lb.sort_unstable();
    la == lb
}

fn run_limit(triple: &str, want: &Outcome, args: &[&str]) -> Option<Capability> {
    if !args.is_empty() && target_lacks(triple, Capability::Argv) {
        return Some(Capability::Argv);
    }
    if (!want.stdout.is_empty() || !want.stderr.is_empty())
        && target_lacks(triple, Capability::Output)
    {
        return Some(Capability::Output);
    }
    if !want.stderr.is_empty() && target_lacks(triple, Capability::Stderr) {
        return Some(Capability::Stderr);
    }
    None
}

/// Runs `p` on `targets` (or `CROSS_TARGETS` when `None`) with no arguments
/// and compares each outcome against the host native run.
#[must_use]
pub fn cross(p: &Program, targets: Option<&[String]>) -> Vec<Case> {
    cross_with_args(p, targets, &[])
}

/// Rayon-parallel cross-target compilation and execution across `targets`
/// (defaulting to [`CROSS_TARGETS`]).
///
/// - When `node` is absent for Wasm targets, statically validates the emitted
///   Wasm binary via `hi_encode::validate_wasm_binary` and returns
///   [`CaseStatus::Skip`] (or [`CaseStatus::Fail`] if validation fails).
/// - When `qemu-user` is absent for `aarch64`/`riscv64`, statically verifies
///   the emitted ELF artifact via `hi_manifest::verify_artifact` and returns
///   [`CaseStatus::Skip`] (or [`CaseStatus::Fail`] if verification fails).
#[must_use]
pub fn cross_with_args(p: &Program, targets: Option<&[String]>, args: &[&str]) -> Vec<Case> {
    let p = p.shared();
    let name = p.path.to_string_lossy().into_owned();
    let target_list: Vec<String> = match targets {
        Some(ts) => ts.to_vec(),
        None => CROSS_TARGETS.iter().map(|&s| s.to_owned()).collect(),
    };
    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return vec![Case::fail(name, "cross", "", e.to_string())],
    };

    let want = match p.native(args) {
        Ok(o) => o,
        Err(err) if is_bpf_only_error(&err) => {
            return vec![cross_bpf_only(&p, &target_list, args)];
        }
        Err(err) => return skip_or_fail(name, "cross", &host, &err),
    };

    let mut cases = vec![Case::pass(name.clone(), "cross", &host, want.describe())];

    let non_host: Vec<&String> = target_list.iter().filter(|t| t.as_str() != host).collect();
    let extra: Vec<Case> = non_host
        .par_iter()
        .map(|&triple| run_cross_target(&p, &name, &host, triple, &want, args))
        .collect();
    cases.extend(extra);
    cases
}

fn run_cross_target(
    p: &Program,
    name: &str,
    host: &str,
    triple: &str,
    want: &Outcome,
    args: &[&str],
) -> Case {
    if let Some(missing) = run_limit(triple, want, args) {
        return Case::skip(
            name,
            "cross",
            triple,
            format!("{triple} declares no {missing}, which this run needs"),
        );
    }

    let runner_res = runner_for(triple);
    let bin = match p.build(triple, None) {
        Ok(b) => b,
        Err(err) => return build_failure(name.to_owned(), "cross", triple, &err),
    };

    match runner_res {
        Ok(_) => match run_binary(triple, &bin, args) {
            Ok(got) if got.equal_observable(want) => Case::pass(name, "cross", triple, got.describe()),
            Ok(got)
                if got.exit == want.exit
                    && got.stderr == want.stderr
                    && p.src.windows(5).any(|w| w == b"spawn")
                    && same_line_multiset(&got.stdout, &want.stdout) =>
            {
                Case::pass(name, "cross", triple, got.describe())
            }
            Ok(got) => Case::fail(
                name,
                "cross",
                triple,
                format!("{}, but {host} gave {}", got.describe(), want.describe()),
            ),
            Err(e) => Case::fail(name, "cross", triple, e.to_string()),
        },
        Err(err) if err.is_no_runner() => fallback_validate_without_runner(name, triple, &bin, &err),
        Err(err) => Case::fail(name, "cross", triple, err.to_string()),
    }
}

fn fallback_validate_without_runner(
    name: &str,
    triple: &str,
    bin: &[u8],
    no_runner: &VerifyError,
) -> Case {
    if matches!(
        triple,
        "wasm32-wasi" | "wasm32-wasi-threads" | "wasm64-wasi"
    ) {
        return match hi_encode::validate_wasm_binary(bin) {
            Ok(()) => Case::skip(
                name,
                "cross",
                triple,
                format!(
                    "static validation passed via hi_encode::validate_wasm_binary ({} bytes); execution skipped ({no_runner})",
                    bin.len()
                ),
            ),
            Err(e) => Case::fail(
                name,
                "cross",
                triple,
                format!("wasm validation failed: {e}"),
            ),
        };
    }

    if matches!(
        triple,
        "aarch64-unknown-linux-gnu" | "riscv64-unknown-linux-gnu"
    ) {
        let checkers = hi_compiler::all_claim_checkers();
        return match hi_manifest::verify_artifact(bin, &VerifyOptions::default(), &checkers) {
            Ok(vrep) if vrep.valid => Case::skip(
                name,
                "cross",
                triple,
                format!(
                    "static verification passed via hi_manifest::verify_artifact ({} checks); execution skipped ({no_runner})",
                    vrep.checks.len()
                ),
            ),
            Ok(vrep) => Case::fail(
                name,
                "cross",
                triple,
                format!(
                    "manifest verification failed: {}",
                    vrep.failures.join("; ")
                ),
            ),
            Err(e) => Case::fail(
                name,
                "cross",
                triple,
                format!("manifest verification failed: {e}"),
            ),
        };
    }

    Case::skip(name, "cross", triple, no_runner.to_string())
}

fn cross_bpf_only(p: &Program, targets: &[String], args: &[&str]) -> Case {
    let name = p.path.to_string_lossy().into_owned();
    if !targets.iter().any(|t| t == BPF_TRIPLE) {
        return Case::skip(
            name,
            "cross",
            BPF_TRIPLE,
            format!("its entry takes an eBPF program context, and {BPF_TRIPLE} is not among the targets"),
        );
    }
    if !args.is_empty() {
        return Case::skip(
            name,
            "cross",
            BPF_TRIPLE,
            format!("{BPF_TRIPLE} declares no {}, which this run needs", Capability::Argv),
        );
    }
    let want = match read_golden(&p.path) {
        Ok(w) => w,
        Err(e) => {
            return Case::fail(
                name,
                "cross",
                BPF_TRIPLE,
                format!("an eBPF-only program is checked against its golden outcome: {e}"),
            );
        }
    };
    match p.bpf(&[]) {
        Ok(got) if got.exit == want.exit && got.stdout == want.stdout => {
            Case::pass(name, "cross", BPF_TRIPLE, got.describe())
        }
        Ok(got) => Case::fail(
            name,
            "cross",
            BPF_TRIPLE,
            format!("{}, golden {}", got.describe(), want.describe()),
        ),
        Err(e) => Case::fail(name, "cross", BPF_TRIPLE, e.to_string()),
    }
}

/// Builds and executes `p` across every host-supported CPU microarchitecture
/// level in parallel via Rayon and verifies identical observable outcomes.
#[must_use]
pub fn cross_cpu_levels(p: &Program, args: &[&str]) -> Vec<Case> {
    let p = p.shared();
    let name = p.path.to_string_lossy().into_owned();
    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return vec![Case::fail(name, "cross-cpu", "", e.to_string())],
    };
    let levels = host_cpu_levels();
    if levels.is_empty() {
        return Vec::new();
    }

    let first_cpu = &levels[0];
    let first_target = format!("{host}/{first_cpu}");
    let first_bin = match p.build(&host, Some(&|o| o.target_cpu = first_cpu.clone())) {
        Ok(b) => b,
        Err(e) => return skip_or_fail(name, "cross-cpu", &first_target, &e),
    };
    let want = match run_binary(&host, &first_bin, args) {
        Ok(o) => o,
        Err(e) => return vec![Case::fail(name, "cross-cpu", &first_target, e.to_string())],
    };

    let mut cases = vec![Case::pass(
        name.clone(),
        "cross-cpu",
        &first_target,
        want.describe(),
    )];

    let rest: Vec<Case> = levels[1..]
        .par_iter()
        .map(|cpu| {
            let target = format!("{host}/{cpu}");
            let bin = match p.build(&host, Some(&|o| o.target_cpu = cpu.clone())) {
                Ok(b) => b,
                Err(e) => return Case::fail(name.clone(), "cross-cpu", &target, e.to_string()),
            };
            match run_binary(&host, &bin, args) {
                Ok(got) if got.equal_observable(&want) => {
                    Case::pass(name.clone(), "cross-cpu", &target, got.describe())
                }
                Ok(got) => Case::fail(
                    name.clone(),
                    "cross-cpu",
                    &target,
                    format!(
                        "{}, but {} gave {}",
                        got.describe(),
                        first_cpu,
                        want.describe()
                    ),
                ),
                Err(e) => Case::fail(name.clone(), "cross-cpu", &target, e.to_string()),
            }
        })
        .collect();
    cases.extend(rest);
    cases
}

/// Reports whether a backend error from `--backend=llvm` represents an
/// untranslated operation or missing external LLVM tool (`llc`).
#[must_use]
pub fn is_llvm_skippable(err: &VerifyError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    msg.contains("untranslated") || msg.contains("not found on path") || msg.contains("missing")
}

/// Compiles `p` on the host with two backends (e.g., `"custom"` vs `"llvm"`)
/// and compares their observable outcomes.
#[must_use]
pub fn differential(p: &Program, a: &str, b: &str, args: &[&str]) -> Case {
    let p = p.shared();
    let name = p.path.to_string_lossy().into_owned();
    let target = format!("{a}/{b}");
    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return Case::fail(name, "differential", &target, e.to_string()),
    };

    let run_backend = |be: &str| -> Result<Outcome, VerifyError> {
        let be_owned = be.to_owned();
        let bin = p.build(&host, Some(&|o| o.backend = be_owned.clone()))?;
        run_binary(&host, &bin, args)
    };

    let out_a = match run_backend(a) {
        Ok(o) => o,
        Err(err) => {
            if a == "llvm" && is_llvm_skippable(&err) {
                return Case::skip(name, "differential", &target, err.to_string());
            }
            return skip_or_fail(name, "differential", &target, &err).remove(0);
        }
    };

    let out_b = match run_backend(b) {
        Ok(o) => o,
        Err(err) => {
            if b == "llvm" && is_llvm_skippable(&err) {
                return Case::skip(name, "differential", &target, err.to_string());
            }
            return skip_or_fail(name, "differential", &target, &err).remove(0);
        }
    };

    if !out_a.equal_observable(&out_b) {
        return Case::fail(
            name,
            "differential",
            &target,
            format!(
                "{a}: {}; {b}: {}",
                out_a.describe(),
                out_b.describe()
            ),
        );
    }

    Case::pass(name, "differential", &target, out_a.describe())
}

/// Runs the full N-way differential execution matrix: host CPU levels,
/// `custom` vs `llvm`, all `CROSS_TARGETS`, and the MIR reference interpreter.
#[must_use]
pub fn differential_matrix(p: &Program, args: &[&str]) -> Vec<Case> {
    let p = p.shared();
    let mut cases = cross_cpu_levels(&p, args);
    if cases.is_empty() || cases[0].status != CaseStatus::Pass {
        return cases;
    }

    cases.push(differential(&p, "custom", "llvm", args));
    cases.extend(cross_with_args(&p, None, args));

    // Compare against the MIR reference interpreter when args are numeric.
    let mut uargs = Vec::with_capacity(args.len());
    let mut all_int = true;
    for &a in args {
        match a.parse::<i64>() {
            Ok(v) => uargs.push(v as u64),
            Err(_) => {
                all_int = false;
                break;
            }
        }
    }
    if all_int
        && let Ok(host) = host_triple()
        && let Ok(want) = p.native(args)
        && want.stderr.is_empty()
    {
        let name = p.path.to_string_lossy().into_owned();
        let mut opt = p.opt.clone();
        opt.target = host;
        opt.source_path = Some(p.path.clone());
        let interp_case = match hi_compiler::interpret(&p.src, &opt, &uargs, 5_000_000) {
            Err(e) => Case::skip(name, "differential", "interpreter", e.to_string()),
            Ok((res, _)) if res.trapped => {
                if want.exit == 0 {
                    Case::fail(
                        name,
                        "differential",
                        "interpreter",
                        format!("interpreter trapped, native gave {}", want.describe()),
                    )
                } else {
                    Case::pass(
                        name,
                        "differential",
                        "interpreter",
                        "trapped (matches non-zero native exit)",
                    )
                }
            }
            Ok((res, _)) => {
                let got_exit = (res.exit & 0xff) as i32;
                let got_stdout = String::from_utf8_lossy(&res.stdout);
                if got_exit != want.exit || got_stdout != want.stdout {
                    Case::fail(
                        name,
                        "differential",
                        "interpreter",
                        format!(
                            "interpreter gave exit {got_exit} stdout {got_stdout:?}, native gave {}",
                            want.describe()
                        ),
                    )
                } else {
                    Case::pass(name, "differential", "interpreter", format!("exit {got_exit}"))
                }
            }
        };
        cases.push(interp_case);
    }

    cases
}
