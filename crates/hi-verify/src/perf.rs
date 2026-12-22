//! Per-pass A/B ablation (`ab`) and comparative compiler benchmarks (`perf`)
//! against `clang -O3`, `gcc -O3`, `rustc -O3`, and `hilang --backend=llvm`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use hi_compiler::{Options, Program as CompilerProgram};
use object::elf::{SHF_ALLOC, SHT_NOBITS};
use object::read::elf::{ElfFile64, FileHeader as _, ProgramHeader as _, SectionHeader as _};
use object::{Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, SymbolKind};
use serde::{Deserialize, Serialize};

use crate::cross::is_llvm_skippable;
use crate::error::{Case, VerifyError};
use crate::evidence::start_evidence;
use crate::exec::{TempDir, host_triple, which_in_path, write_executable};
use crate::source::first_error_text;

/// Number of interleaved paired timing samples per A/B comparison.
pub const AB_SAMPLES: usize = 11;

/// The 12 backend optimization stages ablated individually in `ab` mode.
pub const AB_PASSES: &[&str] = &[
    "aegraph",
    "cfg",
    "sccp",
    "ranges",
    "memory",
    "indvars",
    "unroll",
    "vectorize",
    "inline",
    "superopt",
    "schedule",
    "dce",
];

/// A matched benchmark kernel available in HILANG and optionally C and Rust.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchKernel {
    pub name: String,
    pub hi_path: PathBuf,
    pub c_path: Option<PathBuf>,
    pub rs_path: Option<PathBuf>,
    pub args: Vec<String>,
}

/// Compile-time, code-size, and execution-time statistics for one `(kernel, variant)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    pub kernel: String,
    pub variant: String,
    pub exit: i32,
    pub compile_ms: f64,
    pub text_bytes: usize,
    pub median_ns: i64,
    pub min_ns: i64,
    pub max_ns: i64,
    pub samples: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub skipped: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub skip_reason: String,
}

/// Per-pass A/B ablation delta against the full `--opt=4` baseline.
/// Positive `runtime_delta_pct` / `size_delta_pct` means `--opt=4` was faster / smaller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ABDelta {
    pub kernel: String,
    pub disabled: String,
    pub baseline_ns: i64,
    pub ablated_ns: i64,
    pub runtime_delta_pct: f64,
    pub baseline_bytes: usize,
    pub ablated_bytes: usize,
    pub size_delta_pct: f64,
    pub exit_match: bool,
}

/// Summary report of a per-pass A/B ablation run and its performance gates.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ABReport {
    pub baselines: Vec<Measurement>,
    pub deltas: Vec<ABDelta>,
    pub opt4_over_opt0_geomean_speedup: f64,
    pub helpful_passes: Vec<String>,
    pub gate_passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_failures: Vec<String>,
}

/// Summary report of comparative benchmarks against `clang`, `gcc`, `rustc`,
/// and `hilang --backend=llvm`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfReport {
    pub measurements: Vec<Measurement>,
    pub hilang_o4_vs_compiler_geomean_ratio: BTreeMap<String, f64>,
    pub gate_passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_failures: Vec<String>,
}

/// Loads all `*.hi` benchmark kernels from `dir`, pairing each with matching
/// `*.c` and `*.rs` files when present.
pub fn load_benchmarks(dir: &Path) -> Result<Vec<BenchKernel>, VerifyError> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(name) = fname.strip_suffix(".hi") else {
            continue;
        };
        let c_candidate = dir.join(format!("{name}.c"));
        let rs_candidate = dir.join(format!("{name}.rs"));
        out.push(BenchKernel {
            name: name.to_owned(),
            hi_path: path,
            c_path: c_candidate.is_file().then_some(c_candidate),
            rs_path: rs_candidate.is_file().then_some(rs_candidate),
            args: vec!["3".to_owned()],
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    if out.is_empty() {
        return Err(VerifyError::msg(format!(
            "no *.hi benchmark kernels found in {}",
            dir.display()
        )));
    }
    Ok(out)
}

/// Returns the byte size of an ELF binary's `.text` section (0 if invalid/missing).
#[must_use]
pub fn elf_text_size(elf_bytes: &[u8]) -> usize {
    let Ok(file) = object::File::parse(elf_bytes) else {
        return 0;
    };
    file.section_by_name(".text")
        .map(|s| s.size() as usize)
        .unwrap_or(0)
}

/// Returns a deterministic map of function symbol names to byte sizes in an ELF binary.
#[must_use]
pub fn elf_function_sizes(elf_bytes: &[u8]) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let Ok(file) = object::File::parse(elf_bytes) else {
        return out;
    };
    for sym in file.symbols() {
        if sym.kind() == SymbolKind::Text
            && sym.size() > 0
            && let Ok(name) = sym.name()
            && !name.is_empty()
        {
            out.insert(name.to_owned(), sym.size());
        }
    }
    out
}

/// Reports whether two ELF64 benchmark images have identical headers, segments,
/// and allocated section contents (ignoring non-allocated metadata like manifest notes).
pub fn same_benchmark_image(a: &[u8], b: &[u8]) -> Result<bool, VerifyError> {
    if a == b {
        return Ok(true);
    }
    let Ok(x) = ElfFile64::<Endianness>::parse(a) else {
        return Ok(false);
    };
    let Ok(y) = ElfFile64::<Endianness>::parse(b) else {
        return Ok(false);
    };
    let ex = x.endian();
    let ey = y.endian();
    if ex != ey {
        return Ok(false);
    }
    let hx = x.elf_header();
    let hy = y.elf_header();
    if hx.e_type(ex) != hy.e_type(ey)
        || hx.e_machine(ex) != hy.e_machine(ey)
        || hx.e_entry(ex) != hy.e_entry(ey)
    {
        return Ok(false);
    }
    let px = x
        .elf_program_headers()
        .iter()
        .map(|p| {
            (
                p.p_type(ex),
                p.p_flags(ex),
                p.p_vaddr(ex),
                p.p_filesz(ex),
                p.p_memsz(ex),
            )
        })
        .collect::<Vec<_>>();
    let py = y
        .elf_program_headers()
        .iter()
        .map(|p| {
            (
                p.p_type(ey),
                p.p_flags(ey),
                p.p_vaddr(ey),
                p.p_filesz(ey),
                p.p_memsz(ey),
            )
        })
        .collect::<Vec<_>>();
    if px != py {
        return Ok(false);
    }

    let sx = x.elf_section_table().iter().collect::<Vec<_>>();
    let sy = y.elf_section_table().iter().collect::<Vec<_>>();
    if sx.len() != sy.len() {
        return Ok(false);
    }
    for (s, t) in sx.iter().zip(sy.iter()) {
        if (s.sh_flags(ex) | t.sh_flags(ey)) & SHF_ALLOC == object::elf::SectionFlags(0) {
            continue;
        }
        if s.sh_type(ex) != t.sh_type(ey)
            || s.sh_flags(ex) != t.sh_flags(ey)
            || s.sh_addr(ex) != t.sh_addr(ey)
            || s.sh_size(ex) != t.sh_size(ey)
        {
            return Ok(false);
        }
        if s.sh_type(ex) == SHT_NOBITS {
            continue;
        }
        let Some((off_a, sz_a)) = s.file_range(ex) else {
            continue;
        };
        let Some((off_b, sz_b)) = t.file_range(ey) else {
            return Ok(false);
        };
        if sz_a != sz_b {
            return Ok(false);
        }
        let end_a = (off_a + sz_a) as usize;
        let end_b = (off_b + sz_b) as usize;
        if end_a > a.len() || end_b > b.len() {
            return Err(VerifyError::msg("benchmark section exceeds file bounds"));
        }
        if a[off_a as usize..end_a] != b[off_b as usize..end_b] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn run_once_ns(bin_path: &Path, args: &[String]) -> Result<(i32, i64), VerifyError> {
    let start = Instant::now();
    let status = Command::new(bin_path)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    let elapsed = start.elapsed().as_nanos().max(1) as i64;
    let code = status.code().ok_or_else(|| {
        VerifyError::msg(format!(
            "{} terminated by signal",
            bin_path.display()
        ))
    })?;
    Ok((code, elapsed))
}

fn measure_binary(
    bin_path: &Path,
    args: &[String],
    samples: usize,
) -> Result<(i32, i64, i64, i64), VerifyError> {
    let samples = samples.max(1);
    let (want_exit, _) = run_once_ns(bin_path, args)?;
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (code, ns) = run_once_ns(bin_path, args)?;
        if code != want_exit {
            return Err(VerifyError::msg(format!(
                "nondeterministic exit code: got {code}, first run gave {want_exit}"
            )));
        }
        times.push(ns);
    }
    times.sort_unstable();
    let med = times[times.len() / 2];
    Ok((want_exit, med, times[0], *times.last().unwrap()))
}

#[derive(Debug, Clone, Copy)]
struct RuntimePair {
    base: i64,
    ablated: i64,
}

fn measure_paired(
    base_path: &Path,
    ab_path: &Path,
    args: &[String],
) -> Result<(i32, i32, RuntimePair), VerifyError> {
    let paths = [base_path, ab_path];
    let mut exits = [0i32; 2];
    for (i, path) in paths.iter().enumerate() {
        let (code, _) = run_once_ns(path, args)?;
        exits[i] = code;
    }

    let mut pairs = Vec::with_capacity(AB_SAMPLES);
    for i in 0..AB_SAMPLES {
        let mut times = [0i64; 2];
        for j in 0..2 {
            let idx = (i + j) % 2;
            let (code, ns) = run_once_ns(paths[idx], args)?;
            if code != exits[idx] {
                return Err(VerifyError::msg(format!(
                    "{}: nondeterministic exit code: got {code}, first run gave {}",
                    paths[idx].display(),
                    exits[idx]
                )));
            }
            times[idx] = ns;
        }
        pairs.push(RuntimePair {
            base: times[0],
            ablated: times[1],
        });
    }
    pairs.sort_by(|a, b| {
        let ra = (a.ablated as f64) / (a.base.max(1) as f64);
        let rb = (b.ablated as f64) / (b.base.max(1) as f64);
        ra.total_cmp(&rb)
    });
    Ok((exits[0], exits[1], pairs[pairs.len() / 2]))
}

struct BenchProgram<'a> {
    kernel: &'a BenchKernel,
    prog: CompilerProgram,
    front_ms: f64,
}

fn host_options(kernel: &BenchKernel, mut opt: Options) -> Result<Options, VerifyError> {
    let host = host_triple()?;
    opt.target = host;
    opt.target_cpu = "native".to_owned();
    opt.emit = "elf".to_owned();
    opt.source_path = Some(kernel.hi_path.clone());
    if opt.solver.is_empty() {
        opt.solver = "kernel".to_owned();
    }
    Ok(opt)
}

fn frontend_of(kernel: &BenchKernel) -> Result<BenchProgram<'_>, VerifyError> {
    let src = std::fs::read(&kernel.hi_path)?;
    let opt = host_options(kernel, Options::default())?;
    let start = Instant::now();
    let (prog, _) = CompilerProgram::frontend(&src, &opt).map_err(|e| {
        VerifyError::msg(format!(
            "{}: {e}: {}",
            kernel.name,
            first_error_text(&e.diagnostics, &e.message)
        ))
    })?;
    let front_ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(BenchProgram {
        kernel,
        prog,
        front_ms,
    })
}

impl BenchProgram<'_> {
    fn build(&self, variant: &str, opt: Options) -> Result<(Vec<u8>, f64), VerifyError> {
        let opt = host_options(self.kernel, opt)?;
        let start = Instant::now();
        let res = self.prog.backend(&opt);
        let ms = self.front_ms + start.elapsed().as_secs_f64() * 1e3;
        match res {
            Ok((bin, _)) => Ok((bin, ms)),
            Err(e) => Err(VerifyError::msg(format!(
                "{} ({variant}): {e}: {}",
                self.kernel.name,
                first_error_text(&e.diagnostics, &e.message)
            ))),
        }
    }
}

fn sanitize_name(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '/' | ' ' | '=' | ':' => '_',
            other => other,
        })
        .collect()
}

fn build_and_measure_hilang(
    b: &BenchProgram<'_>,
    variant: &str,
    opt: Options,
    samples: usize,
    tmp_dir: &Path,
) -> Result<(Measurement, Option<Vec<u8>>), VerifyError> {
    let is_llvm = opt.backend == "llvm";
    let mut m = Measurement {
        kernel: b.kernel.name.clone(),
        variant: variant.to_owned(),
        exit: 0,
        compile_ms: 0.0,
        text_bytes: 0,
        median_ns: 0,
        min_ns: 0,
        max_ns: 0,
        samples,
        skipped: false,
        skip_reason: String::new(),
    };
    let (bin, ms) = match b.build(variant, opt) {
        Ok(pair) => pair,
        Err(err) if is_llvm && is_llvm_skippable(&err) => {
            m.skipped = true;
            m.skip_reason = err.to_string();
            return Ok((m, None));
        }
        Err(err) => return Err(err),
    };
    m.compile_ms = ms;
    m.text_bytes = elf_text_size(&bin);
    let bin_path = tmp_dir.join(format!("{}-{}", b.kernel.name, sanitize_name(variant)));
    write_executable(&bin_path, &bin)?;
    let (exit, med, min_v, max_v) = measure_binary(&bin_path, &b.kernel.args, samples)?;
    m.exit = exit;
    m.median_ns = med;
    m.min_ns = min_v;
    m.max_ns = max_v;
    Ok((m, Some(bin)))
}

fn build_and_measure_external(
    k: &BenchKernel,
    variant: &str,
    compiler_bin: &str,
    build_args: &[String],
    samples: usize,
    tmp_dir: &Path,
) -> Result<Measurement, VerifyError> {
    let mut m = Measurement {
        kernel: k.name.clone(),
        variant: variant.to_owned(),
        exit: 0,
        compile_ms: 0.0,
        text_bytes: 0,
        median_ns: 0,
        min_ns: 0,
        max_ns: 0,
        samples,
        skipped: false,
        skip_reason: String::new(),
    };
    let Some(path) = which_in_path(compiler_bin) else {
        m.skipped = true;
        m.skip_reason = format!("{compiler_bin} not installed");
        return Ok(m);
    };
    let out_path = tmp_dir.join(format!("{}-{}", k.name, sanitize_name(variant)));
    let out_str = out_path.to_string_lossy().into_owned();
    let args: Vec<String> = build_args
        .iter()
        .map(|a| a.replace("$OUT", &out_str))
        .collect();

    let start = Instant::now();
    let output = Command::new(&path).args(&args).output()?;
    if !output.status.success() {
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Err(VerifyError::msg(format!(
            "{} ({variant}): {} failed: {}",
            k.name,
            compiler_bin,
            combined.trim()
        )));
    }
    m.compile_ms = start.elapsed().as_secs_f64() * 1e3;
    let raw = std::fs::read(&out_path)?;
    m.text_bytes = elf_text_size(&raw);
    let (exit, med, min_v, max_v) = measure_binary(&out_path, &k.args, samples)?;
    m.exit = exit;
    m.median_ns = med;
    m.min_ns = min_v;
    m.max_ns = max_v;
    Ok(m)
}

fn make_ab_delta(kernel: &str, disabled: &str, base: &Measurement, ab: &Measurement) -> ABDelta {
    let rt_pct = if base.median_ns > 0 {
        100.0 * ((ab.median_ns - base.median_ns) as f64) / (base.median_ns as f64)
    } else {
        0.0
    };
    let sz_pct = if base.text_bytes > 0 {
        100.0 * ((ab.text_bytes as isize - base.text_bytes as isize) as f64)
            / (base.text_bytes as f64)
    } else {
        0.0
    };
    ABDelta {
        kernel: kernel.to_owned(),
        disabled: disabled.to_owned(),
        baseline_ns: base.median_ns,
        ablated_ns: ab.median_ns,
        runtime_delta_pct: rt_pct,
        baseline_bytes: base.text_bytes,
        ablated_bytes: ab.text_bytes,
        size_delta_pct: sz_pct,
        exit_match: base.exit == ab.exit,
    }
}

/// Runs the 12-pass backend ablation + `--opt=0` vs `--opt=4` benchmark suite
/// with 11 interleaved paired samples per variant.
pub fn run_pass_ab(kernels: &[BenchKernel]) -> Result<ABReport, VerifyError> {
    let tmp = TempDir::new("hilang-ab")?;
    let mut rep = ABReport::default();
    let mut helpful = std::collections::BTreeSet::new();
    let mut opt0_ratios = Vec::new();

    for k in kernels {
        let front = frontend_of(k)?;
        let (base, base_bin_opt) = build_and_measure_hilang(
            &front,
            "opt=4",
            Options {
                opt: 4,
                ..Options::default()
            },
            AB_SAMPLES,
            tmp.path(),
        )?;
        let base_bin = base_bin_opt.ok_or_else(|| VerifyError::msg("missing baseline binary"))?;
        let base_path = tmp
            .path()
            .join(format!("{}-{}", k.name, sanitize_name("opt=4")));
        rep.baselines.push(base.clone());

        let ablate = |variant: &str, opt: Options| -> Result<(Measurement, Measurement), VerifyError> {
            let mut m = Measurement {
                kernel: k.name.clone(),
                variant: variant.to_owned(),
                exit: 0,
                compile_ms: 0.0,
                text_bytes: 0,
                median_ns: 0,
                min_ns: 0,
                max_ns: 0,
                samples: AB_SAMPLES,
                skipped: false,
                skip_reason: String::new(),
            };
            let (ab_bin, ms) = front.build(variant, opt)?;
            m.compile_ms = ms;
            if same_benchmark_image(&base_bin, &ab_bin)? {
                return Ok((base.clone(), base.clone()));
            }
            m.text_bytes = elf_text_size(&ab_bin);
            let ab_path = tmp
                .path()
                .join(format!("{}-{}", k.name, sanitize_name(variant)));
            write_executable(&ab_path, &ab_bin)?;
            let (exit_a, exit_b, pair) = measure_paired(&base_path, &ab_path, &k.args)?;
            if exit_a != base.exit {
                return Err(VerifyError::msg(format!(
                    "{}: baseline exit changed from {} to {exit_a}",
                    k.name, base.exit
                )));
            }
            let mut pair_base = base.clone();
            pair_base.median_ns = pair.base;
            m.exit = exit_b;
            m.median_ns = pair.ablated;
            Ok((pair_base, m))
        };

        // 1. Compare --opt=0 vs --opt=4.
        let (pair_base0, o0) = ablate(
            "opt=0",
            Options {
                opt: 0,
                ..Options::default()
            },
        )?;
        let d0 = make_ab_delta(&k.name, "opt=0", &pair_base0, &o0);
        if !d0.exit_match {
            rep.gate_failures.push(format!(
                "{}: opt=0 exit {} != opt=4 exit {}",
                k.name, o0.exit, pair_base0.exit
            ));
        }
        if pair_base0.median_ns > 0 && o0.median_ns > 0 {
            opt0_ratios.push((o0.median_ns as f64) / (pair_base0.median_ns as f64));
        }
        rep.deltas.push(d0);

        // 2. Individually ablate each of the 12 backend optimization passes.
        for &stage in AB_PASSES {
            let (pair_base, ab) = ablate(
                &format!("no-{stage}"),
                Options {
                    opt: 4,
                    disable_passes: vec![stage.to_owned()],
                    ..Options::default()
                },
            )?;
            let d = make_ab_delta(&k.name, stage, &pair_base, &ab);
            if !d.exit_match {
                rep.gate_failures.push(format!(
                    "{}: disabling {stage} changed exit code ({} vs {})",
                    k.name, ab.exit, pair_base.exit
                ));
            }
            if d.runtime_delta_pct >= 3.0 || d.size_delta_pct >= 1.0 {
                helpful.insert(stage.to_owned());
            }
            if pair_base.median_ns > 0 && ab.median_ns > 0 {
                let ratio = (pair_base.median_ns as f64) / (ab.median_ns as f64);
                if ratio > 2.0 {
                    rep.gate_failures.push(format!(
                        "{}: pass {stage} regressed runtime by {ratio:.2}x (enabled {}ns vs disabled {}ns)",
                        k.name, pair_base.median_ns, ab.median_ns
                    ));
                }
            }
            rep.deltas.push(d);
        }
    }

    rep.opt4_over_opt0_geomean_speedup = geo_mean(&opt0_ratios);
    rep.helpful_passes = helpful.into_iter().collect();

    if rep.opt4_over_opt0_geomean_speedup < 1.10 {
        rep.gate_failures.push(format!(
            "opt=4 geomean speedup over opt=0 is {:.2}x (gate >= 1.10x)",
            rep.opt4_over_opt0_geomean_speedup
        ));
    }
    if rep.helpful_passes.is_empty() {
        rep.gate_failures.push(
            "no individual backend pass produced measurable runtime (>=3%) or code-size (>=1%) improvement"
                .to_owned(),
        );
    }
    rep.gate_passed = rep.gate_failures.is_empty();
    Ok(rep)
}

/// Benchmarks `hilang-custom-O4`, `hilang-custom-O0`, and `hilang-llvm-O4`
/// against paired `*.c` (`clang -O3 -march=native`, `gcc -O3 -march=native`)
/// and `*.rs` (`rustc -C opt-level=3 -C target-cpu=native`), verifying identical
/// exit codes and enforcing geomean performance gates.
pub fn run_comparative_perf(
    kernels: &[BenchKernel],
    samples: usize,
) -> Result<PerfReport, VerifyError> {
    let samples = samples.max(1);
    let tmp = TempDir::new("hilang-perf")?;
    let mut rep = PerfReport::default();
    let mut ratios_by_comp: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for k in kernels {
        let front = frontend_of(k)?;
        let (o4, _) = build_and_measure_hilang(
            &front,
            "hilang-custom-O4",
            Options {
                opt: 4,
                ..Options::default()
            },
            samples,
            tmp.path(),
        )?;
        rep.measurements.push(o4.clone());

        let (o0, _) = build_and_measure_hilang(
            &front,
            "hilang-custom-O0",
            Options {
                opt: 0,
                ..Options::default()
            },
            samples,
            tmp.path(),
        )?;
        rep.measurements.push(o0.clone());

        let (llvm_m, _) = build_and_measure_hilang(
            &front,
            "hilang-llvm-O4",
            Options {
                opt: 4,
                backend: "llvm".to_owned(),
                ..Options::default()
            },
            samples,
            tmp.path(),
        )?;
        rep.measurements.push(llvm_m.clone());

        let mut peers = vec![o0, llvm_m];
        if let Some(c_path) = &k.c_path {
            let c_str = c_path.to_string_lossy().into_owned();
            let cm = build_and_measure_external(
                k,
                "clang-O3",
                "clang",
                &[
                    "-O3".to_owned(),
                    "-march=native".to_owned(),
                    c_str.clone(),
                    "-o".to_owned(),
                    "$OUT".to_owned(),
                ],
                samples,
                tmp.path(),
            )?;
            rep.measurements.push(cm.clone());
            peers.push(cm);

            let gm = build_and_measure_external(
                k,
                "gcc-O3",
                "gcc",
                &[
                    "-O3".to_owned(),
                    "-march=native".to_owned(),
                    c_str,
                    "-o".to_owned(),
                    "$OUT".to_owned(),
                ],
                samples,
                tmp.path(),
            )?;
            rep.measurements.push(gm.clone());
            peers.push(gm);
        }
        if let Some(rs_path) = &k.rs_path {
            let rs_str = rs_path.to_string_lossy().into_owned();
            let rm = build_and_measure_external(
                k,
                "rustc-O3",
                "rustc",
                &[
                    "-C".to_owned(),
                    "opt-level=3".to_owned(),
                    "-C".to_owned(),
                    "target-cpu=native".to_owned(),
                    rs_str,
                    "-o".to_owned(),
                    "$OUT".to_owned(),
                ],
                samples,
                tmp.path(),
            )?;
            rep.measurements.push(rm.clone());
            peers.push(rm);
        }

        for peer in peers {
            if peer.skipped {
                continue;
            }
            if peer.exit != o4.exit {
                rep.gate_failures.push(format!(
                    "{}: semantic mismatch: hilang-custom-O4 exit {} != {} exit {}",
                    k.name, o4.exit, peer.variant, peer.exit
                ));
            }
            if peer.median_ns > 0 && o4.median_ns > 0 {
                ratios_by_comp
                    .entry(peer.variant)
                    .or_default()
                    .push((o4.median_ns as f64) / (peer.median_ns as f64));
            }
        }
    }

    for (comp, rs) in ratios_by_comp {
        rep.hilang_o4_vs_compiler_geomean_ratio
            .insert(comp, geo_mean(&rs));
    }

    if let Some(&r) = rep.hilang_o4_vs_compiler_geomean_ratio.get("hilang-custom-O0")
        && r > 0.90
    {
        rep.gate_failures.push(format!(
            "hilang-custom-O4/hilang-custom-O0 geomean ratio {r:.2}x exceeds 0.90x gate"
        ));
    }
    for peer in ["clang-O3", "gcc-O3", "rustc-O3", "hilang-llvm-O4"] {
        if let Some(&r) = rep.hilang_o4_vs_compiler_geomean_ratio.get(peer)
            && r > 4.0
        {
            rep.gate_failures.push(format!(
                "hilang-custom-O4/{peer} geomean ratio {r:.2}x exceeds 4.0x regression gate"
            ));
        }
    }

    rep.gate_passed = rep.gate_failures.is_empty();
    Ok(rep)
}

/// Formats benchmark measurements in benchstat-compatible tabular lines.
#[must_use]
pub fn format_benchstat(ms: &[Measurement]) -> String {
    let mut out = String::new();
    for m in ms {
        if m.skipped {
            continue;
        }
        let _ = writeln!(
            out,
            "Benchmark{}/{}\t{}\t{} ns/op\t{} text-bytes/op\t{:.2} compile-ms/op",
            m.kernel, m.variant, m.samples, m.median_ns, m.text_bytes, m.compile_ms
        );
    }
    out
}

pub(crate) fn geo_mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &x in xs {
        if x > 0.0 {
            sum += x.ln();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / (count as f64)).exp()
    }
}

/// Runs comparative benchmarks over `bench_dir`, recording tree-bound evidence
/// JSON when `bench_dir` is `<repo>/benchmarks`.
#[must_use]
pub fn perf_cases(bench_dir: &Path, samples: usize) -> Vec<Case> {
    let dir_str = bench_dir.to_string_lossy().into_owned();
    let evidence = match start_evidence(bench_dir, "perf") {
        Ok(e) => e,
        Err(err) => return vec![Case::fail(dir_str, "perf", "evidence", err.to_string())],
    };

    let kernels = match load_benchmarks(bench_dir) {
        Ok(k) => k,
        Err(e) => return vec![Case::fail(dir_str, "perf", "", e.to_string())],
    };
    let rep = match run_comparative_perf(&kernels, samples) {
        Ok(r) => r,
        Err(e) => return vec![Case::fail(dir_str, "perf", "", e.to_string())],
    };

    let mut cases = Vec::new();
    for m in &rep.measurements {
        if m.skipped {
            cases.push(Case::skip(&m.kernel, "perf", &m.variant, &m.skip_reason));
        } else {
            cases.push(Case::pass(
                &m.kernel,
                "perf",
                &m.variant,
                format!(
                    "median={:.2}ms text={}B compile={:.1}ms exit={}",
                    (m.median_ns as f64) / 1e6,
                    m.text_bytes,
                    m.compile_ms,
                    m.exit
                ),
            ));
        }
    }
    if !rep.gate_passed {
        for f in &rep.gate_failures {
            cases.push(Case::fail(&dir_str, "perf", "gate", f));
        }
    } else {
        let parts: Vec<String> = rep
            .hilang_o4_vs_compiler_geomean_ratio
            .iter()
            .map(|(k, v)| format!("vs {k}={v:.2}x"))
            .collect();
        cases.push(Case::pass(&dir_str, "perf", "gate", parts.join(", ")));
    }

    if let Some(ev) = evidence
        && let Err(e) = ev.finish(&cases)
    {
        cases.push(Case::fail(dir_str, "perf", "evidence", e.to_string()));
    }
    cases
}

/// Runs per-pass A/B ablation over `bench_dir`, recording tree-bound evidence
/// JSON when `bench_dir` is `<repo>/benchmarks`.
#[must_use]
pub fn ab_cases(bench_dir: &Path) -> Vec<Case> {
    let dir_str = bench_dir.to_string_lossy().into_owned();
    let evidence = match start_evidence(bench_dir, "ab") {
        Ok(e) => e,
        Err(err) => return vec![Case::fail(dir_str, "ab", "evidence", err.to_string())],
    };

    let kernels = match load_benchmarks(bench_dir) {
        Ok(k) => k,
        Err(e) => return vec![Case::fail(dir_str, "ab", "", e.to_string())],
    };
    let rep = match run_pass_ab(&kernels) {
        Ok(r) => r,
        Err(e) => return vec![Case::fail(dir_str, "ab", "", e.to_string())],
    };

    let mut cases = Vec::new();
    for d in &rep.deltas {
        let detail = format!(
            "rt_delta={:+.1}% size_delta={:+.1}% (base={:.2}ms/{}B vs ablated={:.2}ms/{}B)",
            d.runtime_delta_pct,
            d.size_delta_pct,
            (d.baseline_ns as f64) / 1e6,
            d.baseline_bytes,
            (d.ablated_ns as f64) / 1e6,
            d.ablated_bytes
        );
        let target = format!("disable:{}", d.disabled);
        if d.exit_match {
            cases.push(Case::pass(&d.kernel, "ab", target, detail));
        } else {
            cases.push(Case::fail(&d.kernel, "ab", target, detail));
        }
    }
    if !rep.gate_passed {
        for f in &rep.gate_failures {
            cases.push(Case::fail(&dir_str, "ab", "gate", f));
        }
    } else {
        cases.push(Case::pass(
            &dir_str,
            "ab",
            "gate",
            format!(
                "opt4/opt0={:.2}x helpful_passes={:?}",
                rep.opt4_over_opt0_geomean_speedup, rep.helpful_passes
            ),
        ));
    }

    if let Some(ev) = evidence
        && let Err(e) = ev.finish(&cases)
    {
        cases.push(Case::fail(dir_str, "ab", "evidence", e.to_string()));
    }
    cases
}
