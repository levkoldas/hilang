//! Bit-for-bit build reproducibility verification (Axiom A11 / §8.5) across
//! Rayon thread counts (1 vs 4), altered environment (`TZ`, `LANG`, `TMPDIR`),
//! and relocated source paths across active target triples.

use std::path::PathBuf;

use hi_hash::Hash;
use parking_lot::Mutex;

use crate::cross::{CROSS_TARGETS, build_failure, is_bpf_only_error, skip_or_fail};
use crate::error::{Case, VerifyError};
use crate::exec::{TempDir, host_triple};
use crate::source::{BPF_TRIPLE, Program};

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Result of a binary-identity comparison between two artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReproResult {
    pub ok: bool,
    pub expected: Hash,
    pub actual: Hash,
    pub message: String,
}

/// Checks whether two artifact byte slices have identical content hashes.
#[must_use]
pub fn byte_identical(expected: &[u8], actual: &[u8]) -> ReproResult {
    let e = Hash::bytes(expected);
    let a = Hash::bytes(actual);
    if e != a || expected != actual {
        ReproResult {
            ok: false,
            expected: e,
            actual: a,
            message: "artifact hashes differ".to_owned(),
        }
    } else {
        ReproResult {
            ok: true,
            expected: e,
            actual: a,
            message: String::new(),
        }
    }
}

/// Runs a deterministic producer `runs` times (minimum 2) and asserts byte identity.
pub fn repro<F>(mut producer: F, runs: usize) -> Result<ReproResult, VerifyError>
where
    F: FnMut() -> Result<Vec<u8>, VerifyError>,
{
    let runs = runs.max(2);
    let first = producer()?;
    for _ in 1..runs {
        let next = producer()?;
        let r = byte_identical(&first, &next);
        if !r.ok {
            return Ok(r);
        }
    }
    let mut r = byte_identical(&first, &first);
    r.message = "byte-identical across runs".to_owned();
    Ok(r)
}

struct EnvGuard {
    saved: Vec<(String, Option<String>)>,
}

impl EnvGuard {
    fn apply(vars: &[(&str, &str)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k.to_owned(), std::env::var(k).ok()));
            // SAFETY: Caller holds `ENV_LOCK` for the entire lifetime of `EnvGuard`.
            unsafe {
                std::env::set_var(k, v);
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..).rev() {
            // SAFETY: Caller holds `ENV_LOCK` for the entire lifetime of `EnvGuard`.
            unsafe {
                match prev {
                    Some(v) => std::env::set_var(&k, v),
                    None => std::env::remove_var(&k),
                }
            }
        }
    }
}

fn build_with_env_and_threads(
    p: &Program,
    triple: &str,
    threads: usize,
    env: &[(&str, &str)],
    path: PathBuf,
) -> Result<Vec<u8>, VerifyError> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(32 * 1024 * 1024)
        .build()
        .map_err(|e| VerifyError::msg(format!("rayon {threads}-thread pool: {e}")))?;

    let mut q = p.unshared();
    q.path = path;
    q.opt.cache_dir = None;

    if env.is_empty() {
        pool.install(|| q.build(triple, None))
    } else {
        let _lock = ENV_LOCK.lock();
        let _guard = EnvGuard::apply(env);
        pool.install(|| q.build(triple, None))
    }
}

type ReproVariant<'a> = (&'a str, usize, &'a [(&'a str, &'a str)], PathBuf);

/// Checks Axiom A11 reproducibility for `p` on the host target across
/// 1-thread vs 4-thread Rayon pools, altered `TZ`/`LANG`/`TMPDIR`, and relocated path.
#[must_use]
pub fn repro_case(p: &Program) -> Vec<Case> {
    let p = p.unshared();
    let name = p.path.to_string_lossy().into_owned();
    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return vec![Case::fail(name, "repro", "", e.to_string())],
    };

    let (target, first) = match build_with_env_and_threads(&p, &host, 1, &[], p.path.clone()) {
        Ok(b) => (host.as_str(), b),
        Err(e) if is_bpf_only_error(&e) => {
            match build_with_env_and_threads(&p, BPF_TRIPLE, 1, &[], p.path.clone()) {
                Ok(b) => (BPF_TRIPLE, b),
                Err(be) => return skip_or_fail(name, "repro", BPF_TRIPLE, &be),
            }
        }
        Err(e) => return skip_or_fail(name, "repro", "", &e),
    };

    let basename = p
        .path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "program.hi".to_owned());
    let relocated = PathBuf::from(format!("/elsewhere/relocated/{basename}"));
    let perturbed_tmp = match TempDir::new("hilang-repro-tmp") {
        Ok(d) => d,
        Err(e) => return vec![Case::fail(name, "repro", "", e.to_string())],
    };
    let tmp_str = perturbed_tmp.path().to_string_lossy().into_owned();

    let env_vars: &[(&str, &str)] = &[
        ("TZ", "Asia/Kathmandu"),
        ("LANG", "tr_TR.UTF-8"),
        ("TMPDIR", &tmp_str),
    ];
    let variants: &[ReproVariant<'_>] = &[
        ("threads=4", 4, &[], p.path.clone()),
        ("environment", 2, env_vars, p.path.clone()),
        ("path", 1, &[], relocated),
    ];

    let mut diffs = Vec::new();
    for (vname, threads, env, path) in variants {
        match build_with_env_and_threads(&p, target, *threads, env, path.clone()) {
            Err(e) => return vec![Case::fail(name, "repro", "", format!("{vname}: {e}"))],
            Ok(out) => {
                let r = byte_identical(&first, &out);
                if !r.ok {
                    diffs.push(format!("{vname}: {} vs {}", r.expected, r.actual));
                }
            }
        }
    }

    if diffs.is_empty() {
        let hex = Hash::bytes(&first).to_hex();
        vec![Case::pass(
            name,
            "repro",
            "",
            format!(
                "byte-identical across threads, environment and path: {}",
                &hex[..16]
            ),
        )]
    } else {
        vec![Case::fail(name, "repro", "", diffs.join("; "))]
    }
}

/// Checks Axiom A11 reproducibility across Rayon thread counts,
/// `TZ`/`LANG`/`TMPDIR`, and relocated source paths for every target in
/// `targets` (defaulting to [`CROSS_TARGETS`]).
#[must_use]
pub fn repro_matrix(p: &Program, targets: Option<&[String]>) -> Vec<Case> {
    let p = p.unshared();
    let name = p.path.to_string_lossy().into_owned();
    let target_list: Vec<String> = match targets {
        Some(ts) if !ts.is_empty() => ts.to_vec(),
        _ => CROSS_TARGETS.iter().map(|&s| s.to_owned()).collect(),
    };
    let basename = p
        .path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "program.hi".to_owned());
    let relocated = PathBuf::from(format!("/elsewhere/relocated/{basename}"));
    let perturbed_tmp = match TempDir::new("hilang-repro-tmp") {
        Ok(d) => d,
        Err(e) => return vec![Case::fail(name, "repro", "", e.to_string())],
    };
    let tmp_str = perturbed_tmp.path().to_string_lossy().into_owned();
    let env_vars: &[(&str, &str)] = &[
        ("TZ", "Asia/Kathmandu"),
        ("LANG", "tr_TR.UTF-8"),
        ("TMPDIR", &tmp_str),
    ];

    let mut cases = Vec::with_capacity(target_list.len());
    for triple in &target_list {
        let first = match build_with_env_and_threads(&p, triple, 1, &[], p.path.clone()) {
            Ok(b) => b,
            Err(e) => {
                cases.push(build_failure(name.clone(), "repro", triple, &e));
                continue;
            }
        };

        let variants: &[ReproVariant<'_>] = &[
            ("threads=4", 4, &[], p.path.clone()),
            ("environment", 2, env_vars, p.path.clone()),
            ("path", 1, &[], relocated.clone()),
        ];

        let mut diffs = Vec::new();
        for (vname, threads, env, path) in variants {
            match build_with_env_and_threads(&p, triple, *threads, env, path.clone()) {
                Err(e) => diffs.push(format!("{vname}: {e}")),
                Ok(out) => {
                    let r = byte_identical(&first, &out);
                    if !r.ok {
                        diffs.push(format!("{vname}: {} vs {}", r.expected, r.actual));
                    }
                }
            }
        }

        if diffs.is_empty() {
            let hex = Hash::bytes(&first).to_hex();
            cases.push(Case::pass(
                name.clone(),
                "repro",
                triple,
                format!("byte-identical: {}", &hex[..16]),
            ));
        } else {
            cases.push(Case::fail(name.clone(), "repro", triple, diffs.join("; ")));
        }
    }
    cases
}
