//! External SMT-LIB2 solver runner (`z3`, `cvc5`) for HILANG.
//!
//! A solver answer is never trusted as a proof on its own: HILANG uses external
//! solvers to cross-check kernel-replayed proof certificates (Axiom A7), to
//! focus in-process certificate search with unsat cores, and to present
//! concrete counterexample models.

mod process;
mod sexp;

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::io;
use std::path::Path;
use std::process::ExitStatus;
use std::str::FromStr;
use std::time::Duration;

use rayon::prelude::*;
use thiserror::Error;

pub use sexp::parse_model_bindings;

/// Deterministic per-obligation external solver timeout.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);

/// Supported external SMT-LIB2 solver backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverKind {
    Z3,
    Cvc5,
}

impl SolverKind {
    /// Canonical executable name searched on `PATH`.
    #[inline]
    #[must_use]
    pub const fn binary_name(self) -> &'static str {
        match self {
            Self::Z3 => "z3",
            Self::Cvc5 => "cvc5",
        }
    }

    /// Command-line flags to run the solver in interactive SMT-LIB2 stdin mode.
    #[inline]
    #[must_use]
    pub const fn args(self) -> &'static [&'static str] {
        match self {
            Self::Z3 => &["-smt2", "-in"],
            Self::Cvc5 => &["--lang=smt2", "-"],
        }
    }

    /// Identifies a known solver backend from a binary name or filesystem path.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let stem = Path::new(name).file_stem()?.to_str()?;
        if stem.eq_ignore_ascii_case("z3") {
            Some(Self::Z3)
        } else if stem.eq_ignore_ascii_case("cvc5") {
            Some(Self::Cvc5)
        } else {
            None
        }
    }
}

impl fmt::Display for SolverKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.binary_name())
    }
}

/// Decision returned by an SMT solver for `(check-sat)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    Sat,
    Unsat,
    Unknown,
}

impl Status {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sat => "sat",
            Self::Unsat => "unsat",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Status {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "sat" => Ok(Self::Sat),
            "unsat" => Ok(Self::Unsat),
            "unknown" => Ok(Self::Unknown),
            _ => Err(()),
        }
    }
}

/// One external solver's decision of an SMT-LIB2 script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// Solver binary name or path that produced this answer.
    pub solver: String,
    /// Decision returned by `(check-sat)`.
    pub status: Status,
    /// Named assertions in the unsatisfiable core (populated when `status == Status::Unsat` and requested).
    pub core: Vec<String>,
    /// Counterexample model S-expression (populated when `status == Status::Sat`).
    pub model: String,
}

impl Answer {
    /// Extracts structured integer bindings `(define-fun x () Int ...)` from [`Self::model`].
    #[must_use]
    pub fn model_bindings(&self) -> BTreeMap<String, i128> {
        parse_model_bindings(&self.model)
    }
}

/// Combined outcome of running two solvers on the same proof obligation without contradiction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualAnswer {
    pub first: Answer,
    pub second: Answer,
}

impl DualAnswer {
    /// Returns the shared [`Status`] if both solvers reached the same decision, or `None` if one returned `Unknown`.
    #[inline]
    #[must_use]
    pub fn agreed_status(&self) -> Option<Status> {
        (self.first.status == self.second.status).then_some(self.first.status)
    }
}

/// Errors produced while spawning, interacting with, validating, or cross-checking external solvers.
#[derive(Debug, Error)]
pub enum SolverError {
    #[error("{solver}: failed to spawn process: {source}")]
    Spawn {
        solver: String,
        #[source]
        source: io::Error,
    },

    #[error("{solver}: timed out after {timeout:?}")]
    Timeout { solver: String, timeout: Duration },

    #[error("{solver}: I/O error: {source}{}", format_diag(diagnostic))]
    Io {
        solver: String,
        #[source]
        source: io::Error,
        diagnostic: String,
    },

    #[error("{solver}: exited with {status}{}", format_diag(diagnostic))]
    ExitFailure {
        solver: String,
        status: ExitStatus,
        diagnostic: String,
    },

    #[error("{solver}: invalid check-sat response: {response}")]
    InvalidStatus { solver: String, response: String },

    #[error("{solver}: unexpected output after {status}: {output}")]
    UnexpectedOutput {
        solver: String,
        status: Status,
        output: String,
    },

    #[error("{solver}: invalid response to {query}: {response:?}")]
    InvalidPayload {
        solver: String,
        query: &'static str,
        response: String,
    },

    #[error(
        "solver disagreement (Axiom A7): {first_solver} returned {first_status}, {second_solver} returned {second_status}"
    )]
    Disagreement {
        first_solver: String,
        first_status: Status,
        second_solver: String,
        second_status: Status,
        first: Box<Answer>,
        second: Box<Answer>,
    },
}

fn format_diag(diagnostic: &str) -> String {
    let trimmed = diagnostic.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!(": {trimmed}")
    }
}

fn args_for(name: &str) -> &'static [&'static str] {
    SolverKind::from_name(name)
        .unwrap_or(SolverKind::Z3)
        .args()
}

/// Returns the first executable solver in `names` found on `PATH` (or as an explicit path).
#[must_use]
pub fn available(names: &[&str]) -> Option<String> {
    let path_var = std::env::var_os("PATH");
    available_in_path(names, path_var.as_deref())
}

pub(crate) fn available_in_path(names: &[&str], path_var: Option<&OsStr>) -> Option<String> {
    for &name in names {
        if name.is_empty() {
            continue;
        }
        let candidate = Path::new(name);
        if has_path_separator(name) {
            if is_executable_file(candidate) {
                return Some(name.to_owned());
            }
            continue;
        }
        if let Some(paths) = path_var {
            for dir in std::env::split_paths(paths) {
                if dir.as_os_str().is_empty() {
                    continue;
                }
                if is_executable_file(&dir.join(name)) {
                    return Some(name.to_owned());
                }
            }
        }
    }
    None
}

fn has_path_separator(name: &str) -> bool {
    name.contains(std::path::MAIN_SEPARATOR) || name.contains('/')
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Runs an external SMT-LIB2 solver on `script` (which must end with `(check-sat)`)
/// under a strict wall-clock `timeout`.
///
/// Depending on the `(check-sat)` result:
/// - `Status::Sat`: requests `(get-model)` and validates the returned S-expression.
/// - `Status::Unsat` with `want_core == true`: requests `(get-unsat-core)` and parses its symbol tokens.
/// - `Status::Unsat` with `want_core == false`, or `Status::Unknown`: rejects any trailing output.
pub fn decide(
    name: &str,
    script: &str,
    want_core: bool,
    timeout: Duration,
) -> Result<Answer, SolverError> {
    let out = process::run_solver_process(name, args_for(name), script, want_core, timeout)?;
    let diagnostic = process::combine_diagnostics(&out.stderr, &out.status_line, &out.body);

    if !out.exit_status.success() {
        return Err(SolverError::ExitFailure {
            solver: name.to_owned(),
            status: out.exit_status,
            diagnostic,
        });
    }

    if let Some(source) = out.send_err.or(out.read_err).or(out.body_err) {
        return Err(SolverError::Io {
            solver: name.to_owned(),
            source,
            diagnostic,
        });
    }

    let status_trimmed = out.status_line.trim();
    let payload = out.body.trim();

    let status = Status::from_str(status_trimmed).map_err(|()| {
        let combined = format!("{}{}", out.status_line, out.body);
        SolverError::InvalidStatus {
            solver: name.to_owned(),
            response: combined.trim().to_owned(),
        }
    })?;

    let Some(query) = out.query else {
        if !payload.is_empty() {
            return Err(SolverError::UnexpectedOutput {
                solver: name.to_owned(),
                status,
                output: payload.to_owned(),
            });
        }
        return Ok(Answer {
            solver: name.to_owned(),
            status,
            core: Vec::new(),
            model: String::new(),
        });
    };

    match status {
        Status::Sat => {
            if !sexp::validate_model_payload(payload) {
                return Err(SolverError::InvalidPayload {
                    solver: name.to_owned(),
                    query,
                    response: payload.to_owned(),
                });
            }
            Ok(Answer {
                solver: name.to_owned(),
                status,
                core: Vec::new(),
                model: payload.to_owned(),
            })
        }
        Status::Unsat => {
            let core = sexp::parse_unsat_core(payload).ok_or_else(|| {
                SolverError::InvalidPayload {
                    solver: name.to_owned(),
                    query,
                    response: payload.to_owned(),
                }
            })?;
            Ok(Answer {
                solver: name.to_owned(),
                status,
                core,
                model: String::new(),
            })
        }
        Status::Unknown => unreachable!("query is only issued for sat or unsat"),
    }
}

/// Evaluates a batch of SMT-LIB2 scripts in parallel using `rayon`,
/// returning results in the exact deterministic order of `scripts`.
pub fn decide_batch_parallel<S: AsRef<str> + Sync>(
    name: &str,
    scripts: &[S],
    want_core: bool,
    timeout: Duration,
) -> Vec<Result<Answer, SolverError>> {
    scripts
        .par_iter()
        .map(|script| decide(name, script.as_ref(), want_core, timeout))
        .collect()
}

/// Runs `z3` and `cvc5` in parallel on `script` and checks for Axiom A7 contradictions.
///
/// Returns [`SolverError::Disagreement`] if one solver returns `Sat` and the other returns `Unsat`.
pub fn cross_check_dual(
    script: &str,
    want_core: bool,
    timeout: Duration,
) -> Result<DualAnswer, SolverError> {
    cross_check_pair(
        SolverKind::Z3.binary_name(),
        SolverKind::Cvc5.binary_name(),
        script,
        want_core,
        timeout,
    )
}

/// Runs two named solvers (or explicit solver binary paths) in parallel on `script`
/// and returns [`SolverError::Disagreement`] if one decides `Sat` while the other decides `Unsat`.
pub fn cross_check_pair(
    first: &str,
    second: &str,
    script: &str,
    want_core: bool,
    timeout: Duration,
) -> Result<DualAnswer, SolverError> {
    let (first_res, second_res) = rayon::join(
        || decide(first, script, want_core, timeout),
        || decide(second, script, want_core, timeout),
    );
    let first_ans = first_res?;
    let second_ans = second_res?;

    if matches!(
        (first_ans.status, second_ans.status),
        (Status::Sat, Status::Unsat) | (Status::Unsat, Status::Sat)
    ) {
        return Err(SolverError::Disagreement {
            first_solver: first_ans.solver.clone(),
            first_status: first_ans.status,
            second_solver: second_ans.solver.clone(),
            second_status: second_ans.status,
            first: Box::new(first_ans),
            second: Box::new(second_ans),
        });
    }

    Ok(DualAnswer {
        first: first_ans,
        second: second_ans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::ffi::OsString;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    const SAMPLE_UNSAT_SCRIPT: &str = "\
(set-option :produce-models true)
(set-option :produce-unsat-cores true)
(set-logic ALL)
(declare-fun n () Int)
(declare-fun m () Int)
(assert (! (>= n 2) :named h0))
(assert (! (>= m 3) :named h1))
(assert (! (>= m 0) :named h2))
(assert (! (not (>= (+ n m) 5)) :named goal))
(check-sat)
";

    const SAMPLE_SAT_SCRIPT: &str = "\
(set-option :produce-models true)
(set-logic ALL)
(declare-fun x () Int)
(assert (> x 0))
(assert (< x 5))
(check-sat)
";

    /// Minimal RAII temporary directory so tests need zero extra dev-dependencies.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("hi-solver-test-{tag}-{pid}-{id}"));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        #[cfg(unix)]
        fn write_executable(&self, name: &str, contents: &str) -> PathBuf {
            use std::os::unix::fs::PermissionsExt;
            let p = self.path.join(name);
            fs::write(&p, contents).expect("write mock solver script");
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755))
                .expect("chmod +x mock solver script");
            p
        }

        /// Installs a POSIX `/bin/sh` mock solver that checks expected CLI flags,
        /// reads until `(check-sat)`, prints `status`, and handles `(get-model)` / `(get-unsat-core)`.
        #[cfg(unix)]
        fn fake_solver(&self, name: &str, status: &str, payload: &str) -> PathBuf {
            let expected_args = match SolverKind::from_name(name) {
                Some(SolverKind::Cvc5) => "--lang=smt2 -",
                _ => "-smt2 -in",
            };
            let script = format!(
                "#!/bin/sh\n\
                 if [ \"$*\" != \"{expected_args}\" ]; then\n\
                   echo \"unexpected args: $*\" >&2\n\
                   exit 9\n\
                 fi\n\
                 while IFS= read -r line; do\n\
                   [ \"$line\" = '(check-sat)' ] && break\n\
                 done\n\
                 printf '%s\\n' '{status}'\n\
                 if IFS= read -r query; then\n\
                   case \"$query\" in\n\
                     '(get-model)'|'(get-unsat-core)') printf '%b' '{payload}' ;;\n\
                     *) echo \"unexpected query: $query\" >&2; exit 2 ;;\n\
                   esac\n\
                 fi\n"
            );
            self.write_executable(name, &script)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn solver_kind_metadata_and_name_detection() {
        assert_eq!(SolverKind::Z3.binary_name(), "z3");
        assert_eq!(SolverKind::Z3.args(), &["-smt2", "-in"]);
        assert_eq!(SolverKind::Z3.to_string(), "z3");

        assert_eq!(SolverKind::Cvc5.binary_name(), "cvc5");
        assert_eq!(SolverKind::Cvc5.args(), &["--lang=smt2", "-"]);
        assert_eq!(SolverKind::Cvc5.to_string(), "cvc5");

        assert_eq!(SolverKind::from_name("z3"), Some(SolverKind::Z3));
        assert_eq!(SolverKind::from_name("/usr/bin/z3"), Some(SolverKind::Z3));
        assert_eq!(SolverKind::from_name("cvc5"), Some(SolverKind::Cvc5));
        assert_eq!(
            SolverKind::from_name("/opt/solvers/cvc5"),
            Some(SolverKind::Cvc5)
        );
        assert_eq!(SolverKind::from_name("cvc5.exe"), Some(SolverKind::Cvc5));
        assert_eq!(SolverKind::from_name("other-solver"), None);
    }

    #[test]
    fn status_parsing_and_display() {
        assert_eq!(Status::from_str("sat"), Ok(Status::Sat));
        assert_eq!(Status::from_str("unsat"), Ok(Status::Unsat));
        assert_eq!(Status::from_str("unknown"), Ok(Status::Unknown));
        assert_eq!(Status::from_str("error"), Err(()));
        assert_eq!(Status::from_str(""), Err(()));

        assert_eq!(Status::Sat.to_string(), "sat");
        assert_eq!(Status::Unsat.to_string(), "unsat");
        assert_eq!(Status::Unknown.to_string(), "unknown");
    }

    #[cfg(unix)]
    #[test]
    fn available_searches_path_respecting_preference_and_permissions() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new("avail");
        let z3 = dir.write_executable("z3", "#!/bin/sh\n");
        let _cvc5 = dir.write_executable("cvc5", "#!/bin/sh\n");
        // Non-executable file must be ignored.
        fs::write(dir.path().join("nonexec"), "hello").expect("write nonexec");
        // Directory with matching name must be ignored.
        fs::create_dir(dir.path().join("dir_solver")).expect("mkdir");
        // Symlink to executable must be accepted.
        symlink(&z3, dir.path().join("z3_link")).expect("symlink");

        let path_env = OsString::from(dir.path().as_os_str());
        assert_eq!(
            available_in_path(&["z3", "cvc5"], Some(&path_env)),
            Some("z3".into())
        );
        assert_eq!(
            available_in_path(&["missing", "cvc5"], Some(&path_env)),
            Some("cvc5".into())
        );
        assert_eq!(
            available_in_path(&["nonexec", "dir_solver", "z3_link"], Some(&path_env)),
            Some("z3_link".into())
        );
        assert_eq!(
            available_in_path(&["missing", "nonexec", "dir_solver"], Some(&path_env)),
            None
        );

        // Explicit absolute path works without PATH.
        let z3_str = z3.to_str().expect("utf8 path");
        assert_eq!(available(&[z3_str]), Some(z3_str.to_owned()));

        // Real PATH lookup on Unix finds `sh` and skips nonexistent names.
        assert_eq!(
            available(&["hi_solver_nonexistent_binary_99999", "sh"]),
            Some("sh".into())
        );
        assert_eq!(available(&["hi_solver_nonexistent_binary_99999"]), None);
    }

    #[cfg(unix)]
    #[test]
    fn decide_reads_unsat_core_and_sat_model() {
        let dir = TempDir::new("core-model");
        let z3 = dir.fake_solver("z3", "unsat", "(h0 h1 goal)\\n");
        let cvc5 = dir.fake_solver("cvc5", "sat", "(\\n(define-fun x () Int (- 1))\\n)\\n");

        let ans = decide(
            z3.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect("z3 unsat");
        assert_eq!(ans.status, Status::Unsat);
        assert_eq!(ans.core, vec!["h0", "h1", "goal"]);
        assert!(ans.model.is_empty());

        // `want_core = false` does not ask for `(get-unsat-core)`.
        let ans_no_core = decide(
            z3.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            false,
            DEFAULT_TIMEOUT,
        )
        .expect("z3 unsat without core");
        assert_eq!(ans_no_core.status, Status::Unsat);
        assert!(ans_no_core.core.is_empty());

        let ans_sat = decide(
            cvc5.to_str().unwrap(),
            SAMPLE_SAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect("cvc5 sat");
        assert_eq!(ans_sat.status, Status::Sat);
        assert!(ans_sat.core.is_empty());
        assert!(ans_sat.model.contains("(define-fun x () Int (- 1))"));
        assert_eq!(ans_sat.model_bindings().get("x"), Some(&-1));
        assert_eq!(parse_model_bindings(&ans_sat.model).get("x"), Some(&-1));
    }

    #[cfg(unix)]
    #[test]
    fn decide_handles_empty_core_unknown_and_missing_binary() {
        let dir = TempDir::new("empty-unknown");
        let z3_empty = dir.fake_solver("z3", "unsat", "()\\n");
        let ans = decide(
            z3_empty.to_str().unwrap(),
            "(check-sat)",
            true,
            DEFAULT_TIMEOUT,
        )
        .expect("empty core");
        assert_eq!(ans.status, Status::Unsat);
        assert!(ans.core.is_empty());

        let z3_unk = dir.fake_solver("z3_unk", "unknown", "");
        let ans = decide(
            z3_unk.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect("unknown");
        assert_eq!(ans.status, Status::Unknown);
        assert!(ans.core.is_empty());
        assert!(ans.model.is_empty());

        let err = decide(
            dir.path().join("does-not-exist").to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect_err("missing solver must fail");
        assert!(matches!(err, SolverError::Spawn { .. }), "got {err:?}");
    }

    #[cfg(unix)]
    #[test]
    fn decide_rejects_errors_malformed_and_trailing_output() {
        let dir = TempDir::new("invalid");

        // 1. `(error ...)` on check-sat line.
        let s1 = dir.fake_solver("s1", "(error \"ambiguous symbol\")", "sat\\n");
        let err = decide(s1.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
            .expect_err("must reject error on status line");
        assert!(matches!(err, SolverError::InvalidStatus { .. }), "got {err:?}");

        // 2. `(error ...)` in unsat-core payload.
        let s2 = dir.fake_solver("s2", "unsat", "(error \"invalid assertion\")\\n");
        let err = decide(s2.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
            .expect_err("must reject error in unsat core");
        assert!(matches!(err, SolverError::InvalidPayload { .. }), "got {err:?}");

        // 3. `(error ...)` in model payload.
        let s3 = dir.fake_solver("s3", "sat", "(error \"model not available\")\\n");
        let err = decide(s3.to_str().unwrap(), SAMPLE_SAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must reject error in model");
        assert!(matches!(err, SolverError::InvalidPayload { .. }), "got {err:?}");

        // 4. Unrecognized check-sat token.
        let s4 = dir.fake_solver("s4", "unrecognized", "");
        let err = decide(s4.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
            .expect_err("must reject unrecognized status");
        assert!(matches!(err, SolverError::InvalidStatus { .. }), "got {err:?}");

        // 5. `sat` with empty model body.
        let s5 = dir.fake_solver("s5", "sat", "");
        let err = decide(s5.to_str().unwrap(), SAMPLE_SAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must reject empty model");
        assert!(matches!(err, SolverError::InvalidPayload { .. }), "got {err:?}");

        // 6. Trailing tokens after unsat core or model.
        let s6 = dir.fake_solver("s6", "unsat", "(h0 h1) trailing\\n");
        let err = decide(s6.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
            .expect_err("must reject trailing core tokens");
        assert!(matches!(err, SolverError::InvalidPayload { .. }), "got {err:?}");

        let s7 = dir.fake_solver("s7", "sat", "((define-fun x () Int 1)) trailing\\n");
        let err = decide(s7.to_str().unwrap(), SAMPLE_SAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must reject trailing model tokens");
        assert!(matches!(err, SolverError::InvalidPayload { .. }), "got {err:?}");

        // 7. Unexpected trailing output after `unknown` or `unsat` (when `!want_core`).
        let s8 = dir.write_executable(
            "s8",
            "#!/bin/sh\nprintf 'unknown\\nunexpected-extra\\n'\n",
        );
        let err = decide(s8.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must reject trailing output after unknown");
        assert!(
            matches!(err, SolverError::UnexpectedOutput { status: Status::Unknown, .. }),
            "got {err:?}"
        );

        let s9 = dir.write_executable(
            "s9",
            "#!/bin/sh\nprintf 'unsat\\nunexpected-extra\\n'\n",
        );
        let err = decide(s9.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must reject trailing output after unsat without core");
        assert!(
            matches!(err, SolverError::UnexpectedOutput { status: Status::Unsat, .. }),
            "got {err:?}"
        );

        // 8. Non-zero exit preserves diagnostic message.
        let s10 = dir.write_executable(
            "s10",
            "#!/bin/sh\necho '(error \"ambiguous constant\")'\nexit 1\n",
        );
        let err = decide(s10.to_str().unwrap(), SAMPLE_UNSAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect_err("must fail on exit 1");
        assert!(matches!(err, SolverError::ExitFailure { .. }), "got {err:?}");
        assert!(
            err.to_string().contains("ambiguous constant"),
            "diagnostic missing: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn decide_enforces_timeout_and_kills_descendants() {
        let dir = TempDir::new("timeout");
        let pid_file = dir.path().join("grandchild.pid");

        // Shell spawns a background `sleep 60` grandchild, records its PID, and waits.
        // Without process-group SIGKILL, `sleep 60` would survive and hold stdout open for 60s.
        let hanging = dir.write_executable(
            "hanging_z3",
            &format!(
                "#!/bin/sh\n\
                 sleep 60 &\n\
                 echo $! > '{}'\n\
                 wait\n",
                pid_file.display()
            ),
        );

        let started = Instant::now();
        let err = decide(
            hanging.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            false,
            Duration::from_millis(150),
        )
        .expect_err("hanging solver must time out");
        let elapsed = started.elapsed();

        assert!(matches!(err, SolverError::Timeout { .. }), "got {err:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "timeout took too long ({elapsed:?}), likely blocked on leaked pipe"
        );

        // Verify the grandchild `sleep 60` was terminated as part of the process group.
        if let Ok(pid_str) = fs::read_to_string(&pid_file)
            && let Ok(pid) = pid_str.trim().parse::<u32>()
        {
            // Give the kernel a brief moment to complete process teardown.
            let mut alive = true;
            for _ in 0..20 {
                if !Path::new(&format!("/proc/{pid}")).exists() {
                    alive = false;
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if Path::new("/proc").exists() {
                assert!(!alive, "grandchild process {pid} survived timeout kill");
            }
        }

        // Also test a solver that prints `unsat`, closes stdout/stderr, then hangs before exiting.
        let linger = dir.write_executable(
            "linger_z3",
            "#!/bin/sh\nprintf 'unsat\\n'\nexec >&- 2>&-\nsleep 60\n",
        );
        let started2 = Instant::now();
        let err2 = decide(
            linger.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            false,
            Duration::from_millis(150),
        )
        .expect_err("lingering solver must time out");
        assert!(matches!(err2, SolverError::Timeout { .. }), "got {err2:?}");
        assert!(started2.elapsed() < Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn decide_drains_large_stderr_without_deadlock() {
        let dir = TempDir::new("stderr");
        // Emits ~128 KiB to stderr (exceeding the 64 KiB Linux pipe buffer) before answering.
        let noisy = dir.write_executable(
            "noisy_z3",
            "#!/bin/sh\n\
             while IFS= read -r line; do [ \"$line\" = '(check-sat)' ] && break; done\n\
             head -c 131072 /dev/zero | tr '\\0' 'w' >&2\n\
             printf 'unsat\\n'\n",
        );
        let ans = decide(
            noisy.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            false,
            DEFAULT_TIMEOUT,
        )
        .expect("large stderr must not deadlock");
        assert_eq!(ans.status, Status::Unsat);
    }

    #[cfg(unix)]
    #[test]
    fn decide_batch_parallel_preserves_deterministic_order() {
        let dir = TempDir::new("batch");
        // Solver extracts `:named g<k>` from the script and echoes it in the unsat core,
        // or exits 1 when the script contains `FAIL_ME`.
        let solver = dir.write_executable(
            "batch_z3",
            "#!/bin/sh\n\
             goal='unknown'\n\
             while IFS= read -r line; do\n\
               case \"$line\" in\n\
                 *FAIL_ME*) echo '(error \"forced failure\")'; exit 1 ;;\n\
                 *':named g'*) goal=$(printf '%s' \"$line\" | sed -n 's/.*:named \\(g[0-9]*\\).*/\\1/p') ;;\n\
               esac\n\
               [ \"$line\" = '(check-sat)' ] && break\n\
             done\n\
             printf 'unsat\\n'\n\
             if IFS= read -r query; then\n\
               printf '(%s)\\n' \"$goal\"\n\
             fi\n",
        );

        let scripts: Vec<String> = (0..8)
            .map(|i| {
                if i == 5 {
                    "(assert FAIL_ME)\n(check-sat)\n".to_owned()
                } else {
                    format!("(assert (! false :named g{i}))\n(check-sat)\n")
                }
            })
            .collect();

        let results = decide_batch_parallel(solver.to_str().unwrap(), &scripts, true, DEFAULT_TIMEOUT);
        assert_eq!(results.len(), 8);

        for (i, res) in results.into_iter().enumerate() {
            if i == 5 {
                let err = res.expect_err("index 5 must fail");
                assert!(matches!(err, SolverError::ExitFailure { .. }));
            } else {
                let ans = res.expect("obligation must succeed");
                assert_eq!(ans.status, Status::Unsat);
                assert_eq!(ans.core, vec![format!("g{i}")]);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn cross_check_pair_detects_disagreement_and_accepts_agreement() {
        let dir = TempDir::new("dual");
        let z3_unsat = dir.fake_solver("z3", "unsat", "(h0 goal)\\n");
        let cvc5_unsat = dir.fake_solver("cvc5", "unsat", "(h0 goal)\\n");
        let z3_sat = dir.fake_solver("z3_sat", "sat", "((define-fun x () Int 1))\\n");
        let cvc5_sat = dir.fake_solver("cvc5_sat", "sat", "((define-fun x () Int 2))\\n");
        let cvc5_unk = dir.fake_solver("cvc5_unk", "unknown", "");

        // Unsat + Unsat => Ok with consensus Unsat.
        let dual = cross_check_pair(
            z3_unsat.to_str().unwrap(),
            cvc5_unsat.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect("both unsat must agree");
        assert_eq!(dual.agreed_status(), Some(Status::Unsat));
        assert_eq!(dual.first.core, vec!["h0", "goal"]);
        assert_eq!(dual.second.core, vec!["h0", "goal"]);

        // Sat + Sat => Ok with consensus Sat.
        let dual = cross_check_pair(
            z3_sat.to_str().unwrap(),
            cvc5_sat.to_str().unwrap(),
            SAMPLE_SAT_SCRIPT,
            false,
            DEFAULT_TIMEOUT,
        )
        .expect("both sat must agree");
        assert_eq!(dual.agreed_status(), Some(Status::Sat));

        // Unsat + Unknown => Ok without contradiction, agreed_status is None.
        let dual = cross_check_pair(
            z3_unsat.to_str().unwrap(),
            cvc5_unk.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            false,
            DEFAULT_TIMEOUT,
        )
        .expect("unsat + unknown is not a contradiction");
        assert_eq!(dual.agreed_status(), None);
        assert_eq!(dual.first.status, Status::Unsat);
        assert_eq!(dual.second.status, Status::Unknown);

        // Unsat vs Sat => Axiom A7 Disagreement!
        let err = cross_check_pair(
            z3_unsat.to_str().unwrap(),
            cvc5_sat.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect_err("unsat vs sat must report disagreement");
        match err {
            SolverError::Disagreement {
                first_status,
                second_status,
                first,
                second,
                ..
            } => {
                assert_eq!(first_status, Status::Unsat);
                assert_eq!(second_status, Status::Sat);
                assert_eq!(first.core, vec!["h0", "goal"]);
                assert!(second.model.contains("(define-fun x () Int 2)"));
            }
            other => panic!("expected Disagreement, got {other:?}"),
        }

        // Sat vs Unsat => Axiom A7 Disagreement (symmetric)!
        let err = cross_check_pair(
            z3_sat.to_str().unwrap(),
            cvc5_unsat.to_str().unwrap(),
            SAMPLE_UNSAT_SCRIPT,
            true,
            DEFAULT_TIMEOUT,
        )
        .expect_err("sat vs unsat must report disagreement");
        assert!(matches!(
            err,
            SolverError::Disagreement {
                first_status: Status::Sat,
                second_status: Status::Unsat,
                ..
            }
        ));
    }

    #[test]
    fn live_installed_solver_if_present() {
        let Some(name) = available(&["z3", "cvc5"]) else {
            return;
        };

        let unsat = decide(&name, SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
            .expect("installed solver unsat");
        assert_eq!(unsat.status, Status::Unsat);
        assert!(
            unsat.core.iter().any(|s| s == "goal"),
            "expected 'goal' in unsat core: {:?}",
            unsat.core
        );

        let sat = decide(&name, SAMPLE_SAT_SCRIPT, false, DEFAULT_TIMEOUT)
            .expect("installed solver sat");
        assert_eq!(sat.status, Status::Sat);
        assert!(!sat.model.is_empty());

        if available(&["z3"]).is_some() && available(&["cvc5"]).is_some() {
            let dual = cross_check_dual(SAMPLE_UNSAT_SCRIPT, true, DEFAULT_TIMEOUT)
                .expect("live dual cross-check");
            assert_eq!(dual.agreed_status(), Some(Status::Unsat));
        }
    }
}
