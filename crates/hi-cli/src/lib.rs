//! `hi-cli` — Unified 54-Tool Multicall CLI Suite for HILANG 2.0.
//!
//! Provides:
//! - **10 Core Tools**: `hic`, `hibuild`, `hitest`, `hils`, `hidap`, `hifmt`,
//!   `hilint`, `hidoc`, `hirepl`, `himanifest`
//! - **44 Domain Tools**: `hiagent`, `hiagentsec`, `hiams`, `hicert`, `hicgra`,
//!   `hicodec`, `hicomponent`, `hideploy`, `hidistributed`, `hidqc`, `hifair`,
//!   `hifed`, `hiftqc`, `higrad`, `hihls`, `hilineage`, `himath`, `himodel`,
//!   `himon`, `hinet`, `hineuro`, `hionline`, `hiparallel`, `hiparse`,
//!   `hipersistent`, `hipim`, `hiprob`, `hiproof`, `hiproto`, `hiprov`,
//!   `hiquant`, `hirate`, `hirepo`, `hirt`, `hisecure`, `hisem`, `hishader`,
//!   `hishift`, `hisync`, `hisynth`, `hitee`, `hitx`, `hiwasmfx`, `hizk`
//! - **Multicall Dispatch**: dispatches on `argv[0]` basename (for symlinks
//!   installed via `hilang install-links <dir>`) or `hilang <tool> [args...]`.

pub mod cli;
pub mod core_tools;
pub mod diag;
pub mod domain_tools;
pub mod sources;

use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use hi_compiler::VERSION;

use crate::cli::{CommandSpec, run_tool_stdio, run_tool_with_io};
use crate::diag::{EXIT_ERROR, EXIT_INTERNAL, EXIT_OK, emit_diagnostics, error_diag};

/// All 10 core tool names in canonical order.
pub const CORE_TOOL_NAMES: &[&str] = &[
    "hic",
    "hibuild",
    "hitest",
    "hils",
    "hidap",
    "hifmt",
    "hilint",
    "hidoc",
    "hirepl",
    "himanifest",
];

/// All 44 domain tool names in sorted order.
pub const DOMAIN_TOOL_NAMES: &[&str] = &[
    "hiagent",
    "hiagentsec",
    "hiams",
    "hicert",
    "hicgra",
    "hicodec",
    "hicomponent",
    "hideploy",
    "hidistributed",
    "hidqc",
    "hifair",
    "hifed",
    "hiftqc",
    "higrad",
    "hihls",
    "hilineage",
    "himath",
    "himodel",
    "himon",
    "hinet",
    "hineuro",
    "hionline",
    "hiparallel",
    "hiparse",
    "hipersistent",
    "hipim",
    "hiprob",
    "hiproof",
    "hiproto",
    "hiprov",
    "hiquant",
    "hirate",
    "hirepo",
    "hirt",
    "hisecure",
    "hisem",
    "hishader",
    "hishift",
    "hisync",
    "hisynth",
    "hitee",
    "hitx",
    "hiwasmfx",
    "hizk",
];

/// Returns all 54 registered tool names in sorted order.
#[must_use]
pub fn all_tool_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = CORE_TOOL_NAMES
        .iter()
        .chain(DOMAIN_TOOL_NAMES.iter())
        .copied()
        .collect();
    names.sort_unstable();
    names
}

/// Looks up one of the 54 registered tools by exact name.
#[must_use]
pub fn lookup_tool(name: &str) -> Option<CommandSpec> {
    core_tools::lookup(name).or_else(|| domain_tools::lookup(name))
}

/// Runs a named tool directly against real process stdio.
pub fn run_tool(name: &str, args: &[String]) -> i32 {
    let Some(cmd) = lookup_tool(name) else {
        let mut stderr = io::stderr().lock();
        emit_diagnostics(
            &mut stderr,
            &[error_diag("E.CLI.UNKNOWN_TOOL", format!("unknown tool: {name}"))],
        );
        return EXIT_INTERNAL;
    };
    run_tool_stdio(&cmd, args)
}

/// Runs a named tool with explicit I/O streams (for tests and embedding).
pub fn run_tool_io(
    name: &str,
    args: &[String],
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    dir: PathBuf,
) -> i32 {
    let Some(cmd) = lookup_tool(name) else {
        emit_diagnostics(
            stderr,
            &[error_diag("E.CLI.UNKNOWN_TOOL", format!("unknown tool: {name}"))],
        );
        return EXIT_INTERNAL;
    };
    run_tool_with_io(&cmd, args, stdin, stdout, stderr, dir)
}

/// Extracts the normalized tool basename from `argv[0]`.
#[must_use]
pub fn argv0_basename(argv0: &str) -> &str {
    let base = Path::new(argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(argv0);
    base.strip_suffix(".exe").unwrap_or(base)
}

/// Dispatches the current process's `std::env::args()` via multicall `argv[0]`
/// basename or `hilang <tool> [args...]` / `hilang install-links <dir>`.
pub fn run_process() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().map_or("hilang", String::as_str);
    let rest = if args.len() > 1 { &args[1..] } else { &[] };

    let base = argv0_basename(argv0);
    if let Some(cmd) = lookup_tool(base) {
        return run_tool_stdio(&cmd, rest);
    }

    dispatch_multicall(rest)
}

/// Handles `hilang ...` subcommands (`--help`, `--version`, `install-links`, `<tool>`).
pub fn dispatch_multicall(args: &[String]) -> i32 {
    let Some(first) = args.first().map(String::as_str) else {
        print_multicall_usage(&mut io::stdout().lock());
        return EXIT_OK;
    };

    match first {
        "-h" | "--help" | "help" => {
            print_multicall_usage(&mut io::stdout().lock());
            EXIT_OK
        }
        "--version" | "-V" => {
            println!("{VERSION}");
            EXIT_OK
        }
        "install-links" => {
            let Some(dir) = args.get(1) else {
                let mut stderr = io::stderr().lock();
                emit_diagnostics(
                    &mut stderr,
                    &[error_diag(
                        "E.CLI.ARGS",
                        "usage: hilang install-links <dir>",
                    )],
                );
                return EXIT_ERROR;
            };
            match install_links(Path::new(dir), None) {
                Ok(count) => {
                    println!("installed {count} tool symlinks in {dir}");
                    EXIT_OK
                }
                Err(e) => {
                    let mut stderr = io::stderr().lock();
                    emit_diagnostics(&mut stderr, &[error_diag("E.IO.LINKS", e)]);
                    EXIT_INTERNAL
                }
            }
        }
        tool => run_tool(tool, &args[1..]),
    }
}

/// Creates symlinks for all 54 HILANG tools inside `dir` pointing to `target_bin`
/// (or `std::env::current_exe()` when `None`). Uses a relative `hilang` link when
/// `target_bin` already resides inside `dir`.
pub fn install_links(dir: &Path, target_bin: Option<&Path>) -> Result<usize, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let exe = match target_bin {
        Some(p) => p.to_path_buf(),
        None => std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?,
    };
    let abs_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let abs_exe = fs::canonicalize(&exe).unwrap_or_else(|_| exe.clone());

    let link_target: PathBuf = if abs_exe.parent() == Some(abs_dir.as_path())
        && let Some(file_name) = abs_exe.file_name()
    {
        PathBuf::from(file_name)
    } else {
        abs_exe
    };

    let names = all_tool_names();
    for name in &names {
        let link_path = dir.join(name);
        if link_path.symlink_metadata().is_ok() {
            fs::remove_file(&link_path).map_err(|e| format!("{}: {e}", link_path.display()))?;
        }
        symlink(&link_target, &link_path)
            .map_err(|e| format!("symlink {} -> {}: {e}", link_path.display(), link_target.display()))?;
    }
    Ok(names.len())
}

fn print_multicall_usage<W: Write>(w: &mut W) {
    let _ = writeln!(w, "HILANG {VERSION} — Unified 54-Tool Toolchain\n");
    let _ = writeln!(w, "Usage:");
    let _ = writeln!(w, "  hilang <tool> [options] [args...]");
    let _ = writeln!(w, "  hilang install-links <dir>");
    let _ = writeln!(w, "  <tool> [options] [args...]   (via symlink)\n");
    let _ = writeln!(w, "Core tools ({}):", CORE_TOOL_NAMES.len());
    let _ = writeln!(w, "  {}\n", CORE_TOOL_NAMES.join(", "));
    let _ = writeln!(w, "Domain tools ({}):", DOMAIN_TOOL_NAMES.len());
    for chunk in DOMAIN_TOOL_NAMES.chunks(6) {
        let _ = writeln!(w, "  {}", chunk.join(", "));
    }
}
